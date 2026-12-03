"""Отбор Word-отчётов из годового архива и сохранение IncidentRecord."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys

from .agent_runtime import write_json
from .case_inventory import sha256
from .document_reading import read_doc, read_docx
from .in_place import discover_case_sources
from .industry_reports import call_industry


WORD_EXTENSIONS = {".doc", ".docx"}
PREVIEW_LIMIT = 1800
REPORT_TITLE = re.compile(
    r"\bсправка\s+(?:о\s+работе|по\s+работе|о\s+нарушении|об\s+отключении)"
    r"|\b(?:акт|отч[её]т)\s+(?:расследования|о\s+(?:технологическом\s+)?нарушении)",
    re.IGNORECASE,
)
REPORT_FORM = re.compile(r"\bход\s+события\s*\|\s*отключение|краткое описание события", re.IGNORECASE)
REPORT_FORM_FIELDS = ("вид справки", "сработавшие устройства рза")
OTHER_TITLE = re.compile(r"^(?:[\d.\- ]+)?(?:протокол|инструкция|руководство)\b", re.IGNORECASE)


def _digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


@contextmanager
def _corpus_lock(path):
    with path.open("a+b") as lock:
        try:
            if os.name == "nt":
                import msvcrt
                lock.seek(0)
                msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                from fcntl import flock, LOCK_EX, LOCK_NB
                flock(lock, LOCK_EX | LOCK_NB)
        except OSError as exc:
            raise RuntimeError("Для этого корпуса уже запущена обработка") from exc
        yield


def _progress(label, done, total):
    width = 24
    filled = width * done // max(total, 1)
    if sys.stdout.isatty() or done == total or done == 1 or done % 25 == 0:
        bar = "#" * filled + "-" * (width - filled)
        print(f"\r{label} [{bar}] {done}/{total}", end="\n" if done == total or not sys.stdout.isatty() else "", flush=True)


def _inspect(path, override):
    if path.name.startswith("~$"):
        return {"decision": "skipped", "reason": "Временный файл Office"}
    try:
        if path.stat().st_size == 0:
            return {"decision": "skipped", "reason": "Пустой файл"}
        digest = sha256(path)
        source = read_doc(path) if path.suffix.lower() == ".doc" else read_docx(path)
    except Exception as exc:
        return {"decision": "read_error", "reason": f"{type(exc).__name__}: {exc}"}
    preview = " ".join(block["text"] for block in source["blocks"])
    preview = " ".join(preview.split())[:PREVIEW_LIMIT]
    row = {"sha256": digest, "text_method": source["method"]}
    if not preview:
        return {**row, "decision": "read_error", "reason": "В основном тексте нет доступных фрагментов"}
    if override:
        return {**row, "decision": override, "reason": "Явное решение в файле запуска"}
    normalized = preview.casefold()
    report_form = all(field in normalized for field in REPORT_FORM_FIELDS)
    if REPORT_TITLE.search(preview) or REPORT_FORM.search(preview) or report_form:
        return {**row, "decision": "report", "reason": "Найден заголовок или форма справки о событии"}
    if OTHER_TITLE.match(path.stem) or OTHER_TITLE.match(preview):
        return {**row, "decision": "other", "reason": "В имени или заголовке найден признак вспомогательного документа"}
    return {**row, "decision": "review", "reason": "Роль документа требует проверки", "preview": preview}


def _scan(source, output, years, seed_registry, overrides):
    inventory_path = output / "inventory.json"
    seed = inventory_path if inventory_path.is_file() else seed_registry
    registry = _load(seed)["case_registry"] if seed else {}
    if len(set(registry.values())) != len(registry) or any(
        not re.fullmatch(r"case_\d{6}", value) for value in registry.values()
    ):
        raise ValueError("Реестр содержит неверные или повторные ID комплектов")
    next_id = max((int(value[5:]) for value in registry.values()), default=0) + 1
    cases, documents = [], []
    for case in discover_case_sources(source, years, extensions=WORD_EXTENSIONS):
        if case["key"] not in registry:
            if next_id > 999999:
                raise ValueError("Закончились ID комплектов")
            registry[case["key"]] = f"case_{next_id:06d}"
            next_id += 1
        case_id = registry[case["key"]]
        cases.append({"case_id": case_id, "source_folder": case["folder"]})
        for path, _ in case["files"]:
            if path.suffix.lower() not in WORD_EXTENSIONS:
                continue
            relative = path.relative_to(source).as_posix()
            documents.append({
                "document_id": f"word-{_digest(relative)[:24]}",
                "case_id": case_id, "path": relative,
            })
    for index, row in enumerate(documents, 1):
        relative = row["path"]
        row.update(_inspect(source / relative, overrides.get(relative)))
        _progress("Отбор Word", index, len(documents))
    by_case = Counter(row["case_id"] for row in documents if row["decision"] != "skipped")
    for case in cases:
        case["word_candidates"] = by_case[case["case_id"]]
    inventory = {
        "source_root": str(source), "years": list(years), "case_registry": registry,
        "cases": cases, "documents": documents, "counts": dict(Counter(d["decision"] for d in documents)),
    }
    write_json(inventory_path, inventory)
    return inventory


def _batch(source, output, inventory, project, python, review_limit):
    probe = call_industry(project, python, "probe")
    if "error" in probe:
        raise RuntimeError(probe["error"])
    if not probe["configured"]:
        raise RuntimeError("В окружении соседнего проекта нужны QWEN_ENDPOINT и QWEN_API_KEY")
    fingerprint = probe["revision"]
    documents = [row for row in inventory["documents"] if row["decision"] in ("report", "review")]
    run = output / "runs" / _digest(fingerprint, documents)[:24]
    records, cache, work = run / "records", output / "cache", output / "work"
    for directory in (records, cache, work):
        directory.mkdir(parents=True, exist_ok=True)
    outcomes = []
    review_calls = 0
    stopped_by_api = False
    metadata = {
        "model": probe["model"], "parser_revision": fingerprint, "system": "tool_assisted",
        "documents": documents,
    }
    manifest_path = run / "run.json"
    write_json(manifest_path, {**metadata, "status": "in_progress"})
    completed = False
    try:
        for index, row in enumerate(documents, 1):
            _progress("Разбор отчётов", index - 1, len(documents))
            path = source / row["path"]
            document_id = row["document_id"]
            outcome = {"document_id": document_id, "status": "in_progress"}
            outcomes.append(outcome)
            try:
                if sha256(path) != row["sha256"]:
                    raise ValueError("Документ изменился после локального отбора")
                if row["decision"] == "review":
                    key = _digest(fingerprint, document_id, row["sha256"], row["preview"])
                    cached = cache / f"decision-{key}.json"
                    if cached.exists():
                        response = _load(cached)
                    elif review_calls >= review_limit:
                        outcome["status"] = "review_limit"
                        continue
                    else:
                        review_calls += 1
                        response = call_industry(
                            project, python, "classify", document_id=document_id,
                            name=path.name, preview=row["preview"],
                        )
                    if "error" not in response:
                        write_json(cached, response)
                        outcome["qwen_decision"] = response["decision"]
                        if response["decision"] != "report":
                            outcome["status"] = response["decision"]
                            continue
                    else:
                        outcome.update(status="error", error=response["error"])
                        if response["api_error"]:
                            stopped_by_api = True
                            break
                        continue
                key = _digest(fingerprint, document_id, row["sha256"])
                cached = cache / f"record-{key}.json"
                reused = cached.is_file()
                response = (
                    {"record": _load(cached)} if reused else call_industry(
                        project, python, "parse", document_id=document_id, path=str(path), work_dir=str(work),
                    )
                )
                if "error" in response:
                    outcome.update(status="error", error=response["error"])
                    if response["api_error"]:
                        stopped_by_api = True
                        break
                    continue
                if sha256(path) != row["sha256"]:
                    raise ValueError("Документ изменился во время разбора")
                if not reused:
                    write_json(cached, response["record"])
                write_json(records / f"{document_id}.json", response["record"])
                outcome["status"] = "reused" if reused else "parsed"
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                outcome.update(status="error", error=f"{type(exc).__name__}: {exc}")
        if len(outcomes) == len(documents):
            _progress("Разбор отчётов", len(outcomes), len(documents))
            completed = all(row["status"] in ("parsed", "reused", "other") for row in outcomes)
    finally:
        counts = dict(Counter(row["status"] for row in outcomes))
        write_json(manifest_path, {
            **metadata, "status": "complete" if completed else "incomplete",
            "outcomes": outcomes, "counts": counts,
            "review_calls": review_calls, "not_reached": len(documents) - len(outcomes),
        })
    print(f"\nРазбор {json.dumps(counts, ensure_ascii=False)}\nРезультаты {run}")
    if stopped_by_api:
        raise RuntimeError(f"Разбор остановлен из-за ответа API. Подробности в {manifest_path}")
    return run


def run_word_reports(
    source: Path, private_output: Path, *, years=(), seed_registry=None, overrides=None,
    run_qwen=False, industry_project=None, industry_python=None, review_limit=4,
):
    source = source.resolve(strict=True)
    if not source.is_dir() or private_output.resolve().is_relative_to(source):
        raise ValueError("SOURCE_ROOT должен быть папкой архива вне каталога записи результатов")
    overrides = overrides or {}
    if review_limit < 0:
        raise ValueError("Лимит коротких запросов должен быть неотрицательным")
    if any(value not in ("report", "other") for value in overrides.values()):
        raise ValueError("Допустимые ручные решения — report и other")
    output = private_output.resolve() / f"{source.name}-{_digest(os.path.normcase(str(source)))[:12]}"
    output.mkdir(parents=True, exist_ok=True)
    with _corpus_lock(output / ".lock"):
        inventory = _scan(source, output, years, seed_registry, overrides)
        print(f"Отбор {json.dumps(inventory['counts'], ensure_ascii=False)}\nРеестр {output / 'inventory.json'}")
        if run_qwen and any(d["decision"] in ("report", "review") for d in inventory["documents"]):
            _batch(source, output, inventory, industry_project.resolve(), industry_python.resolve(), review_limit)
    return output
