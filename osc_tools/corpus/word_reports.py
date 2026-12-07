"""Отбор отчётов Word и PDF из годового архива и сохранение IncidentRecord."""

from collections import Counter
from contextlib import contextmanager
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from time import monotonic

from .agent_runtime import is_windows_file_access_error, write_json
from .case_inventory import sha256
from .document_reading import read_doc, read_docx
from .in_place import discover_case_sources
from .industry_reports import call_industry
from .word_report_log import ReportSession


WORD_EXTENSIONS = {".doc", ".docx"}
REPORT_EXTENSIONS = WORD_EXTENSIONS | {".pdf"}
PREVIEW_LIMIT = 1800
PDF_PREVIEW_PAGES = 3
REPORT_TITLE = re.compile(
    r"\bсправка\s+(?:о\s+работе|по\s+работе|о\s+нарушении|об\s+отключении)"
    r"|\b(?:акт|отч[её]т)\s+(?:расследования|о\s+(?:технологическом\s+)?нарушении)",
    re.IGNORECASE,
)
REPORT_FORM = re.compile(r"\bход\s+события\s*\|\s*отключение|краткое описание события", re.IGNORECASE)
REPORT_FORM_FIELDS = ("вид справки", "сработавшие устройства рза")
OTHER_TITLE = re.compile(r"^(?:[\d.\- ]+)?(?:протокол|инструкция|руководство)\b", re.IGNORECASE)
PROTECTION_PROTOCOL = re.compile(
    r"\bпротокол\s+(?:проверки|испытаний)\s+(?:микропроцессорного\s+)?"
    r"(?:терминала|устройств[ао])\s+(?:\w+\s+){0,3}(?:рза?|защит\w*)\b",
    re.IGNORECASE,
)
ANNEX_PLACEHOLDER = re.compile(r"приложение\s+[№\s]*\d+[.\s]*(?:\[объект\]\s*)*", re.IGNORECASE)
SETTINGS_LETTER = re.compile(
    r"о параметрах настройки устройств рза\b.{0,450}направляю вам задания по настройке",
    re.IGNORECASE,
)


def _digest(*parts):
    return hashlib.sha256(json.dumps(parts, sort_keys=True).encode()).hexdigest()


def _load(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def corpus_output(source, private_output):
    source = source.resolve()
    return private_output.resolve() / f"{source.name}-{_digest(os.path.normcase(str(source)))[:12]}"


def add_case_summary(inventory):
    """Count reports per case from either a new or an existing inventory."""
    decisions = {}
    for row in inventory["documents"]:
        decisions.setdefault(row["case_id"], Counter())[row["decision"]] += 1
    summary = {
        "total": len(inventory["cases"]), "with_report": 0, "with_multiple_reports": 0,
        "with_report_no_pending": 0, "without_report_pending": 0, "without_report_no_pending": 0,
    }
    for case in inventory["cases"]:
        counts = decisions.get(case["case_id"], Counter())
        report_count = counts["report"]
        pending_count = sum(counts[status] for status in ("review", "read_error", "ocr_required"))
        case.update(decision_counts=dict(counts), report_count=report_count, pending_count=pending_count)
        if report_count:
            summary["with_report"] += 1
            summary["with_multiple_reports"] += report_count > 1
            summary["with_report_no_pending"] += pending_count == 0
        elif pending_count:
            summary["without_report_pending"] += 1
        else:
            summary["without_report_no_pending"] += 1
    inventory["case_summary"] = summary
    return summary


def print_case_summary(summary):
    print(
        f"Комплекты — всего {summary['total']}, с отчётами {summary['with_report']}, "
        f"с несколькими отчётами {summary['with_multiple_reports']}.\n"
        f"С отчётом и без спорных или нечитаемых файлов {summary['with_report_no_pending']}.\n"
        f"Без отчёта — ждут проверки {summary['without_report_pending']}, "
        f"без кандидатов на уточнение {summary['without_report_no_pending']}."
    )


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


def _progress(label, done, total, *, position=None):
    width = 24
    filled = width * done // max(total, 1)
    tick = done if position is None else position
    if sys.stdout.isatty() or done == total or tick == 1 or tick % 25 == 0:
        bar = "#" * filled + "-" * (width - filled)
        print(f"\r{label} [{bar}] {done}/{total}", end="\n" if done == total or not sys.stdout.isatty() else "", flush=True)


def _inspect(path, override, project, python, work):
    if path.name.startswith("~$"):
        return {"decision": "skipped", "reason": "Временный файл Office"}
    try:
        if path.stat().st_size == 0:
            return {"decision": "skipped", "reason": "Пустой файл"}
        digest = sha256(path)
        suffix = path.suffix.lower()
        row = {"sha256": digest}
        if suffix == ".pdf":
            if project is None or python is None:
                raise ValueError("Для чтения PDF задай INDUSTRY_PROJECT и INDUSTRY_PYTHON")
            source = call_industry(project, python, "inspect_pdf", path=str(path),
                                   work_dir=str(work), preview_limit=PREVIEW_LIMIT,
                                   preview_pages=PDF_PREVIEW_PAGES)
            if "error" in source:
                raise ValueError(source["error"])
            preview = source["preview"]
            row.update(page_count=source["page_count"], inspected_pages=source["inspected_pages"],
                       unreadable_pages=source["unreadable_pages"],
                       extraction_warnings=source["warnings"])
            if not preview and source["ocr_required"]:
                return {**row, "decision": "ocr_required", "reason": "Для скана требуется локальное OCR"}
        else:
            source = read_doc(path) if suffix == ".doc" else read_docx(path)
            preview = " ".join(block["text"] for block in source["blocks"])
            preview = " ".join(preview.split())[:PREVIEW_LIMIT]
    except Exception as exc:
        return {"decision": "read_error", "reason": f"{type(exc).__name__}: {exc}"}
    row["text_method"] = source["method"]
    if not preview:
        return {**row, "decision": "read_error", "reason": "В основном тексте нет доступных фрагментов"}
    if override:
        return {**row, "decision": override, "reason": "Явное решение в файле запуска"}
    if PROTECTION_PROTOCOL.search(preview):
        return {**row, "decision": "report", "reason": "Протокол проверки терминала или устройства РЗА"}
    if ANNEX_PLACEHOLDER.fullmatch(preview):
        return {**row, "decision": "other", "reason": "Приложение без самостоятельного текста"}
    normalized = preview.casefold()
    report_form = all(field in normalized for field in REPORT_FORM_FIELDS)
    if REPORT_TITLE.search(preview) or REPORT_FORM.search(preview) or report_form:
        return {**row, "decision": "report", "reason": "Найден заголовок или форма справки о событии"}
    if SETTINGS_LETTER.search(preview):
        return {**row, "decision": "other", "reason": "Сопроводительное письмо с заданиями по настройке"}
    if OTHER_TITLE.match(path.stem) or OTHER_TITLE.match(preview):
        return {**row, "decision": "other", "reason": "В имени или заголовке найден признак вспомогательного документа"}
    return {**row, "decision": "review", "reason": "Роль документа требует проверки", "preview": preview}


def _scan(source, output, years, seed_registry, overrides, project, python):
    started = monotonic()
    inventory_path = output / "inventory.json"
    seed = inventory_path if inventory_path.is_file() else seed_registry
    registry = _load(seed)["case_registry"] if seed else {}
    if len(set(registry.values())) != len(registry) or any(
        not re.fullmatch(r"case_\d{6}", value) for value in registry.values()
    ):
        raise ValueError("Реестр содержит неверные или повторные ID комплектов")
    next_id = max((int(value[5:]) for value in registry.values()), default=0) + 1
    cases, documents = [], []
    for case in discover_case_sources(source, years, extensions=REPORT_EXTENSIONS):
        if case["key"] not in registry:
            if next_id > 999999:
                raise ValueError("Закончились ID комплектов")
            registry[case["key"]] = f"case_{next_id:06d}"
            next_id += 1
        case_id = registry[case["key"]]
        cases.append({"case_id": case_id, "source_folder": case["folder"]})
        for path, _ in case["files"]:
            suffix = path.suffix.lower()
            if suffix not in REPORT_EXTENSIONS:
                continue
            relative = path.relative_to(source).as_posix()
            documents.append({
                "document_id": f"{'pdf' if suffix == '.pdf' else 'word'}-{_digest(relative)[:24]}",
                "case_id": case_id, "path": relative,
            })
    work = output / "work"
    work.mkdir(exist_ok=True)
    scan_by_format = {}
    for index, row in enumerate(documents, 1):
        relative = row["path"]
        path = source / relative
        document_started = monotonic()
        row.update(_inspect(path, overrides.get(relative), project, python, work))
        stats = scan_by_format.setdefault(path.suffix.lower(), Counter())
        stats["documents"] += 1
        stats["inspected_pages"] += row.get("inspected_pages", 0)
        try:
            stats["source_bytes"] += path.stat().st_size
        except OSError:
            stats["missing_size"] += 1
        stats["seconds"] += monotonic() - document_started
        _progress("Отбор Word и PDF", index, len(documents))
    by_case = Counter((row["case_id"], row["document_id"].split("-", 1)[0])
                      for row in documents if row["decision"] != "skipped")
    for case in cases:
        case["word_candidates"] = by_case[case["case_id"], "word"]
        case["pdf_candidates"] = by_case[case["case_id"], "pdf"]
    inventory = {
        "source_root": str(source), "years": list(years), "case_registry": registry,
        "cases": cases, "documents": documents, "counts": dict(Counter(d["decision"] for d in documents)),
        "scan_statistics": {"elapsed_seconds": round(monotonic() - started, 3), "by_format": scan_by_format},
    }
    add_case_summary(inventory)
    write_json(inventory_path, inventory)
    return inventory


class BatchWriteError(Exception):
    """A model call should not follow a failed write to the output directory."""


def _save_batch_json(path, value):
    try:
        write_json(path, value)
    except OSError as exc:
        raise BatchWriteError(f"Не удалось сохранить результат в {path}: {exc}") from exc


def _batch(source, output, inventory, project, python, review_limit, report_limit=None, *, inventory_seconds=None):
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

    def cached_record(row):
        key = _digest(fingerprint, row["document_id"], row["sha256"])
        return cache / f"record-{key}.json"

    def cached_decision(row):
        key = _digest(fingerprint, row["document_id"], row["sha256"], row["preview"])
        return cache / f"decision-{key}.json"

    ready, pending_reports, pending_review = [], [], []
    for row in documents:
        if cached_record(row).is_file():
            ready.append(row)
        elif row["decision"] == "report":
            pending_reports.append(row)
        else:
            try:
                decision = _load(cached_decision(row))["decision"]
            except (OSError, ValueError, KeyError, TypeError):
                decision = None
            if decision in ("other", "uncertain"):
                ready.append(row)
            elif decision == "report":
                pending_reports.append(row)
            else:
                pending_review.append(row)
    queue = ready + pending_reports + pending_review
    print(
        f"Записи и решения в кэше — {len(ready)}. "
        f"Отчёты к разбору — {len(pending_reports)}, файлы к уточнению — {len(pending_review)}.",
        flush=True,
    )
    outcomes = []
    outcome_counts = Counter()
    review_calls = 0
    parse_requests = 0
    stopped_by_api = False
    stop_reason = None
    stop_marker = output / "STOP"
    metadata = {
        "model": probe["model"], "parser_revision": fingerprint, "system": probe.get("parse_system", "tool_assisted"),
        "documents": documents,
    }
    manifest_path = run / "run.json"
    checkpoint_path = run / "checkpoint.json"
    checkpoint_retry_at = 0.0
    legacy_checkpoint = _load(checkpoint_path) if checkpoint_path.is_file() else None
    if legacy_checkpoint and legacy_checkpoint.get("session_id"):
        legacy_checkpoint = None
    session = ReportSession(run / "sessions")

    def log_session(event, **fields):
        try:
            session.log(event, **fields)
        except OSError as exc:
            raise BatchWriteError(f"Не удалось сохранить журнал {session.path}: {exc}") from exc

    def request(action, **payload):
        started = monotonic()
        document_id = payload["document_id"]
        log_session("request_start", document_id=document_id, action=action)
        previous = os.environ.get("PGIA_RUN_ID")
        os.environ["PGIA_RUN_ID"] = session.session_id
        try:
            return call_industry(project, python, action, **payload)
        finally:
            if previous is None:
                os.environ.pop("PGIA_RUN_ID", None)
            else:
                os.environ["PGIA_RUN_ID"] = previous
            worker_seconds[action] = round(monotonic() - started, 3)

    def save_checkpoint(status):
        nonlocal checkpoint_retry_at
        if status == "in_progress" and monotonic() < checkpoint_retry_at:
            return
        try:
            _save_batch_json(checkpoint_path, {
                "status": status, "counts": dict(outcome_counts),
                "not_reached": len(documents) - len(outcomes),
                "current_or_last": outcomes[-1] if outcomes else None,
                "review_calls": review_calls, "parse_requests": parse_requests,
                "resolved_documents": sum(outcome_counts[key] for key in ("parsed", "reused", "other")),
                "ready_reports": outcome_counts["parsed"] + outcome_counts["reused"],
                "session_id": session.session_id,
            })
        except BatchWriteError as exc:
            if not is_windows_file_access_error(exc.__cause__):
                raise
            if not checkpoint_retry_at:
                print(f"Контрольная точка временно недоступна, разбор продолжается. {exc}", file=sys.stderr)
            checkpoint_retry_at = monotonic() + 15
        else:
            checkpoint_retry_at = 0.0

    log_session("start", parser_revision=fingerprint, model=probe["model"],
                documents=len(documents), inventory_seconds=inventory_seconds,
                legacy_checkpoint=legacy_checkpoint)
    _save_batch_json(manifest_path, {**metadata, "status": "in_progress", "session_id": session.session_id})
    save_checkpoint("in_progress")
    completed = False
    try:
        for index, row in enumerate(queue):
            try:
                stop_marker.unlink()
            except FileNotFoundError:
                pass
            else:
                stop_reason = "requested"
                break
            if index < len(ready):
                _progress("Проверка сохранённых результатов", index, len(ready))
            else:
                if ready and index == len(ready):
                    _progress("Проверка сохранённых результатов", index, index)
                    print(f"Готовых отчётов из кэша {outcome_counts['reused']}.", flush=True)
                resolved = sum(outcome_counts[key] for key in ("parsed", "reused", "other"))
                _progress(f"Разбор и отбор (позиция {index}, решено)", resolved, len(documents), position=index)
            path = source / row["path"]
            document_id = row["document_id"]
            outcome = {"document_id": document_id, "status": "in_progress"}
            outcomes.append(outcome)
            document_started = monotonic()
            source_bytes = None
            worker_seconds = {}
            try:
                source_bytes = path.stat().st_size
                if sha256(path) != row["sha256"]:
                    raise ValueError("Документ изменился после локального отбора")
                cached = cached_record(row)
                reused = cached.is_file()
                if row["decision"] == "review" and not reused:
                    decision_path = cached_decision(row)
                    if decision_path.exists():
                        response = _load(decision_path)
                    elif review_limit is not None and review_calls >= review_limit:
                        outcome["status"] = "review_limit"
                        continue
                    else:
                        review_calls += 1
                        save_checkpoint("in_progress")
                        response = request(
                            "classify", document_id=document_id,
                            name=path.name, preview=row["preview"],
                        )
                    if "error" not in response:
                        _save_batch_json(decision_path, response)
                        outcome["qwen_decision"] = response["decision"]
                        if response["decision"] != "report":
                            outcome["status"] = response["decision"]
                            continue
                    else:
                        outcome.update(status="error", error=response["error"])
                        if response["api_error"]:
                            stopped_by_api = True
                            stop_reason = "api_error"
                            break
                        continue
                if not reused and report_limit is not None and parse_requests >= report_limit:
                    outcome["status"] = "report_limit"
                    stop_reason = "report_limit"
                    break
                if not reused:
                    parse_requests += 1
                    save_checkpoint("in_progress")
                response = (
                    {"record": _load(cached)} if reused else request(
                        "parse", document_id=document_id, path=str(path), work_dir=str(work),
                    )
                )
                if "error" in response:
                    outcome.update(status="error", error=response["error"])
                    if response["api_error"]:
                        stopped_by_api = True
                        stop_reason = "api_error"
                        break
                    continue
                if sha256(path) != row["sha256"]:
                    raise ValueError("Документ изменился во время разбора")
                if not reused:
                    _save_batch_json(cached, response["record"])
                record_path = records / f"{document_id}.json"
                if not reused or not record_path.is_file() or record_path.read_bytes() != cached.read_bytes():
                    _save_batch_json(record_path, response["record"])
                outcome["status"] = "reused" if reused else "parsed"
            except KeyboardInterrupt:
                outcome["status"] = "interrupted"
                stop_reason = "interrupted"
                raise
            except BatchWriteError:
                outcome["status"] = "write_error"
                stop_reason = "write_error"
                raise
            except (OSError, ValueError, RuntimeError, subprocess.SubprocessError) as exc:
                outcome.update(status="error", error=f"{type(exc).__name__}: {exc}")
            finally:
                outcome_counts[outcome["status"]] += 1
                log_session("document", **outcome, case_id=row.get("case_id"), path=row["path"],
                            format=path.suffix.lower(), sha256=row["sha256"], source_bytes=source_bytes,
                            document_seconds=round(monotonic() - document_started, 3),
                            worker_seconds=worker_seconds)
                if outcome["status"] != "write_error":
                    save_checkpoint("in_progress")
        if len(outcomes) == len(documents):
            completed = all(row["status"] in ("parsed", "reused", "other") for row in outcomes)
            resolved = sum(outcome_counts[key] for key in ("parsed", "reused", "other"))
            if len(ready) == len(documents):
                _progress("Проверка сохранённых результатов", len(outcomes), len(documents))
            print(f"Решено {resolved}/{len(documents)}. Готовых отчётов {outcome_counts['parsed'] + outcome_counts['reused']}.")
    finally:
        outcome_counts = Counter(row["status"] for row in outcomes)
        counts = dict(outcome_counts)
        status = "complete" if completed else "incomplete"
        _save_batch_json(manifest_path, {
            **metadata, "status": status, "stop_reason": stop_reason, "session_id": session.session_id,
            "outcomes": outcomes, "counts": counts,
            "review_calls": review_calls, "parse_requests": parse_requests,
            "not_reached": len(documents) - len(outcomes),
        })
        save_checkpoint(status)
        log_session("finish", status=status, stop_reason=stop_reason, counts=counts)
    print(f"\nРазбор {json.dumps(counts, ensure_ascii=False)}\nРезультаты {run}")
    if stopped_by_api:
        raise RuntimeError(f"Разбор остановлен из-за ответа API. Подробности в {manifest_path}")
    return run


def run_word_reports(
    source: Path, private_output: Path, *, years=(), seed_registry=None, overrides=None,
    run_qwen=False, industry_project=None, industry_python=None, review_limit=4,
    report_limit=None, resume_inventory=False,
):
    source = source.resolve(strict=True)
    if not source.is_dir() or private_output.resolve().is_relative_to(source):
        raise ValueError("SOURCE_ROOT должен быть папкой архива вне каталога записи результатов")
    overrides = overrides or {}
    if review_limit is not None and review_limit < 0:
        raise ValueError("Лимит коротких запросов должен быть неотрицательным")
    if report_limit is not None and report_limit < 1:
        raise ValueError("Лимит разбора отчётов должен быть положительным")
    if any(value not in ("report", "other") for value in overrides.values()):
        raise ValueError("Допустимые ручные решения — report и other")
    output = corpus_output(source, private_output)
    saved_inventory = output / "inventory.json"
    if resume_inventory:
        if not saved_inventory.is_file():
            raise FileNotFoundError(f"Реестр для продолжения не найден: {saved_inventory}")
        print(f"Продолжение по сохранённому реестру {saved_inventory}", flush=True)
    output.mkdir(parents=True, exist_ok=True)
    with _corpus_lock(output / ".lock"):
        inventory_started = monotonic()
        if resume_inventory:
            inventory = _load(saved_inventory)
            if Path(inventory["source_root"]).resolve() != source or set(inventory["years"]) != set(years):
                raise ValueError("Годы или корень изменились. Запусти обычный обход для нового реестра.")
        else:
            inventory = _scan(source, output, years, seed_registry, overrides, industry_project, industry_python)
        inventory_seconds = round(monotonic() - inventory_started, 3)
        print(f"Отбор {json.dumps(inventory['counts'], ensure_ascii=False)}\nРеестр {output / 'inventory.json'}")
        print_case_summary(add_case_summary(inventory))
        if run_qwen and any(d["decision"] in ("report", "review") for d in inventory["documents"]):
            _batch(source, output, inventory, industry_project.resolve(), industry_python.resolve(),
                   review_limit, report_limit, inventory_seconds=inventory_seconds)
    return output
