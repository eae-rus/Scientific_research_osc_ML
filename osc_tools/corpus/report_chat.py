"""Notebook chat over a Phase 6 report archive, using the industry environment."""

import json
import os
from pathlib import Path
import re
import subprocess
import sys
from uuid import uuid4


def record_files(records, year=None):
    files = sorted(records.glob("*.json"))
    if year is None:
        return files
    if not re.fullmatch(r"[0-9]{4}", str(year)):
        raise ValueError("Укажи год четырьмя цифрами или None для всех лет.")
    manifest = records.parent / "run.json"
    if not manifest.is_file():
        raise FileNotFoundError(f"Для отбора по году нужен файл {manifest}")
    documents = json.loads(manifest.read_bytes())["documents"]
    ids = {
        doc["document_id"] for doc in documents
        if doc["path"].replace("\\", "/").startswith(f"{year}/")
    }
    return [path for path in files if path.stem in ids]


class ReportChat:
    def __init__(self, project, python, records, top_k=3, *, backend=None, api_model=None, year=None):
        self.project = Path(project).resolve()
        self.python = Path(python).resolve()
        self.records = Path(records).resolve()
        self.top_k = top_k
        self.backend = backend
        self.api_model = api_model
        self.year = year
        self.new_chat()

    def new_chat(self):
        self.history = []
        self.chat_id = "phase6-chat-" + uuid4().hex[:12]

    def ask(self, question):
        question = question.strip()
        if not question:
            raise ValueError("Введите вопрос.")
        payload = {
            "question": question, "history": self.history, "top_k": self.top_k, "year": self.year,
            "source_id": f"{self.chat_id}-{len(self.history) + 1}",
        }
        env = os.environ.copy()
        if self.backend is not None:
            env["PGIA_BACKEND"] = self.backend
            env["PGIA_DOCUMENT_MODE"] = "whole"
        if self.api_model:
            env["PGIA_API_MODEL"] = self.api_model
        with subprocess.Popen(
            [str(self.python), "-B", str(Path(__file__).resolve()), str(self.project), str(self.records)],
            stdin=subprocess.PIPE, stdout=subprocess.PIPE, stderr=subprocess.PIPE, encoding="utf-8", errors="replace",
            env=env,
        ) as process:
            try:
                stdout, stderr = process.communicate(json.dumps(payload), timeout=600)
            except (subprocess.TimeoutExpired, KeyboardInterrupt):
                process.kill()
                process.communicate()
                raise
        if process.returncode:
            raise RuntimeError(stderr.strip() or f"Обработчик завершился с кодом {process.returncode}")
        response = json.loads(stdout)
        if "error" in response:
            raise RuntimeError(response["error"])
        self.history.append({"question": question, **response})
        return response


def _keyword_hits(queries, index, top_k):
    """Поднять совпадения в цитатах до объединения с поиском по объектам."""
    from qa.retrieve import stem_tokenize, tokenize

    question = queries[0]
    phrases = re.findall(r'«([^»]+)»|"([^"]+)"', question)
    terms = [" ".join((left or right).casefold().split()) for left, right in phrases]
    if any(terms):
        pattern = re.compile(r"(?<!\w)(?:" + "|".join(re.escape(t) for t in terms if t) + r")(?!\w)")
        return [
            iid for iid, chunks in index.chunk_store.items()
            if any(pattern.search(" ".join(c["text"].casefold().split())) for c in chunks)
        ]

    # Учитываем также существительное из переформулировки, если вопрос
    # содержит однокоренное прилагательное («феррорезонансными»).
    original = set(stem_tokenize(question))
    words = tokenize(question)
    stems = set(stem_tokenize(" ".join(queries)))
    hits = {}
    for stem in stems:
        if len(stem) < 6 or (stem not in original and not any(w.startswith(stem + "н") for w in words)):
            continue
        documents = index.doc_index.postings.get(stem, {})
        if 0 < len(documents) <= top_k:
            for iid in documents:
                hits[iid] = hits.get(iid, 0) + 1
    return sorted(hits, key=lambda iid: (-hits[iid], iid))


def _answer(records_path, payload):
    from guardrails import sanitize_question
    from qa import v2
    from qa.prompts import REFORMULATE_SYSTEM, V2_SYSTEM, qa_user_prompt
    from qa.retrieve import index_records
    from tools import abbreviation_expansions, query_incidents
    from utils import read_json, require_valid

    records_path = Path(records_path)
    if not records_path.is_dir():
        raise FileNotFoundError(f"Каталог records не найден: {records_path}")
    year = payload.get("year")
    records = [read_json(str(path)) for path in record_files(records_path, year)]
    if not records:
        if year is not None:
            raise ValueError(f"В папке за {year} год нет готовых записей.")
        raise ValueError("В выбранном каталоге нет готовых записей.")
    question, _ = sanitize_question(payload["question"])
    if not question.strip():
        raise ValueError("После фильтрации в вопросе не осталось текста.")
    index, by_id = index_records(records)
    top_k = payload["top_k"]
    history = [
        {
            "question": sanitize_question(turn["question"])[0],
            "answer": turn["answer"],
            "report_ids": list(dict.fromkeys(cite["incident_id"] for cite in turn["citations"])),
        }
        for turn in payload["history"]
    ]
    dialogue = json.dumps({"history": history, "current_question": question}, ensure_ascii=False)
    source_id = payload["source_id"]
    rewrite_system = (
        REFORMULATE_SYSTEM
        + "\nСформируй запросы по current_question. История нужна для понимания отсылок. "
          "Сохраняй идентификатор отчёта, если вопрос ссылается на него."
    )
    rewritten = v2.complete(
        rewrite_system, f"Диалог в JSON\n{dialogue}\nРасшифровки сокращений\n{v2._expand(question)}",
        source_id=source_id, system_version="qa.phase6_chat.search.v1", model=v2.DEFAULT_MODEL,
    )
    queries = list(dict.fromkeys([question, *v2._parse_queries(rewritten)]))[:4]
    ranked = query_incidents(queries, top_k=top_k, index=index, pool=top_k * 4)
    ids_in_query = re.findall(r"\b(?:word|pdf)-[0-9a-f]{24}\b", "\n".join(queries), re.I)
    selected = list(dict.fromkeys([*(i.lower() for i in ids_in_query if i.lower() in by_id),
                                   *_keyword_hits(queries, index, top_k),
                                   *(i for i, _ in ranked)]))[:top_k]
    evidence_query = " ".join((*queries, *(full for _, full in abbreviation_expansions(question, fuzzy=False))))
    context, citations = v2._bounded_context(dialogue, evidence_query, by_id, selected, index.chunk_store)
    answer_system = (
        V2_SYSTEM
        + "\nОтветь на current_question из JSON. Используй историю, чтобы понимать отсылки. "
          "Факты подтверждай только цитатами, полученными при текущем поиске."
    )
    raw = v2.complete(
        answer_system, qa_user_prompt(dialogue, context),
        source_id=source_id, system_version="qa.phase6_chat.answer.v1", model=v2.DEFAULT_MODEL,
    )
    return require_valid(v2._response(raw, citations), "qa_response")


if __name__ == "__main__":
    sys.path.insert(0, sys.argv[1])
    try:
        result = _answer(sys.argv[2], json.load(sys.stdin))
    except Exception as exc:
        result = {"error": f"{type(exc).__name__}: {exc}"}
    print(json.dumps(result))
