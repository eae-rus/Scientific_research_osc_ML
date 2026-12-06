"""Append-only run statistics for the Phase 6 report archive."""

from collections import Counter
from datetime import datetime, timezone
import json
from pathlib import Path
import subprocess
import sys
from time import monotonic
from uuid import uuid4


class ReportSession:
    def __init__(self, path):
        self.started = monotonic()
        self.session_id = "phase6-" + uuid4().hex
        path.mkdir(exist_ok=True)
        self.path = path / f"{self.session_id}.jsonl"

    def log(self, event, **fields):
        row = {
            "event": event, "session_id": self.session_id,
            "at_utc": datetime.now(timezone.utc).isoformat(),
            "elapsed_seconds": round(monotonic() - self.started, 3), **fields,
        }
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(row, ensure_ascii=False) + "\n")


def report_statistics(output, project, python):
    sessions = []
    latest = {}
    for path in sorted(output.glob("runs/*/sessions/*.jsonl")):
        counts = Counter()
        by_format = {}
        api_seconds = Counter()
        api_calls = Counter()
        session = {"run_id": path.parents[1].name, "session_id": path.stem, "status": "in_progress"}
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                session["elapsed_seconds"] = row["elapsed_seconds"]
                if row["event"] == "start":
                    session["started_utc"] = row["at_utc"]
                    session["inventory_seconds"] = row["inventory_seconds"]
                    if row.get("legacy_checkpoint") is not None:
                        session["previous_checkpoint"] = row["legacy_checkpoint"]
                elif row["event"] == "finish":
                    session["status"] = row["status"]
                    session["stop_reason"] = row["stop_reason"]
                elif row["event"] == "document":
                    counts[row["status"]] += 1
                    run_info = latest.setdefault(path.parents[1].name, {})
                    key = row["document_id"]
                    if key not in run_info or row["at_utc"] >= run_info[key][0]:
                        run_info[key] = (row["at_utc"], row["status"])
                    bucket = by_format.setdefault(row["format"], Counter())
                    bucket["visited"] += 1
                    if row["source_bytes"] is not None:
                        bucket["source_bytes"] += row["source_bytes"]
                    bucket["document_seconds"] += row["document_seconds"]
                    if row["status"] in ("parsed", "reused"):
                        bucket[row["status"]] += 1
                    api_seconds.update(row["worker_seconds"])
                elif row["event"] == "request_start":
                    api_calls[row["action"]] += 1
        session["document_outcomes"] = dict(counts)
        session["by_format"] = by_format
        session["worker_calls_started"] = dict(api_calls)
        session["worker_seconds"] = {key: round(value, 3) for key, value in api_seconds.items()}
        sessions.append(session)
    model_trace_error = None
    if sessions:
        try:
            result = subprocess.run(
                [str(python), "-B", str(Path(__file__).resolve()), str(project)],
                input=json.dumps([s["session_id"] for s in sessions]), encoding="utf-8",
                capture_output=True, check=True, timeout=180,
            )
            model = json.loads(result.stdout)
            for session in sessions:
                session["model_trace"] = model[session["session_id"]]
        except (OSError, ValueError, subprocess.SubprocessError) as exc:
            model_trace_error = str(exc)
    checkpoints = {}
    for path in output.glob("runs/*/checkpoint.json"):
        checkpoint = json.loads(path.read_text(encoding="utf-8"))
        counts = checkpoint.get("counts", {})
        checkpoint.setdefault("ready_reports", counts.get("parsed", 0) + counts.get("reused", 0))
        checkpoint.setdefault("resolved_documents", checkpoint["ready_reports"] + counts.get("other", 0))
        checkpoints[path.parent.name] = {
            key: checkpoint[key] for key in ("status", "counts", "not_reached", "ready_reports", "resolved_documents")
            if key in checkpoint
        }
    inventory = output / "inventory.json"
    saved = json.loads(inventory.read_text(encoding="utf-8-sig")) if inventory.is_file() else {}
    historical = output / "historical_statistics.json"
    return {
        "historical": json.loads(historical.read_text(encoding="utf-8-sig")) if historical.is_file() else None,
        "inventory_statistics": saved.get("scan_statistics"),
        "sessions": sorted(sessions, key=lambda session: session.get("started_utc", "")),
        "latest_document_outcomes": {
            key: dict(Counter(status for _, status in info.values())) for key, info in latest.items()
        },
        "checkpoints": checkpoints,
        "model_trace_error": model_trace_error,
    }


def _read_model_usage(project, session_ids):
    sys.path.insert(0, str(project))
    from logs.trace import _traces_root

    rows = {session_id: {} for session_id in session_ids}
    for path in Path(_traces_root()).rglob("*.jsonl"):
        with path.open(encoding="utf-8") as file:
            for line in file:
                try:
                    row = json.loads(line)
                except json.JSONDecodeError:
                    continue
                session = rows.get(row.get("run_id"))
                if session is None:
                    continue
                key = row.get("system_version") or "unknown"
                counts = session.setdefault(key, Counter())
                counts["calls"] += 1
                counts["failures"] += row.get("status") == "error"
                counts["model_seconds"] += row.get("latency_s") or 0
                for field in ("prompt_tokens", "completion_tokens"):
                    if row.get(field) is None:
                        counts[f"{field}_missing_calls"] += 1
                    else:
                        counts[field] += row[field]
    return rows


if __name__ == "__main__":
    print(json.dumps(_read_model_usage(Path(sys.argv[1]), json.load(sys.stdin))))
