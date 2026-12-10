"""Сопоставление архивных часов и кандидаты на близкие пуски разных устройств."""
import argparse
import csv
from collections import defaultdict
from datetime import datetime, timedelta
from pathlib import Path


def read(path):
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def device(row):
    if row["confidence"] == "unknown":
        return ""
    if "work" in row["evidence"]:
        # Один номер Work в нескольких ветках объекта может быть одним устройством.
        return "work:" + row["source_filename"][:3]
    return row["private_group_key"]


def group_times(rows, sources):
    by_id = defaultdict(list)
    for src in sources:
        by_id[src["record_id"]].append(src)
    for row in rows:
        options = by_id[row["legacy_hash"]]
        good = [s for s in options if s["time_status"] == "ok"]
        signatures = {(s["start"], s["trigger"], s["duration_s"], s["clock_code"]) for s in good}
        best = (good or options or [{}])[0]
        status = best.get("time_status", "no_verified_copy")
        if len(signatures) > 1:
            status, best = "conflicting_cfg_times", {}
        row.update({k: best.get(k, "") for k in ("start", "trigger", "duration_s", "clock_code", "cfg_path")})
        row["time_status"] = status
        reason = row["evidence"]
        row["object_evidence"] = ""
        row["object_confidence"] = "unknown"
        if row["object_key"]:
            inherited = reason.startswith("conversion_") or reason == "object_only"
            row["object_evidence"] = "archive_brs_path" if inherited else "archive_path"
            row["object_confidence"] = "low" if inherited and row["confidence"] != "medium" else "medium"
        row["device_candidate"] = device(row)


def event_pairs(rows, seconds, writer):
    buckets = defaultdict(list)
    for row in rows:
        if row["object_key"] and row["time_status"] == "ok" and row["device_candidate"]:
            clock = row["clock_code"].replace(" ", "").casefold()
            buckets[row["object_key"], clock].append((datetime.fromisoformat(row["trigger"]), row))
    clusters = []
    for (obj, clock), items in sorted(buckets.items()):
        items.sort(key=lambda x: (x[0], x[1]["legacy_hash"]))
        left = 0
        cluster_start = None
        for right, (time, row) in enumerate(items):
            while (time - items[left][0]).total_seconds() > seconds:
                left += 1
            for earlier, other in items[left:right]:
                if other["device_candidate"] == row["device_candidate"]:
                    continue
                # Полный список пар сохраняет связи на границе соседних кластеров.
                writer.writerow((obj, clock, other["legacy_hash"], row["legacy_hash"],
                                 other["device_candidate"], row["device_candidate"],
                                 other["confidence"], row["confidence"], earlier.isoformat(),
                                 time.isoformat(), (time - earlier).total_seconds()))
            if cluster_start is None or time - cluster_start > timedelta(seconds=seconds):
                cluster_start = time
                clusters.append([])
            clusters[-1].append(row)
    return [c for c in clusters if len({r["device_candidate"] for r in c}) > 1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("audit", "sources", "output_dir"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--seconds", type=int, default=180)
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("Интервал должен быть неотрицательным")
    rows = read(args.audit)
    group_times(rows, read(args.sources))
    args.output_dir.mkdir(parents=True, exist_ok=False)
    with (args.output_dir/"records.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    with (args.output_dir/"pairs.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("object_key", "clock_code", "hash_a", "hash_b", "device_a", "device_b",
                         "confidence_a", "confidence_b", "trigger_a", "trigger_b", "delta_s"))
        clusters = event_pairs(rows, args.seconds, writer)
    with (args.output_dir/"clusters.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("cluster", "object_key", "record_id", "device_candidate", "trigger", "offset_s"))
        for index, cluster in enumerate(clusters, 1):
            first = datetime.fromisoformat(cluster[0]["trigger"])
            for row in cluster:
                offset = (datetime.fromisoformat(row["trigger"]) - first).total_seconds()
                writer.writerow((index, row["object_key"], row["legacy_hash"], row["device_candidate"],
                                 row["trigger"], offset))


if __name__ == "__main__":
    main()
