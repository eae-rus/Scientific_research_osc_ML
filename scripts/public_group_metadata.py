"""Подготовить дополнительные таблицы только для ID выбранного каталога релиза."""
import argparse
import csv
from pathlib import Path
from uuid import uuid4

from all_time_windows import build
from private_event_clusters import read


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("private_records", type=Path)
    parser.add_argument("release_directory", type=Path, help="Каталог с публичным recorder_groups.csv")
    args = parser.parse_args()
    directory = args.release_directory
    public = read(directory/"recorder_groups.csv")
    private = {r["release_id"]: r for r in read(args.private_records) if r["release_status"] == "found"}
    times = []
    groups = {}
    with (directory/"object_groups.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID записи", "ID группы объекта", "Уверенность"))
        for row in public:
            key = row["ID записи"]
            src = private.get(key, {})
            obj = src.get("object_key")
            if obj and obj not in groups:
                groups[obj] = "O-" + uuid4().hex
            writer.writerow((key, groups.get(obj, ""), {"medium": "средняя", "low": "низкая"}.get(
                src.get("object_confidence"), "не определён")))
            available = src.get("time_status") == "ok"
            times.append(dict(legacy_hash=key, time_status="ok" if available else "unavailable",
                              trigger=src["trigger"] if available else ""))
    windows = directory/"time_windows"
    windows.mkdir()
    build(times, windows)


if __name__ == "__main__":
    main()
