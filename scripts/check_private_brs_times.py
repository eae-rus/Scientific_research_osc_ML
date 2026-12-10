"""Проверка часов BRS с известной сигнатурой по независимому заголовку CFG."""
import argparse
import csv
import hashlib
import json
import os
import re
from collections import defaultdict
from datetime import datetime
from pathlib import Path

from private_event_clusters import read


def header_time(data):
    if len(data) < 152 or data[:3] != bytes.fromhex("02 0c 07"):
        return None
    second, minute, hour, day, month, year = data[144:150]
    millis = int.from_bytes(data[150:152], "little")
    try:
        return datetime(2000 + year, month, day, hour, minute, second, millis * 1000)
    except ValueError:
        return None


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("table", "records", "output", "brs_root"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--all", action="store_true", help="Проверить все подходящие BRS вместо выборки")
    args = parser.parse_args()
    records = defaultdict(list)
    for row in read(args.records):
        records[Path(row["source_filename"]).stem.lower()].append(row)
    wanted = defaultdict(set)
    for digest, (name, _) in json.loads(args.table.read_bytes()).items():
        name = name.casefold()
        if re.fullmatch(r"[0-9]{8}\.brs", name):
            wanted[name].add(digest)
    seen = set()
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("brs_id", "cfg_candidate_id", "status", "brs_time", "cfg_trigger", "delta_s"))
        for directory, _, files in os.walk(args.brs_root):
            for name in files:
                hashes = wanted.get(name.casefold())
                matches = records.get(Path(name).stem.lower(), [])
                if not hashes or len(matches) != 1:
                    continue
                row = matches[0]
                # Проверить все пробелы во времени и воспроизводимую выборку остальных.
                if not args.all and row["time_status"] == "ok" and not any(int(h, 16) % 100 == 0 for h in hashes):
                    continue
                data = (Path(directory)/name).read_bytes()
                digest = hashlib.md5(data).hexdigest()
                if digest not in hashes or digest in seen:
                    continue
                seen.add(digest)
                date = header_time(data)
                delta = None
                status = "unrecognized_header"
                if date:
                    status = "candidate_only"
                    if row["time_status"] == "ok":
                        delta = (date - datetime.fromisoformat(row["trigger"])).total_seconds()
                        status = "matches_cfg" if abs(delta) < .001 else "different_time"
                writer.writerow((digest, row["legacy_hash"], status, date.isoformat() if date else "",
                                 row["trigger"], delta))


if __name__ == "__main__":
    main()
