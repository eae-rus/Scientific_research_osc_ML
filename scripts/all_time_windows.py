"""Временные группы по показаниям часов без разбиения по устройствам и объектам."""
import argparse
import secrets
from collections import Counter
from datetime import datetime, timedelta
from pathlib import Path
from uuid import uuid4

from private_event_clusters import read
from private_time_windows import WINDOWS, partitions, write_table


def build(records, directory):
    timed = sorted(
        (dict(id=r["legacy_hash"], time=datetime.fromisoformat(r["trigger"]))
         for r in records if r["time_status"] == "ok"),
        key=lambda r: (r["time"], r["id"]),
    )
    by_hash = sorted(records, key=lambda r: r["legacy_hash"])
    members = {}
    sizes = Counter()
    limit_now = None
    summary, writer = write_table(directory / "summary.csv",
                                  "window_s records_timed clusters singletons multi_record_clusters largest")

    def save(limit):
        stream, rows = write_table(directory / f"window_{limit}s.csv",
                                   "record_id cluster_id offset_s synthetic_trigger time_status")
        with stream:
            for r in by_hash:
                key = r["legacy_hash"]
                rows.writerow((key, *members.get(key, ("", "", "")), r["time_status"]))
        writer.writerow((limit, len(members), sizes.total(), sizes[1], sizes.total()-sizes[1], max(sizes, default=0)))

    with summary:
        for limit, group in partitions(timed):
            if limit_now != limit:
                if limit_now is not None:
                    save(limit_now)
                limit_now = limit
                members.clear()
                sizes.clear()
            cid = uuid4().hex
            # Синтетические часы на фиксированной дате. Начало независимо от
            # реального времени, номера окна и начала родительской группы.
            origin = datetime(1970, 1, 1) + timedelta(microseconds=1+secrets.randbelow(23*3600*10**6-1))
            first = group[0]["time"]
            sizes[len(group)] += 1
            for r in group:
                delta = r["time"] - first
                members[r["id"]] = cid, delta.total_seconds(), (origin+delta).isoformat(timespec="microseconds")
        if limit_now is not None:
            save(limit_now)
        else:
            for limit in WINDOWS:
                save(limit)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("records", type=Path)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    args.directory.mkdir(parents=True, exist_ok=False)
    build(read(args.records), args.directory)
