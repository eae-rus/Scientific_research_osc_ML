"""Сравнение многоприборных кластеров по полному размаху времени местного пуска."""
import argparse
import csv
import heapq
import statistics
import uuid
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path

from private_event_clusters import read


WINDOWS = (1, 5, 30, 180, 300, 600, 900, 1800, 2700, 3600)
EPOCH = datetime(1970, 1, 1)


def pseudonym(kind, anchor):
    return kind + "-" + uuid.uuid5(uuid.NAMESPACE_URL, "OscGrid/" + kind + "/" + anchor).hex


def partitions(items):
    """Вложенные разбиения. Стоимость слияния соседей — длина объединённого интервала."""
    n = len(items)
    times = [r["time"] for r in items]
    end = list(range(n))
    prev = list(range(-1, n - 1))
    after = list(range(1, n + 1))
    heap = []

    def offer(a):
        if a >= 0 and after[a] < n:
            b = after[a]
            heapq.heappush(heap, (times[end[b]] - times[a], a, b, end[b]))

    for a in range(n - 1):
        offer(a)
    for limit in WINDOWS:
        while heap and heap[0][0] <= timedelta(seconds=limit):
            _, a, b, last = heapq.heappop(heap)
            if after[a] != b or end[b] != last:
                continue
            end[a], after[a] = last, after[b]
            after[b] = n + 1
            if after[a] < n:
                prev[after[a]] = a
            offer(prev[a])
            offer(a)
        a = 0
        while a < n:
            yield limit, items[a:end[a]+1]
            a = after[a]


def write_table(path, fields):
    stream = path.open("x", encoding="utf-8-sig", newline="")
    writer = csv.writer(stream)
    writer.writerow(fields.split())
    return stream, writer


def build(records, registry, output):
    public = {r["ID записи"]: r["ID группы регистратора"] for r in registry}
    device_ids, object_ids = {}, {}
    for r in sorted(records, key=lambda r: r["legacy_hash"]):
        h, g, o = r["legacy_hash"], r["private_group_key"], r["object_key"]
        if r["device_candidate"]:
            device_ids.setdefault(g, pseudonym("D", h))
            if public.get(h):
                device_ids[g] = public[h]
        if o:
            object_ids.setdefault(o, pseudonym("O", h))
    buckets = defaultdict(list)
    stream, writer = write_table(output/"records.csv", "record_id device_id device_confidence object_id object_confidence release_status clock_code time_status eligible")
    with stream:
        for r in records:
            h = r["legacy_hash"]
            d = device_ids.get(r["private_group_key"], "")
            obj = object_ids.get(r["object_key"], "")
            clock = r["clock_code"].replace(" ", "").casefold()
            eligible = bool(d and r["time_status"] == "ok")
            writer.writerow((h, d, r["confidence"], obj, r["object_confidence"], r["release_status"], clock, r["time_status"], int(eligible)))
            if eligible:
                entry = dict(id=h, device=d, obj=obj, time=datetime.fromisoformat(r["trigger"]),
                             signature=r["device_candidate"])
                buckets["archive", clock, ""].append(entry)
                if obj:
                    buckets["object", clock, obj].append(entry)

    metrics = defaultdict(list)
    cs, cw = write_table(output/"clusters.csv", "scope window_s cluster_id start_private span_s records device_groups known_objects unknown_object_records")
    ms, mw = write_table(output/"members.csv", "scope window_s cluster_id record_id device_id object_id offset_s relative_trigger representative")
    with cs, ms:
        for (scope, _, _), items in sorted(buckets.items()):
            items.sort(key=lambda r: (r["time"], r["id"]))
            for limit, group in partitions(items):
                devices = {r["signature"] for r in group}
                if len(devices) < 2:
                    continue
                first = group[0]["time"]
                span = (group[-1]["time"] - first).total_seconds()
                objects = {r["obj"] for r in group if r["obj"]}
                unknown = sum(not r["obj"] for r in group)
                cid = f"{scope}-{limit}-{group[0]['id']}"
                cw.writerow((scope, limit, cid, first.isoformat(), span, len(group), len(devices), len(objects), unknown))
                seen = set()
                for r in group:
                    delta = r["time"] - first
                    mw.writerow((scope, limit, cid, r["id"], r["device"], r["obj"], delta.total_seconds(),
                                 (EPOCH + delta).isoformat(timespec="microseconds"), int(r["signature"] not in seen)))
                    seen.add(r["signature"])
                metrics[scope, limit].append((len(group), len(devices), len(objects), unknown, span))
    ss, sw = write_table(output/"summary.csv", "scope window_s clusters records exactly_2 exactly_3 at_least_4 max_devices max_records median_span_s max_span_s same_object_complete multiple_known_objects object_incomplete")
    with ss:
        for scope in ("archive", "object"):
            for limit in WINDOWS:
                groups = metrics[scope, limit]
                counts = Counter(n for _, n, *_ in groups)
                spans = [r[4] for r in groups]
                mixed = sum(r[2] >= 2 for r in groups)
                single = sum(r[2] == 1 and not r[3] for r in groups)
                sw.writerow((scope, limit, len(groups), sum(r[0] for r in groups), counts[2], counts[3],
                             sum(v for k, v in counts.items() if k >= 4), max(counts, default=0),
                             max((r[0] for r in groups), default=0), statistics.median(spans) if spans else "",
                             max(spans, default=0), single, mixed, len(groups)-mixed-single))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("records", "public_registry", "output"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=False)
    build(read(args.records), read(args.public_registry), args.output)
