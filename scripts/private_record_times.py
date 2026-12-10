"""Приватный индекс часов регистратора из исходных пар COMTRADE."""
import argparse
import csv
import hashlib
import json
import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from pathlib import Path


FIELDS = ("record_id", "cfg_path", "cfg_recorder", "start", "trigger", "duration_s",
          "clock_code", "time_status")


def timestamp(raw, name=""):
    date, clock = raw.strip().split(b",")
    day, month, year = map(int, date.strip().split(b"/"))
    short = len(date.strip().split(b"/")[-1]) == 2
    if short:
        year += 1900 if year >= 70 else 2000
    if month > 12 >= day:
        day, month = month, day
    elif short and day != month and max(day, month) <= 12:
        tokens = set(re.findall(r"(?<![0-9])(?:[0-9]{8}|[0-9]{6})(?![0-9])", name))
        dmy = {f"{year}{month:02}{day:02}", f"{year%100:02}{month:02}{day:02}"}
        mdy = {f"{year}{day:02}{month:02}", f"{year%100:02}{day:02}{month:02}"}
        if bool(tokens & dmy) == bool(tokens & mdy):
            raise ValueError("Неоднозначный порядок дня и месяца")
        if tokens & mdy:
            day, month = month, day
    return datetime.fromisoformat(f"{year:04}-{month:02}-{day:02}T" + clock.decode().strip())


def inspect_cfg(path):
    with path.with_suffix(".dat").open("rb") as data:
        digest = hashlib.md5()
        for chunk in iter(lambda: data.read(1024 * 1024), b""):
            digest.update(chunk)
    return read_header(path, digest.hexdigest())


def read_header(path, digest):
    fields = [digest, str(path), "", "", "", "", "", "invalid_cfg"]
    lines = path.read_bytes().splitlines()
    try:
        header = lines[0].split(b",")
        fields[2] = header[1].strip().decode("cp1251", errors="replace")
        rate_line = 3 + int(lines[1].split(b",")[0])
        count = int(lines[rate_line])
        end = rate_line + 1 + max(1, count)
        trigger = timestamp(lines[end+1], path.stem)
        fields[4] = trigger.isoformat()
        start = timestamp(lines[end], path.stem)
        fields[3] = start.isoformat()
        if header[-1].strip() == b"2013" and len(lines) > end + 4:
            fields[6] = lines[end+4].decode("ascii", errors="replace").strip()
        duration = 0.0
        last_sample = 0
        for row in lines[rate_line + 1:rate_line + 1 + count]:
            rate, cumulative = row.split(b",")
            rate, cumulative = float(rate), int(cumulative)
            if not math.isfinite(rate) or rate <= 0 or cumulative < last_sample:
                raise ValueError("invalid rate")
            duration += (cumulative - last_sample) / rate
            last_sample = cumulative
        if duration:
            fields[5] = round(duration, 8)
        if min(start.year, trigger.year) < 1980 or max(start, trigger).date() > datetime.now().date():
            fields[-1] = "implausible_date"
        elif not duration or not 0 <= (trigger - start).total_seconds() <= duration:
            fields[-1] = "trigger_window_unverified"
        else:
            fields[-1] = "ok"
    except (ValueError, IndexError, OverflowError):
        pass
    return fields


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("roots", nargs="+", type=Path)
    args = parser.parse_args()
    table = json.loads(args.table.read_bytes())
    names = {n.casefold() for n, _ in table.values() if n.casefold().endswith(".cfg")}
    names.update(h + ".cfg" for h in table)
    paths = set()
    for root in args.roots:
        if not root.is_dir():
            raise NotADirectoryError(root)
        for directory, _, files in os.walk(root):
            available = {n.casefold() for n in files}
            paths.update(Path(directory) / n for n in files
                         if n.casefold() in names and n[:-4].casefold() + ".dat" in available)
    print("Пар для проверки:", len(paths), flush=True)
    with args.output.open("x", encoding="utf-8-sig", newline="") as stream, ThreadPoolExecutor(12) as pool:
        writer = csv.writer(stream)
        writer.writerow(FIELDS)
        for row in pool.map(inspect_cfg, sorted(paths)):
            if row[0] in table:
                writer.writerow(row)


if __name__ == "__main__":
    main()
