"""Независимая оценка начала провала действующего напряжения в приватных кластерах."""
import argparse
import csv
import re
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np

from private_event_clusters import read


def dip(path):
    raw = path.read_bytes()
    try:
        cfg = raw.decode("utf-8-sig")
    except UnicodeDecodeError:
        cfg = raw.decode("cp1251", errors="replace")
    rows = list(csv.reader(cfg.splitlines(), skipinitialspace=True))
    total, analog, digital = (int(s.strip().rstrip("ADad")) for s in rows[1][:3])
    i = 2 + total
    if int(rows[i+1][0]) != 1:
        return "unsupported_rate", None, ""
    rate, count = float(rows[i+2][0]), int(rows[i+2][1])
    cycle = round(rate / float(rows[i][0]))
    if cycle < 4 or count // cycle < 8:
        return "too_short", None, ""
    encoding = rows[i+5][0].strip().upper()
    if encoding not in {"ASCII", "BINARY", "BINARY32", "FLOAT32"}:
        return "unsupported_encoding", None, ""
    data = path.with_suffix(".dat")
    if encoding == "ASCII":
        samples = np.loadtxt(data, delimiter=",", usecols=range(analog+2), ndmin=2)
        index, values_by_channel = samples[:,0], samples[:,2:]
    else:
        sample_type = {"BINARY": "<i2", "BINARY32": "<i4", "FLOAT32": "<f4"}[encoding]
        dtype = np.dtype([("index", "<u4"), ("time", "<u4"), ("a", sample_type, (analog,)),
                          ("d", "<u2", ((digital+15)//16,))])
        samples = np.fromfile(data, dtype=dtype)
        index, values_by_channel = samples["index"], samples["a"]
    if len(samples) != count or np.any(np.diff(index.astype(np.int64)) != 1):
        return "invalid_sample_sequence", None, ""
    found = []
    channels = []
    for j, channel in enumerate(rows[2:2+analog]):
        name = channel[1].strip()
        if not re.match(r"^[uуv][ _.-]*[abcавс]", name, re.I) or channel[4].strip().lower() not in {"в","v","кв","kv"}:
            continue
        channels.append(name)
        values = values_by_channel[:,j].astype(float) * float(channel[5]) + float(channel[6])
        windows = values[:count//cycle*cycle].reshape(-1, cycle)
        rms = np.sqrt(np.mean(windows**2, axis=1))
        base = np.median(rms[:5])
        if not np.isfinite(base) or base <= 0 or np.max(np.abs(rms[:5]/base-1)) > .05:
            continue
        low = rms < .8 * base
        candidates = np.flatnonzero(low[:-1] & low[1:])
        if len(candidates):
            found.append((int(candidates[0]) * cycle / rate, name))
    if found:
        offset, name = min(found)
        return "dip_candidate", offset, name
    return ("no_qualified_dip" if channels else "no_supported_phase_voltage"), None, ""


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    rows = {r["legacy_hash"]: r for r in read(args.directory/"records.csv")}
    pairs = read(args.directory/"pairs.csv")
    ids = {pair[field] for pair in pairs for field in ("hash_a", "hash_b")}
    onsets = {}
    with (args.directory/"voltage_onsets.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("record_id", "status", "channel", "offset_from_start_s", "dip_time_local"))
        for key in sorted(ids):
            row = rows[key]
            try:
                status, offset, name = dip(Path(row["cfg_path"]))
            except (ValueError, OSError, IndexError, ZeroDivisionError, OverflowError):
                status, offset, name = "unreadable", None, ""
            time = datetime.fromisoformat(row["start"]) + timedelta(seconds=offset) if offset is not None else None
            writer.writerow((key, status, name, offset, time.isoformat() if time else ""))
            if time:
                onsets[key] = time
    with (args.directory/"paired_voltage_onsets.csv").open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("object_key", "hash_a", "hash_b", "trigger_delta_s", "dip_b_minus_a_s"))
        for pair in pairs:
            a, b = pair["hash_a"], pair["hash_b"]
            if a in onsets and b in onsets:
                writer.writerow((pair["object_key"], a, b, pair["delta_s"],
                                 (onsets[b] - onsets[a]).total_seconds()))


if __name__ == "__main__":
    main()
