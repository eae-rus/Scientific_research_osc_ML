"""Read-only CFG inspection and verified, copy-only COMTRADE staging.

Reports contain original timestamps and must stay private. No dataset publication.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
from hashlib import sha256
from pathlib import Path
import re
import os
import tempfile

import numpy as np

from .oscillogram import load_oscillogram
from .inventory import system_path


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _number(value):
    _require(re.fullmatch(r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value),
             "invalid numeric field")
    result = float(value)
    _require(np.isfinite(result), "nonfinite field")
    return result


def _timestamp(line, revision):
    date, time = map(str.strip, line.split(","))
    whole, fraction = time.split(".")
    _require(re.fullmatch(r"[0-9]{1,9}", fraction), "invalid timestamp precision")
    precision = 9 if len(fraction) > 6 else 6
    _require(precision == 6 or revision == "2013", "unsupported timestamp precision")
    pattern = "%m/%d/%Y" if revision == "1991" else "%d/%m/%Y"
    dt = datetime.strptime(date + " " + whole, pattern + " %H:%M:%S")
    delta = dt - datetime.min
    return ((delta.days * 86400 + delta.seconds) * 10**9 + int(fraction.ljust(9, "0")), precision)


@dataclass(frozen=True)
class Configuration:
    lines: tuple[str, ...]
    encoding: str
    revision: str
    analog: int
    digital: int
    network: float
    sections: int
    rates: tuple[tuple[float, int], ...]
    start_row: int
    delay_ns: int
    precision: int
    kind: str
    multiplier: float


def parse_cfg(raw, encoding="utf-8-sig"):
    lines = tuple(raw.decode(encoding).splitlines(keepends=True))

    def fields(index):
        _require(index < len(lines), "truncated CFG")
        return [s.strip() for s in lines[index].split(",")]

    head = fields(0)
    _require(len(head) in (2, 3), "ambiguous header")
    revision = head[2] if len(head) == 3 else "1991"
    _require(revision in ("1991", "1999", "2013"), "unknown revision")
    total, analog, digital = fields(1)
    _require(analog.endswith("A") and digital.endswith("D"), "invalid channel types")
    a, d = int(analog[:-1]), int(digital[:-1])
    _require(min(a, d) >= 0 and a+d == int(total) > 0, "invalid counts")
    for offset, count, width in ((2, a, 10 if revision == "1991" else 13),
                                 (2+a, d, 3 if revision == "1991" else 5)):
        for i in range(count):
            row = fields(offset+i)
            _require(len(row) == width and int(row[0]) == i+1, "invalid channel row")
            if offset+i < 2+a:
                for number in row[5:12]:
                    _number(number)
                _require(width == 10 or row[12].upper() in ("P", "S"), "invalid P/S")
            else:
                _require(row[-1] in ("0", "1"), "invalid normal state")
    cursor = 2+a+d
    network = _number(fields(cursor)[0])
    _require(network > 0 and len(fields(cursor)) == 1, "bad frequency")
    sections = int(lines[cursor+1]) if cursor+1 < len(lines) else -1
    _require(sections >= 0, "missing rate count")
    cursor += 2
    rates = []
    for _ in range(max(1, sections)):
        rate, end = fields(cursor)
        rate, end = _number(rate), int(end)
        _require((rate > 0 or sections == rate == 0) and end > (rates[-1][1] if rates else 0),
                 "invalid rate table")
        rates.append((rate, end))
        cursor += 1
    _require(len(lines) == cursor + {"1991": 3, "1999": 4, "2013": 6}[revision], "unexpected CFG tail")
    start, precision = _timestamp(lines[cursor], revision)
    trigger, other = _timestamp(lines[cursor+1], revision)
    _require(precision == other, "mixed clock precision")
    kind = lines[cursor+2].strip()
    _require(kind in ("BINARY", "BINARY32", "FLOAT32", "ASCII"), "unsupported DAT")
    multiplier = 1 if revision == "1991" else _number(lines[cursor+3].strip())
    _require(multiplier > 0, "invalid multiplier")
    if revision == "2013":
        zone, local = fields(cursor+4)
        quality, leap = fields(cursor+5)
        _require(all(re.fullmatch(r"(?:[+-]?[0-9]{1,2}(?:h[0-5][0-9])?|x)", v, re.I)
                     for v in (zone, local)), "invalid time extension")
        _require(re.fullmatch("[0-9a-fA-F]", quality) and leap in ("0", "1", "2", "3"),
                 "invalid time quality")
    return Configuration(lines, encoding, revision, a, d, network, sections, tuple(rates), cursor,
                         trigger-start, precision, kind, multiplier)


def inspect_dat(cfg, raw):
    """Independently check DAT layout and recorded ticks against the piecewise CFG clock."""
    n = cfg.rates[-1][1]
    if cfg.kind == "ASCII":
        rows = raw.decode("ascii").splitlines()
        _require(len(rows) == n, "wrong row count")
        clock = np.empty((n, 2), dtype=np.int64)
        for i, line in enumerate(rows):
            parts = line.split(",")
            _require(len(parts) == 2+cfg.analog+cfg.digital, "wrong row width")
            clock[i] = int(parts[0]), int(parts[1])
            for value in parts[2:2+cfg.analog]:
                _number(value.strip())
            _require(all(v.strip() in ("0", "1") for v in parts[2+cfg.analog:]), "invalid bit")
        padding = 0
    else:
        width = 2 if cfg.kind == "BINARY" else 4
        stride = 8 + width*cfg.analog + 2*((cfg.digital+15)//16)
        _require(len(raw) == n*stride, "wrong DAT length")
        clock = np.ndarray((n, 2), dtype="<u4", buffer=raw, strides=(stride, 4))
        padding = 0
        if cfg.digital % 16:
            last = np.ndarray((n,), dtype="<u2", buffer=raw, offset=stride-2, strides=(stride,))
            padding = int(np.count_nonzero(last >> (cfg.digital % 16)))
    _require(np.array_equal(clock[:, 0], np.arange(1, n+1)), "nonsequential samples")
    ticks = clock[:, 1].astype(np.int64)
    result = dict(samples=n, first=int(ticks[0]), last=int(ticks[-1]), padding_rows=padding,
                  increasing=bool(np.all(np.diff(ticks) > 0)), sections=cfg.sections,
                  max_error_ticks=None, error_sample=None)
    if cfg.sections:
        expected = np.empty(n)
        previous, elapsed = 0, 0.
        for rate, end in cfg.rates:
            origin = max(1, previous)
            expected[previous:end] = elapsed + (np.arange(previous+1, end+1)-origin)/rate
            elapsed = expected[end-1]
            previous = end
        error = np.abs(ticks - expected * 10**cfg.precision / cfg.multiplier)
        index = int(error.argmax())
        result.update(max_error_ticks=float(error[index]), error_sample=index+1)
    return result


def pair_paths(path):
    path = Path(path)
    _require(path.suffix.lower() == ".cfg", "expected CFG path")
    siblings = [p for p in path.parent.iterdir() if p.stem.casefold() == path.stem.casefold()]
    cfgs = [p for p in siblings if p.suffix.lower() == ".cfg"]
    dats = [p for p in siblings if p.suffix.lower() == ".dat"]
    _require(len(cfgs) == len(dats) == 1 and path == cfgs[0], "ambiguous or missing component")
    _require(all(p.is_file() and not p.is_symlink() for p in (path, dats[0])), "unsafe component")
    return path, dats[0]


def _planned_cfg(raw, cfg, profile):
    _require(profile in ("closed", "legacy", "anonymous", "delay-preview"), "unknown profile")
    if profile == "closed":
        return raw
    _require(cfg.revision != "1991" and cfg.sections == 1, "unsupported rewrite")
    lines = [line.rstrip("\r\n") for line in cfg.lines]
    lines[0] = ",," + cfg.revision
    stamp = "01/01/0001, 01:01:01." + "0"*cfg.precision
    lines[cfg.start_row:cfg.start_row+2] = [stamp, stamp]
    if profile == "delay-preview":
        _require(cfg.delay_ns >= 0, "negative delay")
        seconds, nanos = divmod(cfg.delay_ns, 10**9)
        end = datetime(1, 1, 1, 1, 1, 1) + timedelta(seconds=seconds)
        lines[cfg.start_row+1] = (f"{end.day:02}/{end.month:02}/{end.year:04}, "
                                  f"{end:%H:%M:%S}." + f"{nanos:09}"[:cfg.precision])
    if profile == "legacy":
        return ("\n".join(lines) + "\n").encode("utf8")
    # Reconstruct the public candidate from permitted fields only.
    lines[1] = f"{cfg.analog+cfg.digital},{cfg.analog}A,{cfg.digital}D"
    for i in range(cfg.analog+cfg.digital):
        values = [v.strip() for v in lines[i+2].split(",")]
        if i < cfg.analog:
            _require(values[4] in ("V", "kV", "A", "kA", "mA", "В", "кВ", "А", "кА"), "unapproved unit")
            phase = values[2] if values[2] in ("A", "B", "C", "N", "AB", "BC", "CA") else ""
            values[:4] = [str(i+1), f"A{i+1}", phase, ""]
        else:
            j = i-cfg.analog+1
            values[:4] = [str(j), f"D{j}", "", ""]
        lines[i+2] = ",".join(values)
    if cfg.revision == "2013":
        lines[-2:] = ["0,0", "0,0"]
    return ("\r\n".join(lines) + "\r\n").encode("utf8")


def _plan(source, profile):
    cfg_path, dat_path = pair_paths(source)
    raw, dat = cfg_path.read_bytes(), dat_path.read_bytes()
    cfg = parse_cfg(raw)
    audit = inspect_dat(cfg, dat)
    _require(cfg.sections == 1, "diagnostics only for zero or multiple rates")
    if profile in ("anonymous", "delay-preview"):
        _require(audit["increasing"] and audit["first"] == 0 and audit["max_error_ticks"] <= 1
                 and not audit["padding_rows"], "unsafe public DAT")
    return cfg, _planned_cfg(raw, cfg, profile), dat, audit


def verify_one(source, output, profile):
    """Verify a standalone staged pair. Results are private even for anonymous candidates."""
    cfg, expected, dat, audit = _plan(source, profile)
    cfg_path, dat_path = pair_paths(output)
    _require(set(cfg_path.parent.iterdir()) == {cfg_path, dat_path}, "unexpected sidecar")
    if profile in ("anonymous", "delay-preview"):
        _require(cfg_path.name == "record.cfg" and dat_path.name == "record.dat", "unsafe basename")
        _require(all(int(q.stat().st_mtime) == 946684800 for q in (cfg_path, dat_path)), "unsafe mtime")
    raw, copied = cfg_path.read_bytes(), dat_path.read_bytes()
    _require(expected == raw, "CFG differs from plan")
    _require(sha256(dat).digest() == sha256(copied).digest(), "DAT changed")
    parsed = parse_cfg(raw)
    _require(parsed.delay_ns == (0 if profile in ("legacy", "anonymous") else cfg.delay_ns),
             "trigger delay mismatch")
    _require(inspect_dat(parsed, copied) == audit, "clock or layout changed")
    left, right = load_oscillogram(source), load_oscillogram(output)
    for rec in (left, right):
        _require(rec.total_samples == audit["samples"] and len(rec.analog) == cfg.analog
                 and len(rec.status) == cfg.digital, "reader layout mismatch")
    for x, y in zip(left.analog, right.analog):
        _require(np.array_equal(x, y, equal_nan=True), "analog mismatch")
    for x, y in zip(left.status, right.status):
        _require(np.array_equal(x, y), "digital mismatch")
    return dict(profile=profile, clock=audit, delay_ns=cfg.delay_ns, output_delay_ns=parsed.delay_ns,
                dat_sha256=sha256(dat).hexdigest(), cfg_sha256=sha256(raw).hexdigest(),
                analog_count=cfg.analog, digital_count=cfg.digital, publish=False)


def prepare_one(group, profile, staging):
    """Stage one pair under an opaque content ID. Never modify the original pair."""
    source = system_path(group)
    cfg, planned, dat, _ = _plan(source, profile)
    root = system_path(staging).resolve(strict=True)
    _require(root.is_dir() and not root.is_relative_to(source.resolve().parent), "unsafe staging root")
    target = root / sha256(sha256(planned).digest() + sha256(dat).digest()).hexdigest()
    if target.exists() or target.is_symlink():
        raise FileExistsError("staging collision")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / "pair"
        folder.mkdir()
        candidate = folder / "record.cfg"
        candidate.write_bytes(planned)
        candidate.with_suffix(".dat").write_bytes(dat)
        if profile in ("anonymous", "delay-preview"):
            for q in folder.iterdir():
                os.utime(q, (946684800, 946684800))
        report = verify_one(source, candidate, profile)
        if target.exists() or target.is_symlink():
            raise FileExistsError("staging collision")
        folder.rename(target)
    return dict(report, output=target / candidate.name,
                channel_map={"analog": list(range(1, cfg.analog+1)),
                             "digital": list(range(1, cfg.digital+1))})
