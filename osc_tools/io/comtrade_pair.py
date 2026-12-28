"""Read-only CFG inspection and verified COMTRADE staging.

Reports contain original timestamps and must stay private. No dataset publication.
"""
from dataclasses import dataclass
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction
from hashlib import sha256
from io import BytesIO, StringIO
from pathlib import Path
import re
import os
import struct
import tempfile

import numpy as np

from osc_tools.core.comtrade_custom import Comtrade
from .inventory import system_path


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def split_cff(raw: bytes) -> dict[str, bytes]:
    """Extract private CFG/INF/HDR/DAT bytes from a four-section binary CFF.

    This checks framing only. Parse CFG and inspect DAT separately before use.
    Never scan binary samples for markers or normalize auxiliary text.
    """
    stream = BytesIO(raw)
    parts = {}
    previous = None
    start = 0
    for expected in (b"CFG", b"INF", b"HDR", b"DAT"):
        while True:
            offset = stream.tell()
            line = stream.readline()
            _require(line, "missing CFF section")
            if line.lower().startswith(b"--- file type:"):
                break
            _require(previous is not None, "invalid CFF prefix")
        marker = re.fullmatch(rb"--- file type: (CFG|INF|HDR|DAT)"
                              rb"(?: (BINARY|BINARY32|FLOAT32): *([0-9]+))? ---\r?\n", line, re.I)
        _require(marker and marker[1].upper() == expected, "invalid CFF section order or marker")
        if previous is not None:
            parts[previous] = raw[start:offset]
        start = stream.tell()
        previous = expected.decode("ascii")
        if expected == b"DAT":
            _require(marker[3] and int(marker[3]) == len(raw) - start, "invalid CFF DAT length")
            parts["DAT"] = raw[start:]
        else:
            _require(marker[2] is None, "unexpected CFF section format")
    _require(parts["CFG"] and parts["DAT"], "empty CFF recording")
    return parts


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


def parse_cfg(raw, encoding="utf-8-sig", *, cff=False):
    lines = tuple(raw.decode(encoding).splitlines(keepends=True))
    if cff and lines and lines[-1] in ("\n", "\r\n"):
        lines = lines[:-1]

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
    if cff:
        kind = kind.upper()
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


def _companions(source):
    """Only unambiguous same-stem components of a private COMTRADE group."""
    path = system_path(source)
    files = {}
    for p in path.parent.iterdir():
        role = p.suffix.lower()
        if p.stem.casefold() != path.stem.casefold() or role in (".cfg", ".dat"):
            continue
        _require(role in (".hdr", ".inf", ".xml"), "unclassified companion")
        _require(role not in files and not p.is_symlink() and p.is_file(), "unsafe companion")
        files[role] = p.read_bytes()
    return dict(sorted(files.items()))


_REDACTED = ("anonymous", "anonymous-padding", "delay-preview")


def _planned_cfg(raw, cfg, profile):
    _require(profile in ("closed", "closed-full", "legacy", *_REDACTED), "unknown profile")
    if profile in ("closed", "closed-full"):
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
            _require(values[4] in ("V", "kV", "A", "kA", "mA", "В", "кВ", "А", "кА", "%", "°"),
                     "unapproved unit")
            phase = values[2] if values[2] in ("A", "B", "C", "N", "AB", "BC", "CA") else ""
            values[:4] = [str(i+1), f"A{i+1}", phase, ""]
        else:
            j = i-cfg.analog+1
            values[:4] = [str(j), f"D{j}", "", ""]
        lines[i+2] = ",".join(values)
    if cfg.revision == "2013":
        lines[-2:] = ["0,0", "0,0"]
    # Do not forward arbitrary whitespace or Unicode digits accepted by int().
    lines[cfg.start_row-3:cfg.start_row] = [
        lines[cfg.start_row-3].strip(), "1",
        lines[cfg.start_row-1].split(",")[0].strip() + "," + str(cfg.rates[0][1])]
    lines[cfg.start_row+2:cfg.start_row+4] = [cfg.kind, lines[cfg.start_row+3].strip()]
    return ("\r\n".join(lines) + "\r\n").encode("utf8")


def _float32_layout(cfg):
    return np.dtype([("clock", "<u4", (2,)), ("values", "<f4", (cfg.analog,)),
                     ("words", "<u2", ((cfg.digital+15)//16,))])


def _float32_dat(cfg, dat):
    """Keep raw codes, calibration and timestamps. Only explicit conversion changes DAT."""
    if cfg.kind == "FLOAT32":
        return dat
    result = np.zeros(cfg.rates[0][1], dtype=_float32_layout(cfg))
    if cfg.kind == "BINARY":
        dtype = np.dtype([("clock", "<u4", (2,)), ("values", "<i2", (cfg.analog,)),
                          ("words", "<u2", ((cfg.digital+15)//16,))])
        source = np.frombuffer(dat, dtype=dtype)
        _require(not np.any(source["values"] == -32768), "ambiguous BINARY missing code")
        for key in dtype.names:
            result[key] = source[key]
        if cfg.digital % 16:
            result["words"][:, -1] &= (1 << (cfg.digital % 16))-1
    else:
        for i, line in enumerate(dat.decode("ascii").splitlines()):
            parts = line.split(",")
            result["clock"][i] = int(parts[0]), int(parts[1])
            for j, field in enumerate(parts[2:2+cfg.analog]):
                value = Decimal(field.strip())
                _require(value != 99999, "ambiguous ASCII missing code")
                with np.errstate(over="ignore"):
                    stored = np.float32(float(value))
                _require(Decimal.from_float(float(stored)) == value,
                         f"lossy FLOAT32 sample {i+1} channel {j+1}")
                result["values"][i, j] = stored
            for j, field in enumerate(parts[2+cfg.analog:]):
                if int(field):
                    result["words"][i, j//16] |= 1 << (j % 16)
    return result.tobytes()


def _conversion_cfg(cfg, audit):
    _require(cfg.kind in ("ASCII", "BINARY", "FLOAT32") and cfg.revision == "2013",
             "FLOAT32 requires the supported 2013 profile")
    _require(cfg.analog and audit["increasing"] and audit["first"] == 0
             and audit["last"] < 0xffffffff and audit["max_error_ticks"] <= 1
             and audit["samples"] >= 2, "unconfirmed clock")
    for line in cfg.lines[2:2+cfg.analog]:
        fields = line.split(",")
        _require(fields[4].strip() and float(fields[5]) != 0 and
                 float(fields[10]) > 0 and float(fields[11]) > 0, "unconfirmed scale")
    lines = list(cfg.lines)
    i = cfg.start_row+2
    lines[i] = lines[i].replace(cfg.kind, "FLOAT32")
    return "".join(lines)


def _check_conversion_ticks(cfg, dat):
    """For conversion require a single consistent integer clock rounding rule."""
    step = (Fraction(10**cfg.precision) / Fraction(cfg.lines[cfg.start_row-1].split(",")[0].strip())
            / Fraction(cfg.lines[cfg.start_row+3].strip()))
    if cfg.kind == "ASCII":
        ticks = (int(line.split(b",", 2)[1]) for line in dat.splitlines())
    else:
        stride = 8 + 2*cfg.analog + 2*((cfg.digital+15)//16)
        ticks = (struct.unpack_from("<I", dat, i+4)[0] for i in range(0, len(dat), stride))
    floor_ok = nearest_ok = True
    for i, tick in enumerate(ticks):
        lower, remainder = divmod(i*step.numerator, step.denominator)
        floor_ok &= tick == lower
        nearest_ok &= tick == lower + (2*remainder >= step.denominator)
        _require(floor_ok or nearest_ok, f"irregular DAT clock at sample {i+1}")


def _verify_numeric(cfg, source, output):
    """Independent row decoder. Compare every raw sample, not only the writer's hash."""
    a, d = cfg.analog, cfg.digital
    words = (d+15)//16
    target = struct.Struct(f"<II{a}f{words}H")
    if cfg.kind == "ASCII":
        rows = (line.split(",") for line in source.decode("ascii").splitlines())
    else:
        code = "h" if cfg.kind == "BINARY" else "f"
        rows = struct.iter_unpack(f"<II{a}{code}{words}H", source)
    missing = [0]*a
    edges = [0]*d
    previous = None
    for n, (before, after) in enumerate(zip(rows, target.iter_unpack(output), strict=True), 1):
        _require(tuple(map(int, before[:2])) == after[:2], f"clock mismatch at sample {n}")
        for j, value in enumerate(after[2:2+a]):
            original = before[2+j]
            if cfg.kind == "ASCII":
                original = Decimal(original.strip())
                _require(original != 99999, "ambiguous ASCII missing code")
            elif cfg.kind == "BINARY":
                _require(original != -32768, "ambiguous BINARY missing code")
            elif original != original:
                _require(value != value, f"missing mask mismatch at sample {n}")
                missing[j] += 1
                continue
            _require(original == value and abs(value) != float("inf"),
                     f"analog mismatch at sample {n} channel {j+1}")
        bits = after[2+a:]
        for j in range(d):
            bit = (bits[j//16] >> (j % 16)) & 1
            original = (int(before[2+a+j]) if cfg.kind == "ASCII" else
                        (before[2+a+j//16] >> (j % 16)) & 1)
            _require(bit == original, f"digital mismatch at sample {n} channel {j+1}")
            if previous is not None and bit != (previous[j//16] >> (j % 16)) & 1:
                edges[j] += 1
        previous = bits
    return dict(missing=missing, edges=edges, analog_tolerance=0, max_analog_error=0,
                max_time_error_ticks=0, first_max_sample=1)


def _plan(source, profile, encoding):
    cfg_path, dat_path = pair_paths(source)
    raw, dat = cfg_path.read_bytes(), dat_path.read_bytes()
    _require(encoding in ("utf-8-sig", "cp1251"), "unsupported CFG encoding")
    if encoding == "cp1251":
        _require(not raw.startswith(b"\xef\xbb\xbf"), "conflicting UTF-8 BOM")
        _require(profile != "float32-exact", "conversion requires UTF-8 CFG")
    cfg = parse_cfg(raw, encoding)
    audit = inspect_dat(cfg, dat)
    _require(cfg.sections == 1, "diagnostics only for zero or multiple rates")
    if profile == "float32-exact":
        text = _conversion_cfg(cfg, audit)
        if cfg.kind != "FLOAT32":
            _check_conversion_ticks(cfg, dat)
        encoding = "utf-8-sig" if raw.startswith(b"\xef\xbb\xbf") else "utf8"
        return cfg, raw if cfg.kind == "FLOAT32" else text.encode(encoding), dat, audit
    if profile in _REDACTED:
        if profile == "anonymous-padding":
            _require(cfg.kind == "FLOAT32" and audit["padding_rows"], "no FLOAT32 padding to clear")
        if cfg.kind == "ASCII":
            _require(re.fullmatch(rb"[0-9eE+., \t\r\n-]+", dat), "unsafe ASCII DAT")
        if cfg.kind == "FLOAT32":
            values = np.frombuffer(dat, dtype=_float32_layout(cfg))["values"]
            _require(np.isfinite(values).all(), "unsafe FLOAT32 DAT")
        _require(audit["increasing"] and audit["first"] == 0 and audit["max_error_ticks"] <= 1
                 and (profile == "anonymous-padding" or not audit["padding_rows"]), "unsafe public DAT")
    return cfg, _planned_cfg(raw, cfg, profile), dat, audit


def _read_pair(cfg, dat):
    """Use the independent reader without locale defaults or decoding opaque sidecars."""
    rec = Comtrade()
    rec.read(StringIO("".join(cfg.lines)), StringIO(dat.decode("ascii")) if cfg.kind == "ASCII" else BytesIO(dat))
    names = [line.split(",")[1].strip() for line in cfg.lines[2:2+cfg.analog+cfg.digital]]
    _require([n.strip() for n in rec.analog_channel_ids + rec.status_channel_ids] == names,
             "reader channel order mismatch")
    return rec


def verify_one(source, output, profile, *, encoding="utf-8-sig"):
    """Verify a standalone staged pair. Results are private even for anonymous candidates."""
    cfg, expected, dat, audit = _plan(source, profile, encoding)
    cfg_path, dat_path = pair_paths(output)
    companions = _companions(source) if profile == "closed-full" else {}
    expected_files = {cfg_path, dat_path}
    for role, data in companions.items():
        p = cfg_path.with_suffix(role)
        _require(not p.is_symlink() and p.is_file() and p.read_bytes() == data, "companion mismatch")
        expected_files.add(p)
    _require(set(cfg_path.parent.iterdir()) == expected_files, "unexpected sidecar")
    if profile in _REDACTED:
        _require({p.name for p in cfg_path.parent.iterdir()} == {"record.cfg", "record.dat"}, "unsafe basename")
        _require(all(q.stat().st_mtime_ns == 946684800000000000 for q in (cfg_path, dat_path)), "unsafe mtime")
    raw, copied = cfg_path.read_bytes(), dat_path.read_bytes()
    _require(expected == raw, "CFG differs from plan")
    if profile == "anonymous-padding":
        # Preserve all bytes preceding the final word, including signed zero.
        stride = 8 + 4*cfg.analog + 2*((cfg.digital+15)//16)
        _require(len(dat) == len(copied) and all(
            dat[i:i+stride-2] == copied[i:i+stride-2] for i in range(0, len(dat), stride)
        ), "DAT changed outside final word")
    elif profile != "float32-exact" or cfg.kind == "FLOAT32":
        _require(sha256(dat).digest() == sha256(copied).digest(), "DAT changed")
    parsed = parse_cfg(raw, encoding if profile in ("closed", "closed-full") else "utf-8-sig")
    _require(parsed.delay_ns == (0 if profile in ("legacy", "anonymous", "anonymous-padding") else cfg.delay_ns),
             "trigger delay mismatch")
    target_audit = inspect_dat(parsed, copied)
    numeric = None
    if profile in ("float32-exact", "anonymous-padding"):
        numeric = _verify_numeric(cfg, dat, copied)
        if profile == "anonymous-padding":
            numeric["cleared_rows"] = audit["padding_rows"]
        if cfg.kind != "FLOAT32" or profile == "anonymous-padding":
            audit = dict(audit, padding_rows=0)
    _require(target_audit == audit, "clock or layout changed")
    left, right = _read_pair(cfg, dat), _read_pair(parsed, copied)
    for rec in (left, right):
        _require(rec.total_samples == audit["samples"] and len(rec.analog) == cfg.analog
                 and len(rec.status) == cfg.digital, "reader layout mismatch")
    for x, y in zip(left.analog, right.analog):
        _require(np.array_equal(x, y, equal_nan=True), "analog mismatch")
    for x, y in zip(left.status, right.status):
        _require(np.array_equal(x, y), "digital mismatch")
    return dict(profile=profile, clock=audit, delay_ns=cfg.delay_ns, output_delay_ns=parsed.delay_ns,
                **({"source_encoding": encoding, "output_encoding": parsed.encoding}
                   if encoding != "utf-8-sig" else {}),
                **({"companions": {k: sha256(v).hexdigest() for k, v in companions.items()}}
                   if profile == "closed-full" else {}),
                **({"numeric": numeric, "source_dat_sha256": sha256(dat).hexdigest()}
                   if numeric is not None else {}),
                dat_sha256=sha256(copied).hexdigest(), cfg_sha256=sha256(raw).hexdigest(),
                analog_count=cfg.analog, digital_count=cfg.digital, publish=False)


def prepare_one(group, profile, staging, *, encoding="utf-8-sig"):
    """Stage one pair under an opaque content ID. Never modify the original pair."""
    source = system_path(group)
    cfg, planned, dat, _ = _plan(source, profile, encoding)
    if profile == "float32-exact":
        dat = _float32_dat(cfg, dat)
    elif profile == "anonymous-padding":
        rows = np.frombuffer(dat, dtype=_float32_layout(cfg)).copy()
        rows["words"][:, -1] &= (1 << (cfg.digital % 16)) - 1
        dat = rows.tobytes()
    root = system_path(staging).resolve(strict=True)
    _require(root.is_dir() and not root.is_relative_to(source.resolve().parent), "unsafe staging root")
    identity = sha256(sha256(planned).digest() + sha256(dat).digest())
    companions = _companions(source) if profile == "closed-full" else {}
    for role, data in companions.items():
        identity.update(role.encode("ascii") + sha256(data).digest())
    target = root / identity.hexdigest()
    if target.exists() or target.is_symlink():
        raise FileExistsError("staging collision")
    with tempfile.TemporaryDirectory(dir=root) as temp:
        folder = Path(temp) / "pair"
        folder.mkdir()
        candidate = folder / "record.cfg"
        candidate.write_bytes(planned)
        candidate.with_suffix(".dat").write_bytes(dat)
        for role, data in companions.items():
            candidate.with_suffix(role).write_bytes(data)
        if profile in _REDACTED:
            for q in folder.iterdir():
                os.utime(q, (946684800, 946684800))
        report = verify_one(source, candidate, profile, encoding=encoding)
        if target.exists() or target.is_symlink():
            raise FileExistsError("staging collision")
        folder.rename(target)
    return dict(report, output=target / candidate.name,
                channel_map={"analog": list(range(1, cfg.analog+1)),
                             "digital": list(range(1, cfg.digital+1))})
