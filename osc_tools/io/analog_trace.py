"""Positional analog comparisons for pairs sharing DAT. No channel matching."""
from datetime import datetime
from dataclasses import dataclass
from hashlib import sha256
from io import BytesIO

import numpy as np


@dataclass(frozen=True)
class AnalogFingerprint:
    ordered: str
    unordered: str
    channels: tuple[str, ...]
    varying: int


def analog_fingerprint(channels):
    """Hash channel-major values in the caller's verified scale. NaN denotes missing.

    Also usable separately for raw ADC codes up to 32 bits. Never infer a link
    from a digest alone. Recheck values, timing, units and discrete events.
    """
    digests = []
    varying = 0
    length = None
    for channel in channels:
        values = np.array(channel, dtype="<f8", copy=True)
        if values.ndim != 1 or not values.size or np.isinf(values).any():
            raise ValueError("expected a nonempty trace without infinity")
        if length is not None and values.size != length:
            raise ValueError("inconsistent trace lengths")
        length = values.size
        missing = np.isnan(values)
        valid = values[~missing]
        varying += int(valid.size > 1 and valid.min() != valid.max())
        values[missing | (values == 0)] = 0.0
        digest = sha256(length.to_bytes(8, "little"))
        digest.update(np.packbits(missing, bitorder="little"))
        digest.update(values.tobytes())
        digests.append(digest.digest())
    if not digests:
        raise ValueError("no analog channels")

    def combined(parts):
        return sha256(b"analog-v1" + len(parts).to_bytes(8, "little") + b"".join(parts)).hexdigest()

    return AnalogFingerprint(combined(digests), combined(sorted(digests)),
                             tuple(d.hex() for d in digests), varying)


def _stamp(text):
    value = text.replace(" ", "")
    # The two-digit-year export in the pilot has an invalid second month field.
    # Keep its representation explicit, without inferring an absolute century.
    for pattern in ("%d/%m/%Y", "%d/%m/%y", "%m/%d/%y"):
        try:
            return datetime.strptime(value, pattern + ",%H:%M:%S.%f"), pattern
        except ValueError:
            continue
    raise ValueError("unsupported clock notation")


def single_rate_fields(line, *, ekra_ndr=False):
    """Read a single rate row, allowing Etc.exe decimal commas only by request."""
    parts = line.split(",")
    if ekra_ndr and len(parts) == 3:
        whole, fraction, count = parts
        if len(fraction) != 6 or not all(s.isascii() and s.isdigit() for s in parts):
            raise ValueError("ambiguous NDR rate")
        return whole + "." + fraction, count
    rate, count = parts
    return rate, count


def analog_view(cfg, dat, *, inspect_zero_rates=False, ekra_ndr=False, include_codes=False):
    for encoding in ("utf-8-sig", "cp1251", "cp866"):
        try:
            lines = cfg.decode(encoding).splitlines()
            break
        except UnicodeDecodeError:
            continue
    total, analog, digital = lines[1].split(",")
    a, d = int(analog.strip()[:-1]), int(digital.strip()[:-1])
    offset = 2 + a + d
    sections = int(lines[offset + 1])
    if a + d != int(total) or a <= 0 or d < 0 or sections != 1 and not (
            inspect_zero_rates and sections == 0):
        raise ValueError("unsupported layout")
    channels = [line.split(",") for line in lines[2:2+a]]
    if any(len(row) not in (10, 13) for row in channels):
        raise ValueError("ambiguous analog fields")
    rate, count = single_rate_fields(lines[offset + 2], ekra_ndr=ekra_ndr)
    fmt = lines[offset + 5].strip()
    multiplier = float(lines[offset + 6]) if len(lines) > offset + 6 else 1
    if sections == 0 and (fmt != "BINARY" or multiplier != 1 or not rate.strip().isdigit()
                          or int(rate) <= 0 or int(count) < 2):
        raise ValueError("unsupported zero-rate profile")
    if fmt == "ASCII":
        # Read only sample index, time and analog columns.
        data = np.loadtxt(BytesIO(dat.removesuffix(b"\x1a")), delimiter=",", usecols=range(a+2), ndmin=2, comments=None)
        clock, values = data[:, :2], data[:, 2:]
    else:
        storage = {"BINARY": "<i2", "BINARY32": "<i4", "FLOAT32": "<f4"}[fmt]
        layout = np.dtype([("clock", "<u4", (2,)), ("analog", storage, (a,)),
                           ("skip", "V" + str(2 * ((d+15)//16)))])
        data = np.frombuffer(dat, layout)
        clock, values = data["clock"], data["analog"]
    if len(values) != int(count):
        raise ValueError("unexpected sample count")
    if sections == 0 and (not np.array_equal(clock[:, 0], np.arange(1, len(clock)+1))
                          or clock[0, 1] != 0 or np.any(clock[1:, 1] <= clock[:-1, 1])):
        raise ValueError("inconsistent zero-rate DAT")
    slopes, offsets = np.array([[float(r[5]), float(r[6])] for r in channels]).T
    scaled = values.astype(np.float64) * slopes + offsets
    fields = [[v.strip() for v in row] for row in channels]
    header = (fmt, float(rate), multiplier, sections, _stamp(lines[offset+3]), _stamp(lines[offset+4]))
    view = encoding, fields, header, clock, scaled
    return (*view, values) if include_codes else view


def _clock_evidence(header, clock, other, ticks):
    """Count mismatches against explicit timing hypotheses, without replacing DAT time."""
    if (header[1:3] != other[1:3] or header[2] != 1 or not header[1].is_integer()
            or header[1] <= 0 or not len(clock) or clock.shape != ticks.shape
            or not np.array_equal(clock[:, 0], ticks[:, 0])):
        return None
    rate = int(header[1])
    i = np.arange(len(clock), dtype=np.int64)
    step, remainder = divmod(1_000_000, rate)
    models = {"integer_floor": i * 1_000_000 // rate,
              "seconds_floor": np.floor(i / rate * 1_000_000),
              "nearest": np.rint(i * 1_000_000 / rate)}
    if not remainder:
        models["float32_accumulation"] = np.cumsum(
            np.full(len(i), step, dtype=np.float32) * (i != 0), dtype=np.float32)
    delta = ticks[:, 1].astype(np.float64) - clock[:, 1]
    return dict(min_delta_ticks=float(delta.min()), max_delta_ticks=float(delta.max()),
                mismatches={name: [int(np.count_nonzero(t[:, 1] != model)) for t in (clock, ticks)]
                            for name, model in models.items()})


def trace_analog_channels(source, release):
    """Find exact a*x+b sequences, retaining ties and clock differences as evidence only."""
    enc, fields, header, clock, values = source
    _, target, other, ticks, expected = release
    matches = []
    for j, row in enumerate(target):
        hits = []
        for i, candidate in enumerate(fields):
            if np.array_equal(values[:, i], expected[:, j], equal_nan=True):
                changed = [key for col, key in ((1, "name"), (2, "phase"), (4, "unit"),
                           (5, "a"), (6, "b"), (10, "primary"), (11, "secondary"), (12, "side"))
                           if candidate[col:col+1] != row[col:col+1]]
                hits.append(dict(position=i+1, changed=changed))
        matches.append(hits)
    same_length = len(clock) == len(ticks)
    return dict(encoding=enc, format=header[0], channels=len(fields), samples=len(clock),
                declared_sections=header[3], rate_field=header[1],
                clock_evidence=_clock_evidence(header, clock, other, ticks),
                same_rate_and_multiplier=header[1:3] == other[1:3],
                same_numbers=np.array_equal(clock[:, 0], ticks[:, 0]),
                changed_ticks=int(np.count_nonzero(clock[:, 1] != ticks[:, 1])) if same_length else None,
                matches=matches, transfer=False)


def compare_analog(cfg1, cfg2, dat):
    """Same DAT required by construction. Values refer to the side declared in CFG."""
    left, right = (analog_view(cfg, dat) for cfg in (cfg1, cfg2))
    enc, fields, header, clock, scaled = left
    other_enc, other, other_header, other_clock, other_scaled = right
    if len(fields) != len(other):
        raise ValueError("channel count differs")
    changed = {}
    for i, (a, b) in enumerate(zip(fields, other), 1):
        for j, title in enumerate(("index", "name", "phase", "circuit", "unit", "a", "b",
                                   "skew", "min", "max", "primary", "secondary", "side")):
            if a[j:j+1] != b[j:j+1]:
                changed.setdefault(title, []).append(i)
    raw_fields = [line.split(b",") for line in cfg1.splitlines()[2:2+len(fields)]]
    other_raw = [line.split(b",") for line in cfg2.splitlines()[2:2+len(fields)]]
    placeholder = datetime(1, 1, 1, 1, 1, 1)
    placeholders = [h[-2][0] == h[-1][0] == placeholder for h in (header, other_header)]
    date_formats = [[stamp[1] for stamp in h[-2:]] for h in (header, other_header)]
    return dict(encodings=[enc, other_enc], channels=len(fields), samples=len(clock),
                raw_name_difference=any(a[1] != b[1] for a, b in zip(raw_fields, other_raw)),
                raw_unit_difference=any(a[4] != b[4] for a, b in zip(raw_fields, other_raw)),
                changed=changed, same_clock=np.array_equal(clock, other_clock),
                same_header_timing=header == other_header, placeholder=placeholders,
                same_rate_and_multiplier=header[:3] == other_header[:3],
                date_formats=date_formats,
                same_delay=header[-1][0] - header[-2][0] == other_header[-1][0] - other_header[-2][0],
                same_missing=np.array_equal(np.isnan(scaled), np.isnan(other_scaled)),
                same_scaled=np.array_equal(scaled, other_scaled, equal_nan=True),
                transfer=False)
