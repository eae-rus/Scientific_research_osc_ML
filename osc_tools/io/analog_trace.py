"""Positional analog comparisons for pairs sharing DAT. No channel matching."""
from datetime import datetime
from io import BytesIO

import numpy as np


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


def analog_view(cfg, dat):
    for encoding in ("utf-8-sig", "cp1251", "cp866"):
        try:
            lines = cfg.decode(encoding).splitlines()
            break
        except UnicodeDecodeError:
            continue
    total, analog, digital = lines[1].split(",")
    a, d = int(analog.strip()[:-1]), int(digital.strip()[:-1])
    offset = 2 + a + d
    if a + d != int(total) or a <= 0 or d < 0 or int(lines[offset + 1]) != 1:
        raise ValueError("unsupported layout")
    channels = [line.split(",") for line in lines[2:2+a]]
    if any(len(row) not in (10, 13) for row in channels):
        raise ValueError("ambiguous analog fields")
    rate, count = lines[offset + 2].split(",")
    fmt = lines[offset + 5].strip()
    multiplier = float(lines[offset + 6]) if len(lines) > offset + 6 else 1
    if fmt == "ASCII":
        # Read only sample index, time and analog columns.
        data = np.loadtxt(BytesIO(dat), delimiter=",", usecols=range(a+2), ndmin=2, comments=None)
        clock, values = data[:, :2], data[:, 2:]
    else:
        storage = {"BINARY": "<i2", "FLOAT32": "<f4"}[fmt]
        layout = np.dtype([("clock", "<u4", (2,)), ("analog", storage, (a,)),
                           ("skip", "V" + str(2 * ((d+15)//16)))])
        data = np.frombuffer(dat, layout)
        clock, values = data["clock"], data["analog"]
    if len(values) != int(count):
        raise ValueError("unexpected sample count")
    slopes, offsets = np.array([[float(r[5]), float(r[6])] for r in channels]).T
    scaled = values.astype(np.float64) * slopes + offsets
    fields = [[v.strip() for v in row] for row in channels]
    header = (fmt, float(rate), multiplier, _stamp(lines[offset+3]), _stamp(lines[offset+4]))
    return encoding, fields, header, clock, scaled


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
