"""Read-only comparison of discrete packing in historical single-rate pairs.

This diagnostic never selects a duplicate or authorizes a metadata transfer.
"""
from dataclasses import dataclass
from io import BytesIO

import numpy as np

from .analog_trace import single_rate_fields


@dataclass
class Record:
    names: list[str]
    samples: np.ndarray
    ticks: np.ndarray
    bits: np.ndarray
    rate: int | float
    encoding: str
    representation: str


def decode(cfg: bytes, dat: bytes, encoding: str, *, ekra_ndr=False) -> Record:
    """Decode only the time and digital fields of the tested microsecond profiles."""
    lines = cfg.decode(encoding).splitlines()
    total, analog, digital = (v.strip() for v in lines[1].split(","))
    if not analog.endswith("A") or not digital.endswith("D"):
        raise ValueError("invalid counts")
    a, d = int(analog[:-1]), int(digital[:-1])
    offset = 2 + a + d
    if min(a, d) < 0 or a + d != int(total) or not d or len(lines) < offset + 6:
        raise ValueError("unsupported channel layout")
    kind = lines[offset + 5].strip()
    # The unversioned 1991 ASCII profile has no TIMEMULT or digital phase fields.
    legacy = (len(lines) == offset + 6 and kind == "ASCII" and len(lines[0].split(",")) == 2
              and all(len(row.split(",")) == 10 for row in lines[2:2+a]))
    if len(lines) == offset + 6 and not legacy:
        raise ValueError("unsupported channel layout")
    if int(lines[offset + 1]) != 1 or (not legacy and float(lines[offset + 6]) != 1):
        raise ValueError("expected one rate and TIMEMULT=1")
    frequency, end = single_rate_fields(lines[offset + 2], ekra_ndr=ekra_ndr)
    rate = float(frequency) if ekra_ndr else int(frequency)
    count = int(end)
    if not np.isfinite(rate):
        raise ValueError("invalid frequency")
    if min(rate, count) <= 0 or "." in lines[offset + 3] and len(lines[offset + 3].split(".")[-1].strip()) > 6:
        raise ValueError("unsupported clock")
    labels = [line.split(",") for line in lines[2 + a:offset]]
    if any(len(fields) != (3 if legacy else 5) for fields in labels):
        raise ValueError("unexpected digital row")
    names = [fields[1] for fields in labels]  # Leading spaces belong to legacy dictionary keys.
    if kind == "ASCII":
        values = np.loadtxt(BytesIO(dat.removesuffix(b"\x1a")), delimiter=",", ndmin=2, comments=None)
        if values.shape != (count, 2 + a + d) or not np.isin(values[:, 2+a:], [0, 1]).all():
            raise ValueError("invalid ASCII samples")
        time = values[:, :2]
        if not np.isfinite(time).all() or not (time == np.floor(time)).all():
            raise ValueError("invalid ASCII time fields")
        bits = values[:, 2+a:].astype(np.uint8)
    else:
        data_type = {"BINARY": "<i2", "BINARY32": "<i4", "FLOAT32": "<f4"}.get(kind)
        if not data_type:
            raise ValueError("unsupported DAT format")
        layout = np.dtype([("clock", "<u4", (2,)), ("analog", data_type, (a,)),
                           ("digital", "u1", (2 * ((d + 15) // 16),))])
        if len(dat) != count * layout.itemsize:
            raise ValueError("unexpected binary length")
        records = np.frombuffer(dat, layout)
        time = records["clock"]
        bits = np.unpackbits(records["digital"], axis=1, bitorder="little")
    return Record(names, time[:, 0].astype(np.int64), time[:, 1].astype(np.int64),
                  bits, rate, encoding, kind)


def compare_digital_positions(before: Record, after: Record, positions):
    """Compare by sample number using a known one-based CFG map, never by signal similarity.

    Each destination position points to a source channel or None for an added
    position. Packed padding beyond the declared channel count is ignored.
    """
    positions = list(positions)
    used = [p for p in positions if p is not None]
    if (len(positions) != len(after.names) or len(set(used)) != len(used)
            or any(not isinstance(p, int) or not 1 <= p <= len(before.names) for p in used)):
        raise ValueError("invalid digital position map")
    if (before.rate != after.rate or not np.array_equal(before.samples, after.samples)
            or not np.array_equal(before.samples, np.arange(1, len(before.samples) + 1))):
        raise ValueError("incompatible sample numbers or rates")
    rows = []
    for j, p in enumerate(positions):
        target = after.bits[:, j]
        row = dict(source=p, target=j+1, ones=int(np.count_nonzero(target)))
        if p is not None:
            source = before.bits[:, p-1]
            row.update(same_name=before.names[p-1] == after.names[j],
                       changed_samples=(np.flatnonzero(source != target) + 1).tolist(),
                       changed_edges=(np.flatnonzero(transitions(source) != transitions(target)) + 2).tolist())
        rows.append(row)
    return dict(channels=rows, omitted=sorted(set(range(1, len(before.names)+1)) - set(used)))


def marker_runs(record, position):
    """Observed active samples, inclusive. Never extrapolate a missing falling edge."""
    if not 1 <= position <= len(record.names):
        raise ValueError("marker outside declared channels")
    if (not np.all(np.diff(record.samples) == 1) or not np.all(np.diff(record.ticks) > 0)):
        raise ValueError("discontinuous marker grid")
    active = record.bits[:, position-1].astype(np.int8)
    edges = np.diff(active, prepend=0, append=0)
    return [dict(first=int(record.samples[start]), last=int(record.samples[end-1]),
                 start_tick=int(record.ticks[start]), last_tick=int(record.ticks[end-1]),
                 next_tick=int(record.ticks[end]) if end < len(active) else None,
                 open_left=bool(start == 0))
            for start, end in zip(np.flatnonzero(edges == 1), np.flatnonzero(edges == -1))]


def projections(names, codes):
    """Two historical hypotheses in CFG order. Preserve repeated names and constants."""
    accepted = {value.strip() for value in codes.values()} - {"", "?", "-"}
    wide, narrow, mapping = [], [], []
    for i, name in enumerate(names):
        if name in codes:
            code = codes[name].strip()
        elif name.strip() in accepted:
            code = name.strip()
        else:
            raise ValueError("unknown channel key")
        if code not in accepted:
            continue
        wide.append(i)
        selected = code.partition("|")[0].strip() in {"IFB", "BC"}
        if selected:
            narrow.append(i)
        mapping.append((i + 1, len(wide), len(narrow) if selected else None, code))
    return wide, narrow, mapping


def transitions(bits):
    """Signed transitions, aligned to the receiving sample."""
    return np.diff(bits.astype(np.int8), axis=0)


def analyze(source, work, release, codes, emit):
    """Compare candidate positions without fitting values, phase, offset or scale."""
    wide, narrow, mapping = projections(source.names, codes)
    declared = [row[3] for row in mapping if row[2]]
    if not declared or len(wide) > work.bits.shape[1]:
        raise ValueError("projection does not fit available words")
    if work.names != release.names or any([v.strip() for v in r.names] != declared for r in (work, release)):
        raise ValueError("projection disagrees with CFG")
    for target in (work, release):
        if source.rate != target.rate or not np.array_equal(source.samples, target.samples):
            raise ValueError("incompatible sample grid")
        if target.representation != "FLOAT32" or work.bits.shape != release.bits.shape:
            raise ValueError("unsupported target")
    if not np.array_equal(work.ticks, release.ticks):
        raise ValueError("target time mismatch")

    def compare(stage, field, before, after, reason, expected, shift=0):
        for pos in np.flatnonzero(before != after):
            emit(stage, field, int(source.samples[pos + shift]), int(before[pos]),
                 int(after[pos]), expected, reason)

    count = len(narrow)
    failures = 0
    for label, indices, target in (("wide_to_work", wide, work), ("narrow_to_release", narrow, release)):
        predicted = np.zeros_like(target.bits)
        predicted[:, :len(indices)] = source.bits[:, indices]
        failures += int(np.count_nonzero(predicted != target.bits))
        for j in range(predicted.shape[1]):
            compare(label, f"bit_{j+1}", predicted[:, j], target.bits[:, j], "packing mismatch", False)
    delta = release.ticks - source.ticks
    compare("source_to_release", "timestamp_us", source.ticks, release.ticks,
            "recorded clock differs; no time shift applied", False)
    old_edges, new_edges = transitions(work.bits), transitions(release.bits)
    for j in range(work.bits.shape[1]):
        reason = "ordered subset" if j < count else "unused bit"
        compare("work_to_release", f"bit_{j+1}", work.bits[:, j], release.bits[:, j], reason, not failures)
        compare("work_to_release", f"edge_{j+1}", old_edges[:, j], new_edges[:, j],
                reason, not failures, 1)
    summary = dict(samples=len(source.samples), source=len(source.names), wide=len(wide),
                   declared=count, mismatched_bits=failures,
                   changed_channels=int(np.count_nonzero(np.any(work.bits[:, :count] != release.bits[:, :count], axis=0))),
                   source_edges=int(np.count_nonzero(transitions(source.bits[:, narrow]))),
                   release_edges=int(np.count_nonzero(new_edges[:, :count])),
                   edge_errors=int(np.count_nonzero(transitions(source.bits[:, narrow]) != new_edges[:, :count])),
                   work_padding_edges=int(np.count_nonzero(old_edges[:, count:])),
                   work_padding=(np.flatnonzero(work.bits[:, count:].any(axis=0)) + count + 1).tolist(),
                   release_padding_ones=int(release.bits[:, count:].sum()),
                   changed_ticks=int(np.count_nonzero(delta)), min_delta_us=int(delta.min()),
                   max_delta_us=int(delta.max()),
                   nominal_tick_errors=int(np.count_nonzero(release.ticks !=
                       np.arange(len(release.samples)) * 1_000_000 // source.rate)))
    return summary, mapping


def describe(bits):
    x = bits.astype(np.int8)
    changes = np.diff(x)
    rising = np.flatnonzero(changes == 1) + 2
    falling = np.flatnonzero(changes == -1) + 2
    # Only bounded one-sample events, both high and low, no invented boundary edges.
    pulses = np.flatnonzero((x[1:-1] != x[:-2]) & (x[1:-1] != x[2:])) + 2
    return dict(
        count=len(x),
        first=int(x[0]),
        last=int(x[-1]),
        ones=int(x.sum()),
        fraction=float(x.mean()),
        rising=rising.tolist(),
        falling=falling.tolist(),
        single=pulses.tolist(),
        constant=not bool(np.any(changes)),
        packed_little_hex=np.packbits(x, bitorder="little").tobytes().hex(),
    )
