"""Strict COMTRADE metadata and lossless channel blocks. Standard library only."""

import re
from dataclasses import dataclass
from datetime import datetime
from math import isfinite


def _require(ok, reason):
    if not ok:
        raise ValueError(reason)


def _number(value):
    _require(
        re.fullmatch(
            r"[+-]?(?:[0-9]+(?:\.[0-9]*)?|\.[0-9]+)(?:[eE][+-]?[0-9]+)?", value
        ),
        "invalid numeric field",
    )
    result = float(value)
    _require(isfinite(result), "nonfinite field")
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
    return (
        (delta.days * 86400 + delta.seconds) * 10**9 + int(fraction.ljust(9, "0")),
        precision,
    )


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


def parse_cfg(raw, encoding="utf-8-sig", *, cff=False, sequential=True):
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
    _require(min(a, d) >= 0 and a + d == int(total) > 0, "invalid counts")
    for offset, count, width in (
        (2, a, 10 if revision == "1991" else 13),
        (2 + a, d, 3 if revision == "1991" else 5),
    ):
        for i in range(count):
            row = fields(offset + i)
            _require(
                len(row) == width
                and (int(row[0]) == i + 1 if sequential else int(row[0]) > 0),
                "invalid channel row",
            )
            if offset + i < 2 + a:
                for number in row[5:12]:
                    _number(number)
                _require(width == 10 or row[12].upper() in ("P", "S"), "invalid P/S")
            else:
                _require(row[-1] in ("0", "1"), "invalid normal state")
    cursor = 2 + a + d
    network = _number(fields(cursor)[0])
    _require(network > 0 and len(fields(cursor)) == 1, "bad frequency")
    sections = int(lines[cursor + 1]) if cursor + 1 < len(lines) else -1
    _require(sections >= 0, "missing rate count")
    cursor += 2
    rates = []
    for _ in range(max(1, sections)):
        rate, end = fields(cursor)
        rate, end = _number(rate), int(end)
        _require(
            (rate > 0 or sections == rate == 0)
            and end > (rates[-1][1] if rates else 0),
            "invalid rate table",
        )
        rates.append((rate, end))
        cursor += 1
    _require(
        len(lines) == cursor + {"1991": 3, "1999": 4, "2013": 6}[revision],
        "unexpected CFG tail",
    )
    start, precision = _timestamp(lines[cursor], revision)
    trigger, other = _timestamp(lines[cursor + 1], revision)
    _require(precision == other, "mixed clock precision")
    kind = lines[cursor + 2].strip()
    if cff:
        kind = kind.upper()
    _require(kind in ("BINARY", "BINARY32", "FLOAT32", "ASCII"), "unsupported DAT")
    multiplier = 1 if revision == "1991" else _number(lines[cursor + 3].strip())
    _require(multiplier > 0, "invalid multiplier")
    if revision == "2013":
        zone, local = fields(cursor + 4)
        quality, leap = fields(cursor + 5)
        _require(
            all(
                re.fullmatch(r"(?:[+-]?[0-9]{1,2}(?:h[0-5][0-9])?|x)", v, re.IGNORECASE)
                for v in (zone, local)
            ),
            "invalid time extension",
        )
        _require(
            re.fullmatch("[0-9a-fA-F]", quality) and leap in ("0", "1", "2", "3"),
            "invalid time quality",
        )
    return Configuration(
        lines,
        encoding,
        revision,
        a,
        d,
        network,
        sections,
        tuple(rates),
        cursor,
        trigger - start,
        precision,
        kind,
        multiplier,
    )


def channel_block(data, encoding=None):
    """Read even a header fragment. Preserve whitespace, line endings and CFG numbers."""
    if encoding:
        text = data.decode(encoding)
    else:
        try:
            text = data.decode("utf8")
            encoding = "utf8"
        except UnicodeDecodeError:
            text = data.decode("cp1251")
            encoding = "cp1251"
    lines = text.splitlines(keepends=True)
    counts = re.fullmatch(
        r"\s*(\d+)\s*,\s*(\d+)A\s*,\s*(\d+)D\s*", lines[1] if len(lines) > 1 else ""
    )
    if not counts:
        raise ValueError("invalid counts")
    total, a, d = map(int, counts.groups())
    if total != a + d or not total or len(lines) < 2 + total:
        raise ValueError("truncated header")
    fields = [line.rstrip("\r\n").split(",") for line in lines[2 : 2 + total]]
    for i, row in enumerate(fields):
        if (
            len(row) not in ((10, 13) if i < a else (3, 5))
            or not row[0].strip().isdigit()
        ):
            raise ValueError(f"ambiguous row {i + 3}")
        if i >= a and row[-1].strip() not in ("0", "1"):
            raise ValueError("invalid digital normal state")
    return lines, fields, a, encoding


def validate_projection(fields, analog, full, count, positions):
    """Validate a supplied analog projection. Never guess a position from a label."""
    if (
        positions is None
        or len(positions) != analog
        or any(type(pos) is not int or not 1 <= pos <= count for pos in positions)
        or len(set(positions)) != analog
    ):
        raise ValueError("missing or ambiguous analog projection")
    if fields[analog:] != full[count:]:
        raise ValueError("digital projection requires an independent map")
    for row, pos in zip(fields[:analog], positions, strict=True):
        if row[1:] != full[pos - 1][1:]:
            raise ValueError("projection differs from original")
