"""Review voltage layouts and apply approved position maps in memory.

Positions are one-based within the analog block. Samples are never modified.
"""
from collections import Counter, defaultdict
from hashlib import sha256
from itertools import permutations
import re

import numpy as np

from osc_tools.data_management.channel_phases import phase_from_name


_NAME = re.compile(r"U\s*\|\s*([^|]+?)\s*\|\s*phase\s*:\s*([ABCАВС])", re.I)
_LETTERS = str.maketrans("АВС", "ABC")
_VOLTAGE = re.compile(r"U\s*\|\s*(BusBar|CableLine)-(\d+)\s*\|\s*phase:\s*(AB|BC|CA|BA|CB|AC|[ABCN])")
_LINE_NAMES = {"BA": "AB", "CB": "BC", "AC": "CA"}
_SOURCE_U = re.compile(r"U([ВB]?)([12])СШ_?\s*(н-к|[ABC])?")
LINE_PHASES = ("AB", "BC", "CA")


def ordered_input_voltages(source):
    """Recognize the reviewed pair of isolated inputs after two bus triples.

    B/C and empty phase fields are two exports of this layout. Assign labels
    by input order only for the complete layout, never by a single key.
    """
    if len(source) == 8:
        slots = (4, 5, 6, 8)
        if ([source[i - 1][0].replace(" ", "") for i in slots] == ["VoltageUL12", "VoltageUL23"] * 2
                and all(source[i - 1][3].strip() in ("V", "В", "kV", "кВ") for i in slots)):
            return {pos: f"U | BusBar-{j // 2 + 1} | phase: {LINE_PHASES[j % 2]}"
                    for j, pos in enumerate(slots)}
    if len(source) != 16:
        return {}
    for start, section in ((0, "1"), (8, "2")):
        block = source[start:start + 8]
        for offset, kind in ((0, "U"), (4, "I")):
            for j, phase in enumerate("ABC"):
                if block[offset + j][0].strip() != f"{kind}{phase}.сш{section}":
                    return {}
        if not block[3][0].strip().startswith("Резерв"):
            return {}
        if block[7][0].strip() != f"Uвв{section}" or block[7][3].strip() not in ("В", "V", "кВ", "kV"):
            return {}
    if tuple(source[i][1].strip() for i in (7, 15)) not in (("B", "C"), ("", "")):
        return {}
    return {8 * i: f"U | CableLine-{i} | phase: {phase}"
            for i, phase in enumerate(LINE_PHASES[:2], 1)}


def source_voltage_names(source, positions):
    """Resolve verified original input/bus groups before projecting onto a copy.

    source contains (name, phase, circuit, unit) for each original analog.
    positions maps copy rows to one-based source positions, established separately
    by sample comparison. A dropped phase must not turn an ABC set into two lines.
    """
    if len(set(positions)) != len(positions) or any(not 1 <= i <= len(source) for i in positions):
        raise ValueError("invalid source positions")
    groups = defaultdict(list)
    for i, (name, phase, _, unit) in enumerate(source, 1):
        match = _SOURCE_U.fullmatch(name.strip())
        if not match:
            continue
        if unit not in ("V", "В", "B", "kV", "кВ"):
            return {}
        suffix = match[3]
        if suffix == "н-к" or phase in ("н-к", "н-"):
            if phase not in ("н-к", "н-") or suffix not in (None, "н-к"):
                return {}
            phase = "N"
        elif phase not in ("A", "B", "C") or suffix not in (None, phase):
            return {}
        groups[match[2], bool(match[1])].append((i, phase))

    names = {}
    for section in ("1", "2"):
        bus = groups[section, False]
        cable = groups[section, True]
        if [ph for _, ph in bus] not in (list("ABC"), list("ABCN")):
            continue
        phases = "".join(ph for _, ph in cable)
        labels = {"A": LINE_PHASES[:1], "B": LINE_PHASES[:1], "AC": LINE_PHASES[:2],
                  "ABC": list("ABC"), "ABCN": list("ABCN")}.get(phases)
        if not labels or cable[-1][0] >= bus[0][0]:
            continue
        for (i, _), phase in zip(cable, labels):
            names[i] = f"U | CableLine-{section} | phase: {phase}"
        for i, phase in bus:
            names[i] = f"U | BusBar-{section} | phase: {phase}"
    return {j: names[i] for j, i in enumerate(positions, 1) if i in names}


def voltage_name(name):
    """Use Latin AB, BC, CA for labels only. Never change sample polarity."""
    match = _VOLTAGE.fullmatch(name.translate(_LETTERS).strip())
    if not match or len(match[3]) != 2:
        return name
    end = len(name.rstrip())
    return name[:end - 2] + _LINE_NAMES.get(match[3], match[3]) + name[end:]


def incomplete_voltages(names):
    """Return locations with missing or duplicated single phases, excluding N and lines."""
    groups = defaultdict(list)
    for name in names:
        match = _NAME.fullmatch(name.strip())
        if match:
            groups[match[1].strip()].append(match[2].upper().translate(_LETTERS))
    return {place: phases for place, phases in groups.items() if sorted(phases) != list("ABC")}


def voltage_corrections(channels):
    """Propose simultaneous replacements by analog position for reviewed layouts.

    Supply the entire voltage block in CFG order. Never infer a section from
    amplitude or assign a free cable belonging to a different section.
    """
    rows = []
    buses = defaultdict(list)
    occupied = set()
    for pos, name in channels:
        match = _VOLTAGE.fullmatch(name.strip())
        if not match:
            if name.strip().startswith("U"):
                return {}
            continue
        kind, section, phase = match.groups()
        rows.append((pos, kind, section, phase))
        if kind == "CableLine":
            occupied.add(section)
        else:
            buses[section].append((pos, phase))

    layout = [row[1:] for row in rows]
    changes = {}
    for pos, kind, section, phase in rows:
        if phase in _LINE_NAMES and (kind, section, _LINE_NAMES[phase]) not in layout:
            changes[pos] = f"U | {kind}-{section} | phase: {_LINE_NAMES[phase]}"
    paired = [(kind, section, phase) for section in ("1", "2")
              for kind, phases in (("BusBar", "ABCN"), ("CableLine", "A"))
              for phase in phases]
    if layout == paired:
        for pos, kind, section, _ in rows:
            if kind == "CableLine":
                changes[pos] = f"U | CableLine-{section} | phase: AB"

    for section, group in buses.items():
        if section in occupied:
            continue
        phases = sorted(ph for _, ph in group if ph != "N" and len(ph) == 1)
        lines = [(pos, _LINE_NAMES.get(ph, ph)) for pos, ph in group if len(ph) == 2]
        if phases != list("ABC") or len(set(ph for _, ph in lines)) != len(lines):
            continue
        for pos, ph in lines:
            changes[pos] = f"U | CableLine-{section} | phase: {ph}"
        if lines or section not in ("1", "2"):
            continue
        alias = str(int(section) + 2)
        single = buses.get(alias, [])
        if len(single) != 1 or single[0][1] != "A":
            continue
        start = single[0][0] - 1
        if [(pos, ph) for pos, ph in group if ph != "N"] == [
                (start, "A"), (start + 2, "B"), (start + 3, "C")]:
            changes[start] = f"U | CableLine-{section} | phase: AB"
            changes[start + 1] = f"U | BusBar-{section} | phase: A"
    return changes


def apply_voltage_map(cfg, corrections):
    """Return patched UTF-8 CFG bytes for one group of changes.csv rows.

    Match the original header, position, name and phase before any replacement.
    Never open paths from a map. The caller supplies the original bytes.
    """
    digest = sha256(cfg).hexdigest()
    lines = cfg.splitlines(keepends=True)
    count = int(lines[1].split(b",")[1].strip()[:-1])
    names = [line.decode().split(",")[1].strip() for line in lines[2:2 + count]]
    changed = set()
    for row in corrections:
        pos = int(row["position"])
        if row["sha256"] != digest or not 1 <= pos <= count or pos in changed:
            raise ValueError("wrong CFG or repeated/invalid analog position")
        fields = lines[pos + 1].decode().split(",")
        if (names[pos - 1], fields[2].strip()) != (row["before"], row["phase_before"]):
            raise ValueError("unexpected original voltage")
        name = row["after"]
        if not _VOLTAGE.fullmatch(name) or voltage_name(name) != name or phase_from_name(name) != row["phase_after"]:
            raise ValueError("invalid voltage name or phase")
        old = names[pos - 1]
        wrong_type = (re.fullmatch(r"I \| Bus-\d+ \| phase: [ABC]", old)
                      and fields[4].strip() in ("V", "В", "B", "kV", "кВ")
                      and row.get("reason") == "source_voltage")
        if not (_VOLTAGE.fullmatch(old) or wrong_type) or any(c in name for c in "\r\n"):
            raise ValueError("invalid voltage channel")
        for j, value in ((1, name), (2, row["phase_after"])):
            field = fields[j]
            fields[j] = field.replace(field.strip(), value) if field.strip() else value
        lines[pos + 1] = ",".join(fields).encode()
        names[pos - 1] = name
        changed.add(pos)
    counts = Counter(names)
    if any(counts[names[pos - 1]] != 1 for pos in changed):
        raise ValueError("voltage name collision")
    return b"".join(lines)


def voltage_groups(channels):
    """Yield nearby four-channel groups with a repeated phase and a shared bus.

    Input is (position, name). Do not join two complete three-phase sets.
    Keep both assignments of the repeated phase for independent testing.
    """
    rows = []
    phases = defaultdict(set)
    for pos, name in channels:
        match = _NAME.fullmatch(name.strip())
        if match:
            place = match[1].strip().casefold()
            phase = match[2].upper().translate(_LETTERS)
            rows.append((pos, place, phase))
            phases[place].add(phase)
    for start in range(len(rows) - 3):
        group = rows[start:start + 4]
        if group[-1][0] - group[0][0] > 5:
            continue
        counts = Counter(phase for _, _, phase in group)
        if len(counts) != 3:
            continue
        repeated = next(key for key in counts if counts[key] == 2)
        anchors = {place for _, place, phase in group if phase != repeated}
        if len(anchors) != 1:
            continue
        bus, = anchors
        candidates = [(pos, place) for pos, place, phase in group if phase == repeated]
        if not any(place == bus for _, place in candidates):
            continue
        if any(place != bus and len(phases[place]) != 1 for _, place in candidates):
            continue
        for test, _ in candidates:
            triplet = {phase: pos for pos, _, phase in group if pos != test}
            yield test, tuple(triplet[phase] for phase in "ABC")


def voltage_evidence(values, candidate, abc):
    """Compare with all six signed differences on a common clock and scale.

    values contains calibrated samples by row, in the same units and P/S scale.
    The error is RMS(candidate - difference) / RMS(candidate), without fitting
    gain, delay, polarity or phase order. A minimum alone does not prove wiring.
    """
    positions = (candidate, *abc)
    if len(positions) != 4 or len(set(positions)) != 4 or min(positions) < 1:
        raise ValueError("expected four distinct analog positions")
    if values.ndim != 2 or max(positions) > values.shape[1] or len(values) < 2:
        raise ValueError("invalid voltage matrix")
    block = np.asarray(values[:, np.array(positions) - 1], dtype=np.float64)
    if not np.isfinite(block).all() or np.any(np.ptp(block, axis=0) == 0):
        raise ValueError("missing or constant voltage")
    signal = block[:, 0]
    scale = np.sqrt(np.mean(signal ** 2))
    rms = np.sqrt(np.mean(block ** 2, axis=0))
    phases = dict(zip("ABC", block[:, 1:].T))
    errors = {}
    for first, second in permutations("ABC", 2):
        residual = signal - (phases[first] - phases[second])
        errors[first + second] = float(np.sqrt(np.mean(residual ** 2)) / scale)
    return dict(candidate=candidate, abc=abc, rms=rms.tolist(), errors=errors)
