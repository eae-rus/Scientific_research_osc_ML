"""08a. Plan analog names on the complete original CFG, then project by position."""
from collections import defaultdict
from dataclasses import dataclass
import re

from .channel_phases import phase_field_from_name, phase_from_name
from .voltage_review import (
    LINE_PHASES, _VOLTAGE, possible_alias, residual_labels, ordered_input_voltages, source_voltage_names, voltage_name,
)

VERSION = "08a.1"
VOLTS = {"В", "V", "B", "kV", "кВ", "mV", "мВ"}


def analog_key(name, phase):
    return name.replace(" ", "") + " | phase:" + phase.replace(" ", "")


@dataclass
class Analog:
    position: int
    source: tuple
    key: str
    proposal: str | None
    name: str
    reason: str
    conflict: str = ""
    layout_conflict: bool = False

    @property
    def phase(self):
        if self.reason == "original" and (self.conflict == "unit" or not _VOLTAGE.fullmatch(self.name.strip())):
            return self.source[1]
        return phase_field_from_name(self.name, self.source[1])


def plan_analogs(source, codes, positions=None, *, reviewed=False):
    """positions, if supplied, is an independently verified copy-to-source mapping."""
    rows = []
    for i, fields in enumerate(source, 1):
        name, phase, circuit, unit = fields
        key = analog_key(name, phase)
        code = codes.get(key)
        use = code not in (None, "", "-", "?") and not phase_from_name(name)
        row = Analog(i, tuple(fields), key, code, code if use else name,
                     "dictionary" if use else "original")
        if use and (any(c in code for c in ",\r\n") or code.rstrip().endswith("phase:")):
            row.name, row.reason, row.conflict = name, "original", "invalid_code"
        if use and code.startswith("I |") and unit.strip() in VOLTS:
            row.name, row.reason, row.conflict = name, "original", "unit"
        rows.append(row)

    special = ordered_input_voltages(source)
    special.update(source_voltage_names(source, range(1, len(rows)+1)))
    for i in range(len(rows)-2):
        if [r.key for r in rows[i:i+3]] == [f"TVSH21L{j}-N | phase:" for j in (1, 2, 3)]:
            for j, ph in enumerate("ABC", i+1):
                special[j] = f"U | BusBar-1 | phase: {ph}"
    inputs = defaultdict(list)
    for row in rows:
        match = re.fullmatch(r"Uвв([12]) \| phase:([BC]?)", row.key)
        if match and row.proposal not in (None, "-", ""):
            inputs[match[1]].append(row)
    for section, block in inputs.items():
        if any(r.position in special for r in block):
            continue
        if len(block) > 3 or block[-1].position - block[0].position != len(block)-1:
            for r in block:
                r.conflict = "input_boundary"
            continue
        if len(block) == 3 and any(r.source[1].strip() not in ("", phase)
                                    for r, phase in zip(block, "ABC", strict=True)):
            for r in block:
                r.layout_conflict = True
        for r, label in zip(block, "ABC" if len(block) == 3 else LINE_PHASES):
            special[r.position] = f"U | CableLine-{section} | phase: {label}"

    if reviewed:
        from .reviewed_names import reviewed_names
        for pos, (name, decision) in reviewed_names(source).items():
            special.pop(pos, None)
            row = rows[pos-1]
            row.name, row.reason = name, decision
            row.conflict = "missing_phase" if decision.endswith(":unresolved") else ""

    groups = defaultdict(list)
    invalid = set()
    for row in rows:
        unit = row.source[3].strip()
        if row.position in special and (row.proposal == "?" or (row.proposal or "").startswith(("U |", "I |"))):
            row.name, row.reason, row.conflict = special[row.position], "source_layout", ""
        match = _VOLTAGE.fullmatch(row.name.strip().translate(str.maketrans("АВС", "ABC")))
        if not match:
            continue
        if unit not in VOLTS:
            invalid.add((match[1], match[2]))
            row.name, row.reason, row.conflict = row.source[0], "original", "unit"
            continue
        normalized = voltage_name(row.name)
        if normalized != row.name:
            row.name, row.reason = normalized, "direction"
        groups[match[1], match[2]].append((row, phase_from_name(row.name)))
    historical = possible_alias(groups) and all(r.reason == "original" for r in rows)
    for place, group in groups.items():
        if place in invalid:
            for r, _ in group:
                r.conflict = "unit"
        if all(r.reason == "В3-4" for r, _ in group):
            continue
        if len({r.source[2].strip() for r, p in group if p in ("A", "B", "C")}) > 1:
            for r, p in group:
                r.conflict = "circuit"
        # Do not infer missing source coordinates from historical free sections.
        if historical and any(p in ("A", "B", "C") for r, p in group):
            for r, _ in group:
                r.conflict = "source_required"
        if not any(r.conflict for r, _ in group):
            labels, issue = residual_labels([(r.position, p) for r, p in group])
            for r, phase in group:
                if r.position in labels:
                    r.name = r.name.rstrip()[:-1] + labels[r.position] + r.name[len(r.name.rstrip()):]
                    r.reason = "residual"
                elif issue and phase in ("A", "B", "C"):
                    r.conflict = issue
    by_name = defaultdict(list)
    for row in rows:
        by_name[row.name.strip()].append(row)
    for group in by_name.values():
        if len(group) > 1:
            for row in group:
                row.conflict = row.conflict or "duplicate"
    if positions is None:
        return rows
    positions = list(positions)
    if len(set(positions)) != len(positions) or any(not 1 <= i <= len(rows) for i in positions):
        raise ValueError("invalid source positions")
    return [rows[i-1] for i in positions]
