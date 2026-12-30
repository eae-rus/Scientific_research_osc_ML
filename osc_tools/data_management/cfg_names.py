"""Pure CFG naming rules. No filesystem or DAT access."""

import re
from collections import Counter

from osc_tools.io.cfg import channel_block, validate_projection

from .analog_plan import VOLTS as VOLT_UNITS
from .analog_plan import analog_key, plan_analogs
from .channel_phases import has_phase_conflict, phase_field_from_name
from .reviewed_names import RULE, VOLTS


def digital_proposal(name, code):
    if code is not None:
        if ("РПВ" in name.upper() and code.endswith(" | open")) or (
            "РПО" in name.upper() and code.endswith(" | close")
        ):
            return "check polarity"
        return ""
    relay = re.fullmatch(r" РНМ В([12]) Сраб\. ([ABC])", name)
    if relay:
        return f"PDR | Bus-{relay[1]} | phase: {relay[2]}"
    match = re.fullmatch(r" O\d+ Команда (отключение|включение) ([12])ВВ", name)
    if match:
        return f"IFB | Bus-{match[2]} | command " + (
            "open" if match[1] == "отключение" else "close"
        )
    return ""


def approved_digital(key, code):
    relay = re.fullmatch(r"D0([1-6])\. (РПВ|РПО) Q([123])", key)
    if relay and int(relay[1]) == 2 * int(relay[3]) - (relay[2] == "РПВ"):
        state = "close" if relay[2] == "РПВ" else "open"
        return f"IFB | Bus-{relay[3]} | {state}", "В3-5"
    command = re.fullmatch(
        r"(?:[A-ZА-Я]+[0-9]+ +)?Команда (отключение|включение) ([12])ВВ", key.strip()
    )
    if command and code is None:
        action = "open" if command[1] == "отключение" else "close"
        return f"IFB | Bus-{command[2]} | command {action}", "В3-6"
    hint = digital_proposal(key, code)
    if hint.startswith("PDR |"):
        return hint, "В3-7"
    return None


def cable_triples(plan):
    """Only a single full adjacent ABC block may claim each unoccupied cable."""
    changes = {}
    for section in "34":
        targets = [f"U | CableLine-{section} | phase: {p}" for p in "ABC"]
        keys = [f"U{p}{section}КЛ | phase:{p}" for p in "ABC"]
        group = [r for r in plan if r.key in keys]
        if [r.key for r in group] != keys or group[-1].position - group[
            0
        ].position != 2:
            continue
        if any(
            r.proposal is not None or r.source[3].strip() not in VOLTS for r in group
        ):
            continue
        occupied = {t.replace(" ", "") for t in targets}
        if any(
            re.sub(r"\s+", "", n) in occupied
            for r in plan
            for n in (r.source[0], r.proposal or "", r.name)
        ):
            continue
        changes.update((r.position, t) for r, t in zip(group, targets))
    return changes


def _status(code):
    return {None: "absent", "": "blank", "-": "skip", "?": "review"}.get(code, "mapped")


def digital_target(key, code, old_phase, standard, has_phase):
    hint = digital_proposal(key, code)
    if key.strip() in standard:
        return key, old_phase, "standard", "", ""
    if hint:
        return (
            key,
            old_phase,
            "original",
            "polarity" if hint == "check polarity" else "proposal",
            hint,
        )
    if _status(code) == "mapped":
        if any(c in code for c in ",\r\n"):
            raise ValueError("unsafe target name")
        phase = phase_field_from_name(code, old_phase) if has_phase else old_phase
        return code, phase, "dictionary", "", ""
    return key, old_phase, "original", "", ""


def plan_names(
    data,
    analog,
    digital,
    *,
    profile,
    encoding=None,
    complete=True,
    original=None,
    positions=None,
):
    """Only edit name and explicit phase fields. Ambiguous CFG widths fail closed."""
    lines, fields, a, encoding = channel_block(data, encoding)
    if profile not in ("dictionary", RULE, "08c.2"):
        raise ValueError("unknown naming profile")
    approved = profile == "08c.2"
    # A verified projection uses the original layout, including omitted channels.
    source = fields[:a]
    if original is not None:
        _, full, count, _ = channel_block(original, encoding)
        source = full[:count]
        validate_projection(fields, a, full, count, positions)
    elif positions is not None:
        raise ValueError("projection needs original CFG")
    known = complete or original is not None
    plan = (
        plan_analogs([r[1:5] for r in source], analog, reviewed=profile != "dictionary")
        if known
        else []
    )
    triples = cable_triples(plan) if approved else {}
    audit = []
    standard = set(digital.values()) - {"", "-", "?"}
    for i, f in enumerate(fields):
        kind, pos = ("A", i + 1) if i < a else ("D", i - a + 1)
        before = f[1]
        old_phase = f[2] if len(f) > 3 else ""
        hint = ""
        source_pos = positions[i] if i < a and positions is not None else pos
        if not known:
            source_pos = None
            key = analog_key(before, old_phase) if i < a else before
            code = (analog if i < a else digital).get(key)
            name, phase, reason, conflict = (
                before,
                old_phase,
                "original",
                "source_required",
            )
        elif i < a:
            r = plan[source_pos - 1]
            key, code, name, phase, reason, conflict = (
                r.key,
                r.proposal,
                r.name,
                r.phase,
                r.reason,
                r.conflict,
            )
            if source_pos in triples:
                name, reason = triples[source_pos], "В3-8"
                phase = phase_field_from_name(name, old_phase)
            extra = re.fullmatch(r"U([ABC])([34])КЛ \| phase:\1", key)
            if code is None and extra and source_pos not in triples:
                hint = f"U | CableLine-{extra[2]} | phase: {extra[1]}"
                conflict = "proposal"
        else:
            key = before
            code = digital.get(key)
            name, phase, reason, conflict, hint = digital_target(
                key, code, old_phase, standard, len(f) == 5
            )
            decision = approved_digital(key, code) if approved else None
            if decision:
                name, reason = decision
                conflict = hint = ""
                if len(f) == 5:
                    phase = phase_field_from_name(name, old_phase)
        if any(c in name for c in ",\r\n"):
            raise ValueError("unsafe target name")
        issues = []
        if i < a and known and plan[source_pos - 1].layout_conflict:
            issues.append("input_phase")
        if conflict and conflict != "duplicate":
            issues.append(conflict)
        for candidate in (before, name):
            if has_phase_conflict(candidate, old_phase):
                issues.append("phase")
            if (
                i < a
                and re.match(r"^I\s*\|", candidate.strip())
                and f[4].strip() in VOLT_UNITS
            ):
                issues.append("unit")
        # Historical profiles retain their exact writes. New dictionary plans defer conflicts.
        if profile == "dictionary" and issues:
            if name != before:
                hint = name
            name, phase = before, old_phase
            conflict = conflict or issues[0]
        action = (
            "apply"
            if (name, phase) != (before, old_phase)
            else ("defer" if issues else "keep")
        )
        audit.append(
            {
                "rule": profile,
                "kind": kind,
                "position": pos,
                "source_position": source_pos,
                "action": action,
                "issues": list(dict.fromkeys(issues)),
                "ps": f[12].strip() if i < a and len(f) == 13 else "",
                "number": f[0],
                "key": key,
                "source": before,
                "phase_before": old_phase,
                "circuit": f[3] if len(f) > 3 else "",
                "unit": f[4] if i < a else "",
                "y": f[-1] if i >= a else "",
                "status": _status(code),
                "proposal": code,
                "hint": hint,
                "final": name,
                "phase_after": phase,
                "reason": reason,
                "conflict": conflict,
            }
        )
        if (name, phase) != (before, old_phase):
            f[1] = name
            if len(f) > 3:
                f[2] = phase
            line = lines[i + 2]
            lines[i + 2] = ",".join(f) + line[len(line.rstrip("\r\n")) :]
    names = Counter(r["final"].strip() for r in audit)
    for r in audit:
        if names[r["final"].strip()] > 1 and not r["conflict"]:
            r["conflict"] = "duplicate"
    return "".join(lines).encode(encoding), audit
