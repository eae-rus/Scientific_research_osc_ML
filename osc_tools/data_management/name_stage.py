"""08c. Immutable CFG/DAT previews and explicit publication to a fresh copy."""

from collections import Counter
import csv
from dataclasses import dataclass
from hashlib import sha256
from pathlib import Path
import re

from .analog_plan import plan_analogs
from .channel_phases import phase_field_from_name
from .reviewed_names import RULE, VOLTS, verify_snapshot


def dictionary(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        result = {}
        for row in csv.DictReader(stream):
            key = row["Key"]
            if key in result or None in row or row["universal_code"] is None:
                raise ValueError("ambiguous dictionary row")
            result[key] = row["universal_code"]
    return result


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


APPROVED = "12b8944aabf4f9852e0eea2afc158125f138f2fcdc7332a7608614ec8ece1a26"
BASIS = "656da6c01c1d78f2f2ef591472a4bbdb026899cb23fc4a4e49f273323027474c"


def profile(analog, digital, response, decisions=None):
    verify_snapshot(analog, digital, response)
    if decisions is not None:
        path = Path(decisions)
        if (
            sha256(path.read_bytes()).hexdigest() != APPROVED
            or sha256(path.with_name("V3.csv").read_bytes()).hexdigest() != BASIS
        ):
            raise ValueError("changed V3-5..8 basis")
    return dictionary(analog), dictionary(digital), decisions is not None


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


def plan_cfg(data, analog, digital, approved=False):
    """Only edit name and explicit phase fields. Ambiguous CFG widths fail closed."""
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
    plan = plan_analogs([r[1:5] for r in fields[:a]], analog, reviewed=True)
    triples = cable_triples(plan) if approved else {}
    audit = []
    standard = set(digital.values()) - {"", "-", "?"}
    for i, f in enumerate(fields):
        kind, pos = ("A", i + 1) if i < a else ("D", i - a + 1)
        before = f[1]
        old_phase = f[2] if len(f) > 3 else ""
        hint = ""
        if i < a:
            r = plan[i]
            key, code, name, phase, reason, conflict = (
                r.key,
                r.proposal,
                r.name,
                r.phase,
                r.reason,
                r.conflict,
            )
            if pos in triples:
                name, reason = triples[pos], "В3-8"
                phase = phase_field_from_name(name, old_phase)
            extra = re.fullmatch(r"U([ABC])([34])КЛ \| phase:\1", key)
            if code is None and extra and pos not in triples:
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
        audit.append(
            dict(
                rule="08c.2" if approved else RULE,
                kind=kind,
                position=pos,
                number=f[0],
                key=key,
                source=before,
                phase_before=old_phase,
                circuit=f[3] if len(f) > 3 else "",
                unit=f[4] if i < a else "",
                y=f[-1] if i >= a else "",
                status=_status(code),
                proposal=code,
                hint=hint,
                final=name,
                phase_after=phase,
                reason=reason,
                conflict=conflict,
            )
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


@dataclass(frozen=True)
class Preview:
    path: Path
    cfg_hash: str
    dat_hash: str
    result: bytes
    rows: list


def preview(path, codes):
    path = Path(path)
    cfg = path.read_bytes()
    result, rows = plan_cfg(cfg, *codes)
    if plan_cfg(result, *codes)[0] != result:
        raise ValueError("second pass differs")
    return Preview(
        path,
        sha256(cfg).hexdigest(),
        sha256(path.with_suffix(".dat").read_bytes()).hexdigest(),
        result,
        rows,
    )


def apply_copy(plan, destination):
    """Never interpret a filename from a CSV or replace a source pair."""
    cfg = plan.path.read_bytes()
    dat = plan.path.with_suffix(".dat").read_bytes()
    if (
        sha256(cfg).hexdigest() != plan.cfg_hash
        or sha256(dat).hexdigest() != plan.dat_hash
    ):
        raise ValueError("pair changed after preview")
    target = Path(destination)
    target.mkdir(parents=True, exist_ok=False)
    for suffix, content in ((".dat", dat), (".cfg", plan.result)):
        with (target / ("record" + suffix)).open("xb") as out:
            out.write(content)
    return target / "record.cfg"


def preview_batch(paths, codes, folder):
    """Write inert JSONL so keys remain exact strings, including leading spaces."""
    import json
    from osc_tools.core.comtrade_custom import Comtrade

    plans, skipped = [], []
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=False)
    with (folder / "positions.jsonl").open("x", encoding="utf8") as report:
        for path in paths:
            try:
                item = preview(path, codes)
            except (ValueError, OSError) as exc:
                skipped.append((str(path), str(exc)))
                continue
            record = Comtrade()
            record._analog_channel_ids = [
                r["final"].strip() for r in item.rows if r["kind"] == "A"
            ]
            record._status_channel_ids = [
                r["final"].strip() for r in item.rows if r["kind"] == "D"
            ]
            columns = record.dataframe_channel_map()
            for row in item.rows:
                column = columns[row["kind"], row["position"]]
                entry = dict(
                    **row,
                    column=column,
                    cfg=item.cfg_hash,
                    dat=item.dat_hash,
                    output=sha256(item.result).hexdigest(),
                    pair=len(plans) + 1,
                )
                print(json.dumps(entry, ensure_ascii=False), file=report)
            plans.append(item)
    (folder / "skipped.json").write_text(
        json.dumps(skipped, ensure_ascii=False, indent=2), encoding="utf8"
    )
    return plans, skipped


def apply_batch(plans, destination):
    """The directory is new, and its numbering is the preview report's pair field."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=False)
    outputs = []
    for i, item in enumerate(plans, 1):
        path = apply_copy(item, destination / str(i))
        if (
            path.read_bytes() != item.result
            or sha256(path.with_suffix(".dat").read_bytes()).hexdigest()
            != item.dat_hash
        ):
            raise ValueError("copy verification failed")
        outputs.append(path)
    return outputs
