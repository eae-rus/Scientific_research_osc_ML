"""Replay the duplicate stage on the original v1–v3 control CFGs in memory."""
import csv
from collections import defaultdict, Counter
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path

from osc_tools.data_management.analog_plan import VERSION, plan_analogs
from .voltage_sources import OUT


def compare(item):
    (version, stage, key, digest), edits = item
    path = Path(next(iter(edits.values()))["CFG"])
    data = path.read_bytes()
    if sha256(data).hexdigest() != digest:
        raise ValueError(path)
    lines = data.decode("utf-8-sig").splitlines()
    n = int(lines[1].split(",")[1].strip()[:-1])
    source = [line.split(",")[1:5] for line in lines[2:n+2]]
    plan = plan_analogs(source, {})
    results = []
    for row in plan:
        old = row.source[0].strip()
        expected = edits.get(row.position)
        if expected:
            assert old == expected["before"]
            target = expected["after"]
            kind = expected.get("reason") or ("location" if old.split("|")[1] != target.split("|")[1] else "phase")
            status = "match" if row.name.strip() == target else "unresolved" if row.name.strip() == old else "divergence"
        elif old != row.name.strip() or row.source[1] != row.phase:
            target, status, kind = old, "new", row.reason
        else:
            continue
        results.append([version, stage, key, digest, row.position, old, row.source[1], target,
                        row.name, row.phase, status, kind, row.conflict or row.reason, VERSION])
    return results


def main():
    groups = defaultdict(dict)
    for v in ("v1", "v2", "v3"):
        with (OUT.parent / f"voltage-{v}/changes.csv").open(encoding="utf-8-sig") as stream:
            for r in csv.DictReader(stream, delimiter=";"):
                groups[v, r["stage"], r["key"], r["sha256"]][int(r["position"])] = r
    counts = Counter()
    with ThreadPoolExecutor(6) as pool, (OUT/"comparison.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow("version stage key sha256 position before phase_before target final phase status kind reason rule".split())
        for results in pool.map(compare, groups.items()):
            writer.writerows(results)
            counts.update((r[0], r[10], r[11]) for r in results)
    print(len(groups), counts)



def replay_sources():
    """Replay v2 source coordinates and v3 complete layouts on both CFG branches."""
    import json
    import warnings
    from .voltage_table import templates
    from osc_tools.data_management.renaming import _rename_duplicate_analog_signals_in_lines
    codes = {r["Key"]: r["universal_code"] for r in templates()}
    controls = defaultdict(list)
    for v in ("v2", "v3"):
        with (OUT.parent / f"voltage-{v}/changes.csv").open(encoding="utf-8-sig") as f:
            for row in csv.DictReader(f, delimiter=";"):
                controls[row["key"]].append(row)
    seen = set()
    missing = set(controls)
    outcomes = defaultdict(set)
    layouts = set()
    changes = Counter()
    with (OUT/"layout-check.csv").open("w", encoding="utf-8-sig", newline="") as audit, (
            OUT/"sources.jsonl").open(encoding="utf8") as f, (OUT/"source-check.csv").open(
            "w", encoding="utf-8-sig", newline="") as report, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        trace = csv.writer(audit, delimiter=";")
        trace.writerow("wave key sha256 position source phase circuit unit source_key proposal final phase_after reason conflict rule".split())
        writer = csv.writer(report, delimiter=";")
        writer.writerow("stage key sha256 position source_position source_key source_phase proposal final phase reason conflict expected rule".split())
        for line in f:
            wave, path, digest, key, source = json.loads(line)
            layout = str(source)
            if layout not in layouts:
                layouts.add(layout)
                planned = plan_analogs(source, codes)
                for r in planned:
                    trace.writerow([wave, key, digest, r.position, *r.source, r.key, r.proposal, r.name,
                                    r.phase, r.reason, r.conflict, VERSION])
                    if r.name != r.source[0]:
                        changes[r.reason] += 1
                second = plan_analogs([(r.name, r.phase, *r.source[2:]) for r in planned], codes)
                assert [(r.name, r.phase) for r in planned] == [(r.name, r.phase) for r in second]
            if key not in controls or (key, digest) in seen:
                continue
            missing.discard(key)
            seen.add((key, digest))
            data = Path(path).read_bytes()
            assert sha256(data).hexdigest() == digest
            try:
                lines = data.decode("utf-8-sig").splitlines(True)
            except UnicodeError:
                lines = data.decode("cp1251").splitlines(True)
            result, _, _ = _rename_duplicate_analog_signals_in_lines(lines, path, codes)
            assert not _rename_duplicate_analog_signals_in_lines(result, path, codes)[1]
            plan = plan_analogs(source, codes)
            for edit in controls[key]:
                pos = int(edit["position"])
                original = int(edit.get("source_position", pos))
                if edit["reason"] == "input_order":
                    original = {7:8, 14:16}[pos]
                if original > len(plan):
                    continue
                r = plan[original-1]
                assert result[original+1].split(",")[1:3] == [r.name, r.phase]
                outcomes[edit["reason"], edit["stage"], key, pos].add(r.name == edit["after"])
                writer.writerow([edit["stage"], key, digest, pos, original, r.key, r.source[1],
                                 r.proposal, r.name, r.phase, r.reason, r.conflict, edit["after"], VERSION])
    print("layout edits", changes)
    print("sources", len(seen), "layouts", len(layouts), "missing", len(missing),
          Counter((k[0], str(v)) for k,v in outcomes.items()))


def check_examples():
    """Exercise the public directory entry point on isolated copies of linked CFGs."""
    import tempfile
    import warnings
    from urllib.parse import urlparse, unquote
    from .voltage_sources import CONFIG
    from osc_tools.data_management.renaming import rename_analog_signals
    with (OUT/"templates.csv").open(encoding="utf-8-sig", newline="") as f:
        links = {u for r in csv.DictReader(f, delimiter=";") for u in r["CFG"].splitlines()}
    with tempfile.TemporaryDirectory(dir=OUT) as tmp, warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        copies = {}
        for i, url in enumerate(sorted(links)):
            src = Path(unquote(urlparse(url).path[1:]))
            dst = Path(tmp)/f"{i}.cfg"
            copies[dst] = src.read_bytes()
            dst.write_bytes(copies[dst])
        rename_analog_signals(tmp, CONFIG["dictionaries"][3])
        first = {path: path.read_bytes() for path in copies}
        rename_analog_signals(tmp, CONFIG["dictionaries"][3])
        for path, old in copies.items():
            assert first[path] == path.read_bytes()
            lines = old.splitlines(True)
            count = int(lines[1].split(b",")[1].strip()[:-1])
            for i, (before, after) in enumerate(zip(lines, first[path].splitlines(True), strict=True)):
                if 2 <= i < count+2:
                    a, b = before.split(b","), after.split(b",")
                    assert a[:1]+a[3:] == b[:1]+b[3:]
                else:
                    assert before == after
        print("public entry point", len(copies), "changed", sum(first[p] != copies[p] for p in copies))


if __name__ == "__main__":
    main()
    replay_sources()
    check_examples()
