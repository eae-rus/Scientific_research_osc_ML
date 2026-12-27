"""Use python -m scripts.preprocessing. All detailed output is private."""
import argparse
from contextlib import nullcontext
from collections import Counter, defaultdict
import csv
import hashlib
import json
import ntpath
import os
from pathlib import Path
import platform
import re
import sys


def digest(path, algorithm="sha256"):
    with open(path, "rb") as stream:
        return hashlib.file_digest(stream, algorithm).hexdigest()


def unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate JSON key")
        result[key] = value
    return result


def read_json(path):
    with open(path, encoding="utf-8-sig") as stream:
        return json.load(stream, object_pairs_hook=unique)


def index(path):
    data = read_json(path)
    if not isinstance(data, dict):
        raise ValueError("expected index object")
    for key, value in data.items():
        if not re.fullmatch("[a-f0-9]{32}", key) or not (
            isinstance(value, list) and len(value) == 2
            and all(isinstance(v, str) and v.strip() for v in value)
        ):
            raise ValueError("invalid legacy index entry")
    return data


def rows(path):
    with open(path, encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        if not reader.fieldnames or len(set(reader.fieldnames)) != len(reader.fieldnames):
            raise ValueError("invalid CSV header")
        for row in reader:
            if None in row or None in row.values():
                raise ValueError("invalid CSV width")
            yield row


def files(root):
    root = Path(root).resolve(strict=True)
    if not root.is_dir():
        raise NotADirectoryError
    base = str(root)
    if os.name == "nt" and not base.startswith("\\\\?\\"):
        base = "\\\\?\\" + ("UNC\\" + base[2:] if base.startswith("\\\\") else base)

    pending = [base]
    while pending:
        folder = pending.pop()
        children = []
        with os.scandir(folder) as entries:
            for entry in sorted(entries, key=lambda e: e.name):
                if entry.is_symlink() or entry.is_junction():
                    raise ValueError("unexpected link")
                if entry.is_dir():
                    children.append(entry.path)
                elif entry.is_file():
                    yield Path(entry.path)
        pending.extend(reversed(children))


def pairs(paths):
    groups = defaultdict(dict)
    for path in paths:
        role = path.suffix.lower()
        if role in (".cfg", ".dat"):
            group = groups[str(path.with_suffix("")).casefold()]
            if role in group:
                raise ValueError("ambiguous component")
            group[role] = path
    complete, orphans = defaultdict(list), []
    for group in groups.values():
        if len(group) == 2:
            complete[group[".cfg"].stem.lower()].append((group[".cfg"], group[".dat"]))
        else:
            orphans.extend(group.values())
    return complete, orphans


def fingerprint(values):
    return hashlib.sha256(json.dumps(sorted(values), ensure_ascii=False).encode()).hexdigest()


def baseline(config, details=False):
    roots, tables = config["roots"], config["tables"]
    inputs = [*roots.values(), *tables.values(), *config["labels"].values(),
              *config["waves"], *config["dictionaries"]]
    if not all(Path(p).is_absolute() for p in inputs):
        raise ValueError("absolute input paths required")
    report = {"schema": 1, "python": platform.python_version(),
              "system": platform.system(), "code_sha256": digest(__file__),
              "tables": {k: digest(v) for k, v in tables.items()},
              "dictionaries": [digest(p) for p in config["dictionaries"]]}
    a, b, d = (index(tables[k]) for k in "ABD")
    delta = b.keys() - a.keys()
    common = d.keys() & b.keys()
    sets = {"A": set(a), "B": set(b), "D": set(d), "B-A": delta,
            "A-B": a.keys() - b.keys(), "D-B": d.keys() - b.keys(), "D&B": common,
            "delta_xor_common": delta ^ common,
            "AB_conflicts": {k for k in a.keys() & b.keys() if a[k] != b[k]},
            "BD_conflicts": {k for k in common if b[k] != d[k]}}
    report["extensions"] = {}
    for title, data in [("B-A", b), ("D-B", d)]:
        counts = Counter(ntpath.splitext(data[k][0])[1].lower() for k in sets[title])
        report["extensions"][title] = {k: counts[k] for k in (".cfg", ".brs", ".in", ".dat")}
        report["extensions"][title]["other"] = sum(counts.values()) - sum(report["extensions"][title].values())

    release, loose = pairs(files(roots["release13"]))
    work_root = Path(roots["work27"])
    work, orphans = pairs(p for folder in sorted(work_root.glob("f_network*"))
                          if folder.is_dir() for p in files(folder))
    if not release or not work:
        raise ValueError("empty release or predecessor")
    names = set(release)
    original_names = {cfg.stem for group in release.values() for cfg, _ in group}
    sets.update(release=names, work=set(work), missing_work=names - work.keys(),
                extra_work=work.keys() - names, missing_B=names - b.keys(),
                missing_A=names - a.keys(),
                non_cfg_B={k for k in names & b.keys() if not b[k][0].lower().endswith(".cfg")})
    report["pairs"] = {}
    for title, data, single in [("release", release, loose), ("work", work, orphans)]:
        report["pairs"][title] = dict(total=sum(map(len, data.values())),
            repeated=sum(len(v) - 1 for v in data.values()),
            orphan_roles=Counter(p.suffix.lower() for p in single))
    report["csv"] = {}
    metadata = {}
    for key in ("norm", "recorders", "objects"):
        column = "name" if key == "norm" else "ID записи"
        keys, records = Counter(), Counter()
        for row in rows(tables[key]):
            keys[row[column]] += 1
            records[tuple(row.values())] += 1
            if key == "norm" and row[column] == "nan":
                report["nan_other_fields_empty"] = all(not v for k, v in row.items() if k != column)
        exact = set(keys)
        keys = Counter(k.casefold() for k in keys.elements())
        metadata[key] = set(keys)
        sets["missing_" + key] = names - keys.keys()
        sets["extra_" + key] = keys.keys() - names
        report["csv"][key] = dict(rows=keys.total(), exact_matches=len(original_names & exact),
            folded_collisions=len(exact)-len(keys), matched=len(names & keys.keys()),
            duplicate_keys=keys.total()-len(keys), duplicate_rows=records.total()-len(records),
            nan=keys["nan"], key_counts_sha256=fingerprint(keys.items()))
    report["labels"] = {}
    pilot = {}
    for key, root in config["labels"].items():
        data, single = pairs(files(root))
        sets["label_" + key] = set(data)
        outside = data.keys() - a.keys()
        sets["outside_A_" + key] = outside
        report["labels"][key] = dict(names=len(data), pairs=sum(map(len, data.values())),
            orphans=len(single), outside_A=len(outside), outside_release=len(data.keys()-names),
            missing_metadata={k: len(data.keys()-v) for k, v in metadata.items()})
        if outside:
            pilot["label_" + key] = data[min(outside)][0]

    for key in ("norm", "recorders", "objects"):
        missing = sorted(sets["missing_" + key])
        report["csv"][key]["missing_lengths"] = Counter(map(len, missing))
        if missing:
            pilot[key] = release[missing[0]][0]
            report["csv"][key]["first_missing_dat_bytes"] = pilot[key][1].stat().st_size
    for i, path in enumerate(orphans):
        pilot[f"orphan_{i}"] = (path,)
    for name in sorted(sets["extra_work"]):
        if work[name][0][1].stat().st_size == 0:
            pilot["empty_dat"] = work[name][0]
    for row in rows(tables["renames"]):
        kind = row["old_name"][:1]
        name = ntpath.splitext(ntpath.basename(row["file_path"]))[0].lower()
        if kind in ("I", "U") and name in work:
            pilot.setdefault("rename_log_" + kind, work[name][0])

    october = list(files(roots["october"]))
    oct_pairs, single = pairs(october)
    expected = Counter(ntpath.basename(b[k][0]).casefold() for k in delta if b[k][0].lower().endswith(".cfg"))
    actual = Counter(p.name.casefold() for p in october if p.suffix.lower() == ".cfg")
    long_dat = [p for p in october if p.suffix.lower() == ".dat" and
                len(str(p).removeprefix("\\\\?\\")) >= 260]
    report["october"] = dict(pairs=sum(map(len, oct_pairs.values())), orphans=len(single),
        missing_cfg=(expected-actual).total(), extra_cfg=(actual-expected).total(),
        long_dat=len(long_dat), cfg_counts_sha256=fingerprint(actual.items()))
    if long_dat:
        pilot["long_dat"] = (long_dat[0],)
    for ext, limit in [(".dat", 12), (".brs", 12), (".in", 2)]:
        selected = [p for p in october if p.suffix.lower() == ext]
        matches = 0
        for i, path in enumerate(selected[:limit]):
            md5 = digest(path, "md5")
            matches += md5 in b and md5 in d
            pilot[f"oct{ext}_{i}"] = (path,)
        report["october"][ext] = dict(total=len(selected), checked=min(len(selected), limit),
                                       md5_in_both=matches)

    report["sample"] = {}
    wanted = defaultdict(set)
    for title, group in [("in_A", names & a.keys()), ("outside_A", names - a.keys())]:
        sample = sorted(group)[::max(1, len(group)//20)][:20]
        counts = Counter()
        for name in sample:
            cfg, dat = release[name][0]
            if dat.stat().st_size >= 10_000_000 or name not in work:
                continue
            old_cfg, old_dat = work[name][0]
            new_hash, old_hash = digest(dat, "md5"), digest(old_dat, "md5")
            counts["checked"] += 1
            counts["release_changed_name"] += new_hash != name
            counts["work_changed_name"] += old_hash != name
            counts["different_dat"] += new_hash != old_hash
            pilot[f"{title}_{counts['checked']}"] = (cfg, dat, old_cfg, old_dat)
            if new_hash == old_hash and digest(cfg) != digest(old_cfg):
                pilot.setdefault("same_dat_other_cfg", (cfg, dat, old_cfg, old_dat))
            if name in a:
                wanted[ntpath.splitext(ntpath.basename(a[name][0]))[0].casefold()].add(name)
        report["sample"][title] = counts
    found = set()
    report["waves"] = []
    for root in config["waves"]:
        counts = Counter()
        for path in files(root):
            ext = path.suffix.lower()
            if ext in (".cfg", ".brs", ".dfr", ".do", ".cff"):
                counts[ext] += 1
            if ext == ".cfg" and "legacy_export" not in pilot and (
                config.get("export_folder") and config["export_folder"] in path.parts
            ):
                dat = path.with_suffix(".dat")
                if dat.is_file():
                    pilot["legacy_export"] = (path, dat)
            if ext == ".dat" and path.stem.casefold() in wanted:
                md5 = digest(path, "md5")
                if md5 in wanted[path.stem.casefold()] and md5 not in found:
                    found.add(md5)
                    pilot[f"source_{len(found)}"] = (path,)
        report["waves"].append(counts)
    report["source_matches"] = len(found)
    report["sets"] = {k: dict(count=len(v), sha256=fingerprint(v)) for k, v in sets.items()}
    report["pilot"] = {key: [digest(p) for p in paths] for key, paths in pilot.items()}
    if details:
        report["private"] = dict(original_names=sorted(original_names),
            join_columns=["A", "B", "work", "norm", "recorders", "objects"],
            sets={k: sorted(v) for k, v in sets.items()},
            pilot={k: list(map(str, v)) for k, v in pilot.items()},
            join={n: [n in source for source in (a, b, work, metadata["norm"],
                  metadata["recorders"], metadata["objects"])] for n in sorted(names)})
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    report = commands.add_parser("baseline")
    report.add_argument("--config", required=True)
    report.add_argument("--details", action="store_true", help="Private output with paths and keys")
    snapshot = commands.add_parser("wave_files", help="Private JSONL with component hashes")
    snapshot.add_argument("--config", required=True)
    snapshot.add_argument("--prior", help="Trusted prefix of a previous local snapshot")
    snapshot.add_argument("--workers", type=int, default=1)
    reconcile = commands.add_parser("coverage", help="Private CSV for the October delivery")
    reconcile.add_argument("--config", required=True)
    reconcile.add_argument("--manifest", help="Trusted local wave_files JSONL")
    for command in ("inventory", "plan_import"):
        scan = commands.add_parser(command, help="Private JSONL, relative paths included")
        scan.add_argument("root")
        scan.add_argument("--hashes", action="store_true")
        scan.add_argument("--header-bytes", type=int, default=0)
        scan.add_argument("--archives", choices=["skip", "list", "nested"], default="skip")
        scan.add_argument("--max-depth", type=int, default=2)
        if command == "plan_import":
            scan.add_argument("--old-index", required=True)
    history = commands.add_parser("trace", help="Compare historical digital packing or analog CFG variants")
    modes = history.add_mutually_exclusive_group()
    modes.add_argument("--variants", type=int, default=0, help="Instead compare N multi-CFG examples")
    modes.add_argument("--chains", action="store_true", help="Trace P0 work/release pairs to all P1 candidates")
    modes.add_argument("--labels", action="store_true", help="Audit historical motor start and SPEF annotations")
    for name in ("config", "snapshot", "output"):
        history.add_argument("--" + name, required=True, type=Path)
    args = parser.parse_args()
    if args.command == "trace":
        from scripts.trace_preprocessing import trace
        result = trace(args.config, args.snapshot, args.output, args.variants, chains=args.chains, labels=args.labels)
        if args.labels:
            print(json.dumps(result["summary"]))
            return 0
        if args.chains:
            records = result["reports"]
            candidates = [c for r in records for c in r["candidates"].values()]
            print(json.dumps(dict(records=len(records), no_key=sum(not r["candidates"] for r in records),
                                  compared=sum(c["status"] == "compared" for c in candidates),
                                  diagnostic=sum(c["status"] == "diagnostic_zero_rates" for c in candidates),
                                  unsupported=sum(c["status"] == "unsupported" for c in candidates))))
            return 0
        if args.variants:
            print(json.dumps(dict(compared=len(result["reports"]))))
            return 0
        failures = sum(row["mismatched_bits"] for row in result["reports"])
        print(json.dumps(dict(occurrences=len(result["reports"]), packing_errors=failures)))
        return 2 if failures else 0
    if args.command == "baseline":
        print(json.dumps(baseline(read_json(args.config), args.details), sort_keys=True))
        return 0
    if args.command in {"coverage", "wave_files"}:
        if not sys.stdout.isatty() and hasattr(sys.stdout, "reconfigure"):
            sys.stdout.reconfigure(encoding="utf-8", newline="")
        from osc_tools.io.coverage import checked_records, coverage, wave_files
        config = read_json(args.config)
        if args.command == "wave_files":
            failed = False
            source = open(args.prior, encoding="utf-8-sig") if args.prior else nullcontext(())
            with source as prior:
                for record in wave_files(config, prior=prior, workers=args.workers):
                    failed |= "error" in record
                    print(json.dumps(record))
            return 2 if failed else 0
        indices = [index(config["tables"][k]) for k in "ABD"]
        if args.manifest:
            with open(args.manifest, encoding="utf-8-sig") as stream:
                counts = coverage(checked_records(config, stream), *indices, sys.stdout)
        else:
            counts = coverage(wave_files(config), *indices, sys.stdout)
        print(json.dumps(counts, sort_keys=True), file=sys.stderr)
        return 2 if counts.get("read_errors") else 0

    from osc_tools.io.inventory import inventory, plan_import
    policy = {key: getattr(args, key) for key in ("hashes", "header_bytes", "archives", "max_depth")}
    events = inventory(args.root, policy)
    if args.command == "plan_import":
        events = plan_import(events, index(args.old_index))
    incomplete = False
    for event in events:
        if "error" in event or event.get("ambiguous") or event.get("status") in {
            "missing_cfg", "missing_dat", "missing_do", "missing_config", "orphan_config",
            "orphan_sidecar", "empty", "ambiguous", "unreadable", "check_parts"
        }:
            incomplete = True
        print(json.dumps(event, sort_keys=True))
    return 2 if incomplete else 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except (OSError, ValueError, KeyError, TypeError, csv.Error) as exc:
        sys.exit(f"Preprocessing failed ({type(exc).__name__}). Check local inputs and table schemas.")
