"""Trace selected P0 samples through the pinned P1 inventories, with no metadata transfer."""
import csv
import hashlib
import json
import ntpath
from pathlib import Path

from osc_tools.io.discrete_trace import analyze, decode
from osc_tools.io.inventory import system_path
from scripts.preprocessing import digest, index, read_json, rows


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _inside(root, name):
    parent = system_path(root).resolve(strict=True)
    path = system_path(parent / name).resolve(strict=True)
    _require(path.is_relative_to(parent), "path outside authorized root")
    return path


def _record(paths, sums, encoding, key=None):
    cfg, dat = paths
    _require(cfg.parent == dat.parent and cfg.stem.casefold() == dat.stem.casefold()
             and cfg.suffix.lower() == ".cfg" and dat.suffix.lower() == ".dat", "unpaired input")
    content = [p.read_bytes() for p in paths]
    _require([hashlib.sha256(v).hexdigest() for v in content] == sums, "snapshot mismatch")
    if key:
        _require(hashlib.md5(content[1]).hexdigest() == key, "unexpected original DAT")
    return decode(*content, encoding)


def _candidates(base, by_key):
    wanted = {}
    for row in rows(base / "legacy_candidates_05.csv"):
        key = row["legacy_name"]
        if key in by_key:
            numbers = row["occurrences03_group_lines_1based"].split(";")
            _require(len(numbers) == int(row["occurrences"]), "incomplete candidate set")
            for number in numbers:
                _require(int(number) not in wanted, "ambiguous line reference")
                wanted[int(number)] = key
    _require(set(wanted.values()) == set(by_key), "missing key")
    groups = []
    needed = set()
    with (base / "occurrences03.jsonl").open(encoding="utf8") as stream:
        for number, line in enumerate(stream, 1):
            if number not in wanted:
                continue
            group = json.loads(line)
            _require(group["kind"] == "pair" and group["complete"], "not a complete pair")
            parts = {part["role"]: part["path"] for part in group["components"]}
            _require(len(parts) == len(group["components"]) and all(
                not p["chain"] for p in group["components"]), "unsupported component layout")
            wave = group["wave"]
            needed.update((wave, path) for path in parts.values())
            groups.append((wanted.pop(number), wave, parts))
    _require(not wanted, "unresolved occurrence")
    checksums = {}
    with (base / "scan03.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            item = json.loads(line)
            ref = item["wave"], item["path"]
            if ref in needed:
                _require(ref not in checksums, "duplicate snapshot entry")
                checksums[ref] = item["sha256"]
    _require(needed == checksums.keys(), "missing component digest")
    return groups, checksums


def _variants(base, pilot, waves, a, b, out, limit):
    from osc_tools.io.analog_trace import compare_analog

    _require(limit > 0, "expected a positive number of examples")
    names = sorted(r["legacy_name"] for r in rows(base / "legacy_candidates_05.csv")
                   if int(r["cfg_versions"]) > 1)[:limit]
    _require(len(names) == limit, "not enough candidates")
    groups, sums = _candidates(base, set(names))
    candidates = {key: [] for key in names}
    for key, wave, parts in groups:
        _require(0 <= wave < len(waves), "unknown wave")
        candidates[key].append((wave, parts))
    reports = []
    for ordinal, key in enumerate(names, 1):
        versions, origins = {}, []
        data = None
        for wave, parts in candidates[key]:
            contents = {}
            for role, name in parts.items():
                path = _inside(waves[wave], name)
                contents[role] = path.read_bytes()
                _require(hashlib.sha256(contents[role]).hexdigest() == sums[wave, name],
                         "changed variant component")
            if data is not None:
                _require(data == contents[".dat"], "different DAT byte streams")
            data = contents[".dat"]
            _require(hashlib.md5(data).hexdigest() == key, "DAT key mismatch")
            cfg_hash = sums[wave, parts[".cfg"]]
            versions[cfg_hash] = contents[".cfg"]
            origins.append(dict(wave=wave, paths=parts, cfg_sha256=cfg_hash))
        _require(len(versions) == 2, "expected two CFG versions")
        if key in a:
            _require(a[key] == b[key], "historical tables disagree")
        result = compare_analog(*versions.values(), data)
        labels = [name for name, members in pilot["private"]["sets"].items()
                  if name.startswith("label_") and key in members]
        reports.append(dict(case=ordinal, legacy_name=key, cfg_sha256=list(versions),
                            dat_sha256=hashlib.sha256(data).hexdigest(), origins=origins,
                            table_A=a.get(key), table_B=b.get(key), labels_by_name=labels,
                            p0_join=pilot["private"]["join"][key], **result))
    result = dict(schema="analog_variants_v2", reports=reports, inputs=pilot["tables"],
                  join_columns=pilot["private"]["join_columns"])
    out.mkdir(parents=True, exist_ok=False)
    with (out / "diff.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["case", "legacy_name", "stage", "field", "position", "before", "after",
                         "expected", "reason", "test"])
        for row in reports:
            left, right = (next(o for o in row["origins"] if o["cfg_sha256"] == sha)
                           for sha in row["cfg_sha256"])
            lines = []
            for origin, encoding, checksum in zip((left, right), row["encodings"], row["cfg_sha256"]):
                path = _inside(waves[origin["wave"]], origin["paths"][".cfg"])
                raw = path.read_bytes()
                _require(hashlib.sha256(raw).hexdigest() == checksum, "configuration changed")
                lines.append(raw.decode(encoding).splitlines())
            prefix = [row["case"], row["legacy_name"], "candidate_1_to_2"]
            for j, field in enumerate(("index", "name", "phase", "circuit", "unit", "a", "b",
                                       "skew", "min", "max", "primary", "secondary", "side")):
                for position in row["changed"].get(field, []):
                    values = [(cfg[1+position].split(",") + [""] * 13)[j] for cfg in lines]
                    writer.writerow([*prefix, field, position, *values, False, "unresolved CFG", "analog_v2"])
            if row["encodings"][0] != row["encodings"][1]:
                writer.writerow([*prefix, "encoding", "", *row["encodings"], False,
                                 "decoder hypothesis", "analog_v2"])
            for offset, field in ((5, "start"), (6, "trigger")):
                times = [cfg[int(cfg[1].split(",")[0]) + offset] for cfg in lines]
                if times[0] != times[1]:
                    reason = "legacy placeholder" if any(row["placeholder"]) else "clock text"
                    writer.writerow([*prefix, field, "", *times, False, reason, "analog_v2"])
    (out / "variants.json").write_text(json.dumps(result, sort_keys=True, indent=2), encoding="utf8")
    return result


def _chains(base, pilot, cfg, waves, a, b, out):
    from osc_tools.io.analog_trace import analog_view, trace_analog_channels

    records = {}
    targets = {}
    for case, paths in pilot["private"]["pilot"].items():
        if not case.startswith(("in_A_", "outside_A_")):
            continue
        key = Path(paths[0]).stem
        _require(len(paths) == 4 and key not in records and all(Path(x).stem == key for x in paths),
                 "invalid pilot pair")
        join = pilot["private"]["join"][key]
        _require(join[:3] == [key in a, key in b, True] and a.get(key) == b.get(key),
                 "unresolved table link")
        views = {}
        for pos, tag in ((0, "release13"), (2, "work27")):
            pair = [_inside(cfg["roots"][tag], name) for name in paths[pos:pos+2]]
            _require(pair[0].parent == pair[1].parent and
                     [x.suffix.lower() for x in pair] == [".cfg", ".dat"], "unpaired pilot")
            content = [x.read_bytes() for x in pair]
            _require([hashlib.sha256(x).hexdigest() for x in content] == pilot["pilot"][case][pos:pos+2],
                     "changed pilot component")
            views[tag] = analog_view(*content)
        targets[key] = views
        records[key] = dict(case=case, legacy_name=key, p0_join=join, components=pilot["pilot"][case],
                            work_to_release=trace_analog_channels(views["work27"], views["release13"]),
                            labels_by_name=[tag for tag, names in pilot["private"]["sets"].items()
                                            if tag.startswith("label_") and key in names],
                            metadata_rows={}, renames=[], candidates={}, transfer=False)
    _require(records, "empty pilot")
    for tag in ("objects", "recorders", "norm", "renames"):
        for row in rows(cfg["tables"][tag]):
            if tag != "renames":
                key = row["name" if tag == "norm" else "ID записи"].casefold()
                if key in records:
                    counts = records[key]["metadata_rows"]
                    counts[tag] = counts.get(tag, 0) + 1
                    if tag == "norm":
                        records[key].setdefault("norm_status", []).append(row["norm"])
                continue
            key = ntpath.splitext(ntpath.basename(row["file_path"]))[0].lower()
            if key in records:
                i = int(row["line_index"]) - 2
                same = {stage: 0 <= i < len(view[1]) and view[1][i][1] == row["new_name"].strip()
                        for stage, view in targets[key].items()}
                records[key]["renames"].append(dict(line_index=i+2, matches_new_name=same))

    inventory = {row["legacy_name"]: row for row in rows(base / "legacy_candidates_05.csv")
                 if row["legacy_name"] in records}
    _require(inventory.keys() == records.keys(), "incomplete legacy index")
    found = {k for k, row in inventory.items() if int(row["occurrences"])}
    groups, sums = _candidates(base, found) if found else ([], {})
    for key, wave, parts in groups:
        _require(0 <= wave < len(waves), "unknown wave")
        data = {}
        for role, name in parts.items():
            data[role] = _inside(waves[wave], name).read_bytes()
            _require(hashlib.sha256(data[role]).hexdigest() == sums[wave, name], "candidate changed")
        _require(hashlib.md5(data[".dat"]).hexdigest() == key, "unexpected DAT")
        versions = records[key]["candidates"]
        sha = sums[wave, parts[".cfg"]]
        dat_sha = sums[wave, parts[".dat"]]
        if sha not in versions:
            try:
                source = analog_view(data[".cfg"], data[".dat"], inspect_zero_rates=True)
            except (ValueError, IndexError, KeyError) as exc:
                evidence = dict(status="unsupported", error=type(exc).__name__)
            else:
                comparison = trace_analog_channels(source, targets[key]["release13"])
                status = "diagnostic_zero_rates" if comparison["declared_sections"] == 0 else "compared"
                evidence = dict(status=status, **comparison)
            versions[sha] = dict(origins=[], dat_sha256=dat_sha, **evidence)
        _require(versions[sha]["dat_sha256"] == dat_sha, "different DAT under one key")
        versions[sha]["origins"].append(dict(wave=wave, paths=parts))
    for key, record in records.items():
        row = inventory[key]
        _require(len(record["candidates"]) == int(row["cfg_versions"]), "missing CFG variant")
        record["brs_hint"] = bool(int(row["bresler_hint_A"]))
        record["status"] = "candidates_only" if key in found else "no_local_dat_key"
    result = dict(schema="pilot_chains_v2", reports=list(records.values()),
                  join_columns=pilot["private"]["join_columns"], inputs=pilot["tables"])
    out.mkdir(parents=True, exist_ok=False)
    (out / "chains.json").write_text(json.dumps(result, sort_keys=True, indent=2), encoding="utf8")
    return result


def _confirmed_evidence(original, marked, rows_by_name):
    """Compare a marked derivative against its own SPEF copy, preserving channel order."""
    import numpy as np
    from osc_tools.io.analog_trace import analog_view
    from osc_tools.io.discrete_trace import marker_runs

    left, right = (analog_view(*pair) for pair in (original, marked))
    n = len(left[1])
    data = decode(*marked, right[0])
    markers, keep = [], []
    for i, name in enumerate(data.names):
        if name.strip().startswith("MLsignal_"):
            markers.append(dict(position=i+1, name=name.strip(), runs=marker_runs(data, i+1)))
        else:
            keep.append(i)
    buses = {row[0].strip() for row in rows_by_name if row[2] == "+"}
    active = {m["name"].split("_")[1] for m in markers if m["runs"]}
    if int(original[0].splitlines()[1].split(b",")[2].strip()[:-1]):
        src = decode(*original, left[0])
        same_inputs = ([data.names[i].strip() for i in keep] == [s.strip() for s in src.names]
                       and np.array_equal(src.bits[:, :len(src.names)], data.bits[:, keep]))
    else:
        same_inputs = not keep
    return dict(markers=markers, active=bool(active), bus_hit=bool(buses & active),
                same_inputs=same_inputs, analog_delta=len(right[1])-n,
                same_original_fields=left[1] == right[1][:n],
                same_original_values=np.array_equal(left[4], right[4][:, :n], equal_nan=True),
                same_clock=left[2][1:] == right[2][1:] and np.array_equal(left[3], right[3]),
                transfer=False)


def _labels(pilot, cfg, a, b, out):
    import re
    import numpy as np
    import openpyxl
    from collections import Counter, defaultdict
    from osc_tools.io.analog_trace import analog_view
    from osc_tools.io.discrete_trace import marker_runs
    from scripts.preprocessing import files, pairs

    roots = cfg["labels"]
    em = Path(roots["starts"]).parent / "Dataset EM v2.2.xlsx"
    oz = Path(roots["spef"]).parent / "overvoltage_report_T1_with_com_v1.8.csv"
    sources = [digest(em), digest(oz)]
    starts, spef = defaultdict(list), defaultdict(list)
    book = openpyxl.load_workbook(em, read_only=True, data_only=True)
    try:
        data = book.worksheets[0].values
        _require(next(data)[:4] == ("filename", "factor", "channel", "Проверка"), "unexpected EM schema")
        for row in data:
            if row[0]:
                key = ntpath.splitext(ntpath.basename(str(row[0])))[0].lower()
                starts[key].append(row[1:4])
    finally:
        book.close()
    with oz.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream, delimiter=";", strict=True):
            spef[row["filename"].lower()].append([row["bus"], row["group"], row["Проверка"]])
    controls = {Path(paths[0]).stem: case for case, paths in pilot["private"]["pilot"].items()
                if case.startswith(("in_A_", "outside_A_"))}
    reports = []
    summary = Counter()
    confirmed, orphan = pairs(files(roots["confirmed"]))
    _require(not orphan and set(confirmed) == set(pilot["private"]["sets"]["label_confirmed"]),
             "confirmed inventory changed")
    for tag, table in (("starts", starts), ("spef", spef)):
        groups, orphans = pairs(files(roots[tag]))
        _require(not orphans and set(groups) == set(pilot["private"]["sets"]["label_"+tag])
                 and sum(map(len, groups.values())) == pilot["labels"][tag]["pairs"],
                 "label inventory changed")
        if tag == "spef":
            _require(confirmed.keys() <= groups.keys(), "confirmed key missing from SPEF")
        summary[tag+"_table_only"] = len(table.keys() - groups.keys())
        for key, copies in sorted(groups.items()):
            _require(a.get(key) == b.get(key), "conflicting historical rows")
            for pair in copies:
                item = dict(tag=tag, key=key, rows=table.get(key, []), in_A=key in a,
                            confirmed_key=key in pilot["private"]["sets"]["label_confirmed"],
                            case=controls.get(key), transfer=False)
                reports.append(item)
                summary[tag] += 1
                if len(item["rows"]) != 1:
                    summary[tag+"_unresolved"] += 1
                raw = [q.read_bytes() for q in pair]
                item["hashes"] = [hashlib.sha256(x).hexdigest() for x in raw]
                if tag == "spef":
                    if item["confirmed_key"]:
                        item["confirmed_hashes"] = []
                        item["derivatives"] = []
                        for copy in confirmed[key]:
                            marked = [q.read_bytes() for q in copy]
                            item["confirmed_hashes"].append([hashlib.sha256(x).hexdigest() for x in marked])
                            evidence = _confirmed_evidence(raw, marked, item["rows"])
                            item["derivatives"].append(evidence)
                            if not evidence["active"]:
                                summary["confirmed_without_active"] += 1
                            elif not evidence["bus_hit"]:
                                summary["confirmed_other_bus"] += 1
                        if item["confirmed_hashes"] != [item["hashes"]]:
                            summary["confirmed_different"] += 1
                    if any(row[2] == "+" for row in item["rows"]) != item["confirmed_key"]:
                        summary["verification_mismatch"] += 1
                    if key not in controls:
                        continue
                view = analog_view(*raw)
                if tag == "starts":
                    rec = decode(*raw, view[0])
                    markers = {}
                    for i, name in enumerate(rec.names, 1):
                        if name.strip().startswith("MLsignal_"):
                            markers[i] = dict(name=name.strip(), runs=marker_runs(rec, i))
                    item["markers"] = markers
                    item["channel_counts"] = [sum(f[1] == str(row[1]).strip() for f in view[1])
                                              for row in item["rows"]]
                    buses = [re.search(r"\bBus-(\d+)\b", str(row[1])) for row in item["rows"]]
                    item["bus_matches"] = bool(len(buses) == len(markers) == 1 and buses[0] and
                        next(iter(markers.values()))["name"] == f"MLsignal_{buses[0][1]}_1_1_1")
                    if not item["bus_matches"] or item["channel_counts"] != [1]:
                        summary["channel_review"] += 1
                    if not any(m["runs"] for m in markers.values()):
                        summary["no_active_marker"] += 1
                if key not in controls:
                    continue
                case = controls[key]
                paths = pilot["private"]["pilot"][case][:2]
                _require(all(Path(name).stem == key for name in paths), "unpaired control")
                ready = [_inside(cfg["roots"]["release13"], name).read_bytes() for name in paths]
                _require([hashlib.sha256(x).hexdigest() for x in ready] == pilot["pilot"][case][:2],
                         "release changed")
                ref = analog_view(*ready)
                item.update(identical=raw == ready, same_clock=np.array_equal(view[3], ref[3])
                            and view[2][1:] == ref[2][1:], same_fields=view[1] == ref[1],
                            same_values=np.array_equal(view[4], ref[4], equal_nan=True))
                if tag == "starts":
                    other = decode(*ready, ref[0])
                    keep = [i for i in range(len(rec.names)) if i+1 not in markers]
                    item["same_remaining_inputs"] = (
                        [rec.names[i].strip() for i in keep] == [n.strip() for n in other.names]
                        and np.array_equal(rec.bits[:, keep], other.bits[:, :len(other.names)]))
    _require(sources == [digest(em), digest(oz)], "label tables changed")
    result = dict(schema="label_evidence_v1", summary=summary, sources=sources, reports=reports)
    out.mkdir(parents=True, exist_ok=False)
    (out / "labels.json").write_text(json.dumps(result, sort_keys=True, indent=2), encoding="utf8")
    return result


def trace(config, snapshot, output, variants=0, *, chains=False, labels=False):
    base = snapshot.resolve(strict=True).parent
    spec = read_json(snapshot)
    for name in ("p0.json", "occurrences03.jsonl", "scan03.jsonl", "legacy_candidates_05.csv"):
        _require(digest(base / name) == spec["sha256"][name], "changed snapshot")
    pilot = read_json(base / "p0.json")
    cfg = read_json(config)
    roots = cfg["roots"]
    waves = [roots["october"], *cfg["waves"]]
    out = system_path(output).resolve()
    for path in [*roots.values(), *waves, *cfg["labels"].values()]:
        root = system_path(path).resolve()
        _require(not out.is_relative_to(root) and not root.is_relative_to(out), "overlapping paths")
    for table in ("A", "B"):
        _require(digest(cfg["tables"][table]) == pilot["tables"][table], "changed legacy table")
    a, b = (index(cfg["tables"][table]) for table in ("A", "B"))
    if labels:
        return _labels(pilot, cfg, a, b, out)
    if variants or chains:
        tags = ("norm", "objects", "recorders") + (("renames", "D") if chains else ())
        for tag in tags:
            _require(digest(cfg["tables"][tag]) == pilot["tables"][tag], "changed metadata")
        if chains:
            return _chains(base, pilot, cfg, waves, a, b, out)
        return _variants(base, pilot, waves, a, b, out, variants)
    dictionaries = [path for path in cfg["dictionaries"] if "digital" in Path(path).name.lower()
                    and Path(path).suffix.lower() == ".csv"]
    _require(len(dictionaries) == 1, "ambiguous digital dictionary")
    dictionary = dictionaries[0]
    dictionary_sha = digest(dictionary)
    _require(dictionary_sha == pilot["dictionaries"][cfg["dictionaries"].index(dictionary)],
             "changed digital dictionary")
    codes = {}
    for row in rows(dictionary):
        _require(row["Key"] not in codes, "duplicate code")
        codes[row["Key"]] = row["universal_code"]

    by_key, ready = {}, {}
    for case in spec["cases"]:
        paths = pilot["private"]["pilot"][case]
        _require(len(paths) == 4, "expected release and work pairs")
        key = Path(paths[0]).stem
        _require(key not in by_key and key in a and a[key] == b[key] and a[key][0].lower().endswith(".cfg")
                 and all(Path(x).stem == key for x in paths), "legacy key not anchored")
        by_key[key] = case
        ready[key] = []
        for pos, tag in ((0, "release13"), (2, "work27")):
            pair = [_inside(roots[tag], x) for x in paths[pos:pos+2]]
            ready[key].append(_record(pair, pilot["pilot"][case][pos:pos+2], "utf-8-sig"))
    groups, sums = _candidates(base, by_key)
    out.mkdir(parents=True, exist_ok=False)
    reports = []
    with (out / "diff.csv").open("x", encoding="utf8", newline="") as log, \
            (out / "channels.csv").open("x", encoding="utf8", newline="") as channels:
        diff, mapping = csv.writer(log), csv.writer(channels)
        diff.writerow(["case", "occurrence", "legacy_name", "stage", "field", "sample",
                       "before", "after", "expected", "reason", "test"])
        mapping.writerow(["case", "occurrence", "source_position", "wide_bit", "release_bit",
                          "mapped_code", "source_edges", "work_bit_edges", "release_edges"])
        for ordinal, (key, wave, parts) in enumerate(groups, 1):
            _require(0 <= wave < len(waves), "unknown wave")
            case = by_key[key]
            paths = {role: _inside(waves[wave], name) for role, name in parts.items()}
            hashes = {role: sums[wave, name] for role, name in parts.items()}
            for role in set(parts) - {".cfg", ".dat"}:
                _require(digest(paths[role]) == hashes[role], "changed sidecar")
            source = _record([paths[".cfg"], paths[".dat"]], [hashes[".cfg"], hashes[".dat"]],
                             spec["cases"][case], key)
            release, work = ready[key]

            def emit(*values):
                diff.writerow([case, ordinal, key, *values, "discrete_trace_v1"])

            summary, positions = analyze(source, work, release, codes, emit)
            for src, old, new, code in positions:
                edge_counts = []
                for record, bit in ((source, src), (work, old), (release, new)):
                    if bit is not None:
                        values = record.bits[:, bit-1]
                        edge_counts.append(int((values[1:] != values[:-1]).sum()))
                    else:
                        edge_counts.append(None)
                mapping.writerow([case, ordinal, src, old, new, code, *edge_counts])
            reports.append(dict(case=case, occurrence=ordinal, wave=wave, components=hashes,
                                relative_paths=parts, legacy_name=key, table_A=a[key],
                                original_stem_match=paths[".cfg"].stem.casefold() ==
                                ntpath.splitext(ntpath.basename(a[key][0]))[0].casefold(),
                                release_link="name and P0 snapshot only", transfer=False, **summary))
    result = dict(schema="discrete_trace_v1", inputs=spec, dictionary=dictionary_sha,
                  indices={k: pilot["tables"][k] for k in ("A", "B")}, reports=reports,
                  outputs={file: digest(out / file) for file in ("diff.csv", "channels.csv")})
    (out / "report.json").write_text(json.dumps(result, indent=2, sort_keys=True), encoding="utf8")
    return result
