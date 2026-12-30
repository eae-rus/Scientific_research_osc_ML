"""Private stage 09 inventory comparison. Never dereference historical paths."""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256, md5
from osc_tools.io.inventory import system_path
from itertools import combinations
import json
import os
from pathlib import Path
import re
from osc_tools.io.supply_links import SupplyIndex, brs_shape
from .voltage_sources import ROOT, CONFIG

OUT = ROOT / "links09"


def read(p):
    return Path(p).read_text("utf-8-sig")


def table(name, header, rows):
    with (OUT / name).open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f, delimiter=";")
        w.writerow(header.split())
        w.writerows(rows)


def old(index):
    roots = [CONFIG["roots"]["october"], *CONFIG["waves"]]
    for filename, expected in [
        (
            "scan03.jsonl",
            "7850865647eaefa54ff69485035537ce5402cd94fe314363c0624570080efc05",
        ),
        (
            "occurrences03.jsonl",
            "c759b9c24722138065d56487a59432c51b6e49dfcf86f9474b4e46c662f0df76",
        ),
    ]:
        if sha256((ROOT / filename).read_bytes()).hexdigest() != expected:
            raise ValueError(filename)
    files = {}
    errors = Counter()
    with (ROOT / "scan03.jsonl").open(encoding="utf8") as f:
        for line in f:
            row = json.loads(line)
            if row.get("sha256"):
                key = row["wave"], row["path"]
                if key in files:
                    raise ValueError(key)
                files[key] = row
            else:
                errors[str(row["wave"]) + ":unhashed"] += 1
    with (ROOT / "occurrences03.jsonl").open(encoding="utf8") as f:
        for line in f:
            g = json.loads(line)
            if g["event"] != "group":
                continue
            wave = g["wave"]
            if not g["complete"]:
                errors[f"{wave}:{g['status']}"] += 1
                continue
            for p in g["components"]:
                r = files.get((wave, p["path"]))
                if not r and not p["chain"] and g["kind"] in {"osc", "cff", "parma"}:
                    try:
                        data = (system_path(roots[wave]) / p["path"]).read_bytes()
                    except OSError:
                        errors[f"{wave}:unavailable"] += 1
                        break
                    r = dict(
                        size=len(data),
                        sha256=sha256(data).hexdigest(),
                        md5=md5(data).hexdigest(),
                    )
                if p["chain"] or not r or r["size"] != p["size"]:
                    errors[f"{wave}:missing_hash"] += 1
                    break
                p.update(sha256=r["sha256"], md5=r["md5"])
            else:
                index.add(f"P1-{wave}", str(wave), g)
    return errors


def repeat(index, root):
    s = json.loads(read(ROOT / "transfer07.json"))
    if (
        s != json.loads(read(root / "summary.json"))
        or json.loads(read(root / "run.json"))["run_id"] != s["run_id"]
        or sha256((root / "SHA256.json").read_bytes()).hexdigest()
        != s["manifest_sha256"]
    ):
        raise ValueError("unexpected transfer")
    counts = Counter()
    with (root / "journals" / (s["attempt"] + ".jsonl")).open("rb") as f:
        for line in f:
            if b'"state": "origin"' not in line and b'"state": "copied"' not in line:
                continue
            event = json.loads(line)
            if event["run_id"] != s["run_id"]:
                raise ValueError("wrong run")
            g = event["data"]
            index.add("V1", g["root"], g)
            counts[event["state"]] += 1
    if counts != Counter(copied=s["counts"]["copied"], origin=s["counts"]["aliases"]):
        raise ValueError(counts)
    return s


def history(index):
    hs = {
        Path(f).stem.lower()
        for _, _, files in os.walk(CONFIG["roots"]["release13"])
        for f in files
        if f.lower().endswith(".cfg")
    }
    tables = {k: json.loads(read(CONFIG["tables"][k])) for k in "ABD"}
    a = tables["A"]
    br = defaultdict(list)
    for h, (name, _) in a.items():
        if name.lower().endswith(".brs"):
            br[name[:-4].lower()].append(h)
    controls = Counter()

    def cases():
        for h in sorted(hs & a.keys()):
            name, path = a[h]
            if not name.lower().endswith(".cfg"):
                continue
            marker = bool(re.search("bresler|breseler|бреслер|бресслер", path, re.I))
            opts = br.get(name[:-4].lower(), [])
            controls[f"{int(marker)}:{min(2, len(opts))}"] += 1
            yield h, path, marker, len(opts), json.dumps(sorted(opts))

    table("bresler.csv", "H path marker candidates brs_H", cases())
    if (
        len(hs) != 50765
        or sum(controls.values()) != 50410
        or [controls[k] for k in ("0:1", "1:2", "1:0")] != [806, 50, 6]
    ):
        raise ValueError(controls)
    sources = Counter()

    def rows():
        for h in sorted(hs.union(index.by_h, *tables.values())):
            versions = sorted(index.by_h.get(h, ()))
            waves = sorted({o.supply for vid in versions for o in index.origins[vid]})
            labels = [k for k, t in tables.items() if h in t]
            sources[",".join(labels + ["release"] * (h in hs) + waves)] += 1
            yield (
                h,
                h in hs,
                *(json.dumps(t.get(h), ensure_ascii=False) for t in tables.values()),
                json.dumps(waves),
                json.dumps(versions),
            )

    table("history.csv", "H release A B D waves candidate_versions", rows())
    return dict(controls=controls, history=sources)


def output(index):
    outcomes = Counter()
    flags = Counter()
    totals = Counter()
    common = Counter()

    def origins():
        for vid in sorted(index.versions):
            groups = set()
            for o in sorted(index.origins[vid]):
                groups.add(("wave", o.supply))
                for _, chain, path, _ in o.paths:
                    first = (chain[0] if chain else path).replace("\\", "/")
                    groups.add(
                        (
                            "folder",
                            o.supply
                            + "/"
                            + (first.split("/")[0] if "/" in first else "."),
                        )
                    )
                yield vid, o.supply, o.root, json.dumps(o.paths, ensure_ascii=False)
            totals.update(groups)
            for kind in ("wave", "folder"):
                common.update(
                    combinations(sorted(g for g in groups if g[0] == kind), 2)
                )

    table("origins.csv", "version supply root components", origins())
    for kind in ("wave", "folder"):
        for pair in combinations(sorted(g for g in totals if g[0] == kind), 2):
            common.setdefault(pair, 0)
    table(
        "overlap.csv",
        "type left right n_left n_right shared fraction_left fraction_right",
        (
            (a[0], a[1], b[1], totals[a], totals[b], n, n / totals[a], n / totals[b])
            for (a, b), n in sorted(common.items())
        ),
    )
    table(
        "totals.csv",
        "type group versions",
        ((*k, n) for k, n in sorted(totals.items())),
    )

    def links():
        for vid, places, _, alts in index.plan({}):
            v = index.versions[vid]
            waves = {p.supply for p in places}
            state = (
                "both"
                if "V1" in waves and len(waves) > 1
                else "repeat_only"
                if "V1" in waves
                else "old_only"
            )
            decision = (
                "review" if alts else "exact_paths" if len(places) > 1 else "retain"
            )
            outcomes[state + ":" + decision] += 1
            flags.update({reason for _, reason in alts})
            if len(places) > 1:
                flags["multiple_paths"] += 1
            for other, why in alts or [
                (
                    vid if len(places) > 1 else "",
                    "same_slots" if len(places) > 1 else "single",
                )
            ]:
                yield (
                    v.kind,
                    v.legacy,
                    vid,
                    index.versions[other].legacy if other else "",
                    other,
                    v.main,
                    json.dumps(v.slots),
                    len(places),
                    state,
                    len(alts),
                    why,
                    "coverage_incomplete",
                    decision,
                    "",
                )

    table(
        "links.csv",
        "kind H version other_H other_version primary_sha256 slots origins coverage alternatives evidence limitation decision reviewer",
        links(),
    )
    if sum(outcomes.values()) != len(index.versions):
        raise ValueError("lost versions")
    return dict(
        outcomes=outcomes,
        flags=flags,
        origins=sum(map(len, index.origins.values())),
        versions=len(index.versions),
    )


def candidate_rows():
    from osc_tools.io.oscillogram import load_oscillogram
    from concurrent.futures import ThreadPoolExecutor

    roots = [CONFIG["roots"]["october"], *CONFIG["waves"]]
    headers = {}
    with (ROOT / "headers07-v2.jsonl").open(encoding="utf8") as f:
        for h, row, _ in map(json.loads, f):
            if isinstance(row, list) and row[-1] == 1:
                headers[h] = row[:3]
    buckets = defaultdict(dict)
    brs = {}
    dfr = defaultdict(set)
    missing = set()
    with (OUT / "links.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            vid = r["version"]
            if r["kind"] == "pair":
                cfg = next(h for role, _, h in json.loads(r["slots"]) if role == ".cfg")
                if cfg not in headers:
                    missing.add(vid)
                    continue
                na, rate, n = headers[cfg]
                buckets[na, n][vid] = rate
            elif r["kind"] == "bresler":
                brs[vid] = None
            elif r["kind"] == "ekra-dfr":
                dfr[tuple(sorted(h for _, _, h in json.loads(r["slots"])))].add(vid)
    print("pair versions outside single-rate index", len(missing), flush=True)
    with (OUT / "origins.csv").open(encoding="utf-8-sig", newline="") as f:
        for r in csv.DictReader(f, delimiter=";"):
            vid = r["version"]
            if vid not in brs or brs[vid] or r["supply"] == "V1":
                continue
            for role, chain, path, h in json.loads(r["components"]):
                if role == ".brs" and not chain:
                    root = system_path(roots[int(r["root"])])
                    src = root / path
                    if not src.is_relative_to(root) or ".." in Path(path).parts:
                        raise ValueError("outside wave")
                    brs[vid] = (src, h)

    def screen(vid):
        if not brs[vid]:
            return vid, None, "no local copy"
        path, h = brs[vid]
        try:
            data = path.read_bytes()
            if sha256(data).hexdigest() != h:
                return vid, None, "hash changed"
            return vid, brs_shape(data), ""
        except (ValueError, OSError) as exc:
            return vid, None, str(exc)

    used = set()

    def result(kind, vid, shape, error, aliases=""):
        if not shape:
            return kind, vid, aliases, "", "", "", error, 0, 0
        na, n, rate = shape
        used.add((na, n))
        rates = counts[na, n]
        return (
            kind,
            vid,
            aliases,
            na,
            n,
            rate,
            error,
            rates[rate],
            sum(rates.values()) - rates[rate],
        )

    counts = defaultdict(
        Counter, {key: Counter(options.values()) for key, options in buckets.items()}
    )
    with ThreadPoolExecutor(6) as pool:
        for v, shape, error in pool.map(screen, brs):
            yield result("bresler", v, shape, error)
    seen = set()
    for record in json.loads(read(ROOT / "dfr07.json")):
        parts = record["parts"]
        hashes = tuple(sorted(h for _, h in parts))
        vid = sha256(json.dumps(hashes).encode()).hexdigest()
        aliases = json.dumps(sorted(dfr.get(hashes, ())))
        try:
            paths = [system_path(roots[2]) / path for path, _ in parts]
            rec = load_oscillogram(paths[0])
            if sorted(
                sha256(p.read_bytes()).hexdigest() for p in rec.source_parts
            ) != list(hashes):
                raise ValueError("DFR parts changed")
            ((rate, n),) = rec.cfg.sample_rates
            if (rec.analog_count, n) != (record["analog"], record["samples"]):
                raise ValueError("DFR shape changed")
            seen.add(hashes)
            yield result("ekra-dfr", vid, (rec.analog_count, int(n), rate), "", aliases)
        except (ValueError, OSError) as exc:
            yield result("ekra-dfr", vid, None, str(exc), aliases)
    for na, n in sorted(used):
        for vid, rate in sorted(buckets.get((na, n), {}).items()):
            yield "pair", vid, "", na, n, rate, "", "", ""
    print(
        "DFR folders without matching complete record",
        sum(len(v) for k, v in dfr.items() if k not in seen),
    )


def main():
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--v1-root", type=Path)
    group.add_argument("--candidates", action="store_true")
    args = parser.parse_args()
    OUT.mkdir(exist_ok=True)
    if args.candidates:
        rows = list(candidate_rows())
        table(
            "candidates.csv",
            "kind source V1_folders analog samples rate error same_rate_count other_rate_count",
            rows,
        )
        print(Counter((r[0], r[6], bool(r[7])) for r in rows))
        return
    index = SupplyIndex()
    errors = old(index)
    transfer = repeat(index, args.v1_root)
    stats = output(index)
    print(stats, errors, flush=True)
    past = history(index)
    print(past["controls"])
    (OUT / "summary.json").write_text(
        json.dumps(
            dict(**stats, **past, errors=errors, transfer=transfer),
            indent=2,
            sort_keys=True,
        ),
        "utf8",
    )


if __name__ == "__main__":
    main()
