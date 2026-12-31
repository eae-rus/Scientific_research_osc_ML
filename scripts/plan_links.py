"""Private stage 09 inventory comparison. Never dereference historical paths."""

import argparse
from contextlib import contextmanager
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

ROOT = Path("private/preprocessing")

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


def repeat(index, root, summary=None):
    """Validate the selected attempt before publishing any origins."""
    from pathlib import PurePosixPath
    from osc_tools.io.collection import _origin

    s = json.loads(read(ROOT / "transfer07.json")) if summary is None else summary
    manifest = (root / "SHA256.json").read_bytes()
    run = (root / "run.json").read_bytes()
    hashes = json.loads(manifest)
    if (
        s != json.loads(read(root / "summary.json"))
        or json.loads(run)["run_id"] != s["run_id"]
        or sha256(manifest).hexdigest() != s["manifest_sha256"]
        or hashes["run.json"] != sha256(run).hexdigest()
        or not re.fullmatch("[0-9a-f]{32}", s["attempt"])
    ):
        raise ValueError("unexpected transfer")
    key = "journals/" + s["attempt"] + ".jsonl"
    counts = Counter()
    digest = sha256()
    ready = {}
    outputs = {}
    pending = SupplyIndex()
    last = None
    with (root / key).open("rb") as stream:
        for line in stream:
            digest.update(line)
            event = json.loads(line)
            if event["run_id"] != s["run_id"] or last == "finished":
                raise ValueError("wrong attempt")
            last = event["state"]
            g = event["data"]
            if last == "outputs":
                vid = g["component_id"]
                if vid in outputs:
                    raise ValueError("duplicate outputs")
                outputs[vid] = (g["paths"], g["sha256"])
            elif last in {"copied", "verified", "origin"}:
                if event["origin"] != _origin(g):
                    raise ValueError("invalid origin")
                vid = pending.add("V1", g["root"], g)
                if last != "origin":
                    if vid in ready:
                        raise ValueError("duplicate completion")
                    ready[vid] = (
                        [
                            "groups/" + vid + "/" + PurePosixPath(p["path"]).name
                            for p in g["components"]
                        ],
                        [p["sha256"] for p in g["components"]],
                    )
                counts[last] += 1
    if digest.hexdigest() != hashes[key]:
        raise ValueError("journal checksum")
    if last != "finished" or g != {
        k: v for k, v in s.items() if k != "manifest_sha256"
    }:
        raise ValueError("unfinished attempt")
    if counts != Counter(
        copied=s["counts"]["copied"],
        verified=s["counts"]["verified"],
        origin=s["counts"]["aliases"],
    ):
        raise ValueError(counts)
    if outputs != ready or pending.versions.keys() != ready.keys():
        raise ValueError("unbound origin or outputs")
    for paths, values in outputs.values():
        for path, h in zip(paths, values, strict=True):
            if hashes.get(path) != h:
                raise ValueError("output checksum")
    for vid, v in pending.versions.items():
        if vid in index.versions and index.versions[vid] != v:
            raise ValueError("version conflict")
    index.versions.update(pending.versions)
    for target, source in [
        (index.origins, pending.origins),
        (index.by_main, pending.by_main),
        (index.by_h, pending.by_h),
    ]:
        for k, items in source.items():
            target[k].update(items)
    index.outputs = outputs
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
                yield (
                    vid,
                    o.supply,
                    o.root,
                    json.dumps(o.paths, ensure_ascii=False),
                    json.dumps(index.outputs[vid][0], ensure_ascii=False)
                    if o.supply == "V1"
                    else "",
                )
            totals.update(groups)
            for kind in ("wave", "folder"):
                common.update(
                    combinations(sorted(g for g in groups if g[0] == kind), 2)
                )

    table("origins.csv", "version supply root components outputs", origins())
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


def candidate_rows(source):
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
    with (source / "links.csv").open(encoding="utf-8-sig", newline="") as f:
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
    with (source / "origins.csv").open(encoding="utf-8-sig", newline="") as f:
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
            first, h = parts[0]
            paths = [
                system_path(p) / first
                for p in roots
                if (system_path(p) / first).is_file()
                and sha256((system_path(p) / first).read_bytes()).hexdigest() == h
            ]
            if len(paths) != 1:
                raise ValueError("ambiguous DFR source")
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


def registered_inputs(data):
    """Classic BRS only. Physical inputs are numbered from one."""
    from struct import unpack_from

    if data[:4] != bytes((2, 12, 7, 6)):
        return None
    na, nd = unpack_from("<HH", data, 182)
    pos = 192 + 13 * na + 4 - na % 4
    (trips,) = unpack_from("<H", data, pos)
    pos = (pos + 2 + 2 * trips + 3) // 4 * 4
    if pos + 2 * ((nd + 7) // 8) > int.from_bytes(data[12:16], "little"):
        raise ValueError("truncated registration mask")
    return nd, [i + 1 for i in range(nd) if data[pos + i // 8] & (1 << (i % 8))]


def si(label):
    label = label.strip().replace("В", "V").replace("А", "A")
    if label in ("кV", "kV", "кA", "kA"):
        return label[-1], 1000
    return label, 1


def sample_positions(n):
    import numpy as np

    return np.linspace(0, n - 1, min(n, 17), dtype=int)


def sample_features(view):
    """Keep the same positions and calibration as evidence. Never infer a link here."""
    import numpy as np

    fields, _, _, x, _, _ = view
    side = np.array([r[12] if len(r) == 13 else "S" for r in fields])
    if not np.isin(side, ["P", "S"]).all():
        raise ValueError("invalid side")
    ratio = np.array(
        [
            float(r[10]) / float(r[11]) if len(r) == 13 and r[12] == "S" else 1.0
            for r in fields
        ]
    )
    ratio *= np.array([si(r[4])[1] for r in fields])
    return (
        x[sample_positions(len(x))],
        side == "S",
        np.array([float(r[5]) for r in fields]),
        ratio,
    )


def screen_samples(native, features):
    """Necessary conditions for the two full comparisons; omit unit rejection conservatively."""
    import numpy as np

    x, secondary, step, ratio = features
    meta = native.cfg.analog_channels
    v = np.asarray(native.analog).T
    v = v[sample_positions(len(v))]
    primary = np.array([m.pors == "P" for m in meta])
    factor = np.where(
        secondary,
        np.where(primary, [m.secondary / m.primary for m in meta], 1.0),
        np.where(primary, 1.0, [m.primary / m.secondary for m in meta]),
    )
    nf = np.array(
        [
            (m.primary / m.secondary if m.pors == "S" else 1.0) * si(m.unit)[1]
            for m in meta
        ]
    )
    tol = np.abs(step) * 1.1 + 1e-6
    steps = np.abs(nf * [m.a for m in meta]) + np.abs(ratio * step)

    def close(a, b, bound):
        # NumPy 1.26 flattens finite operands but not array atol when NaNs occur.
        # Keep the candidate and channel axes aligned, including broadcast inputs.
        with np.errstate(invalid="ignore"):
            within = np.abs(a - b) <= bound + 3e-6 * np.abs(b)
        return (within & np.isfinite(b)) | (a == b) | (np.isnan(a) & np.isnan(b))

    # A failure at the first sample rules out that profile for the entire trace.
    first = close(v[0].astype(float) * factor, x[:, 0], tol).all(axis=1)
    other = close(x[:, 0] * ratio, v[0] * nf, steps + 1e-6).all(axis=1)
    first[first] = close(
        v.astype(float) * factor[first, None, :], x[first], tol[first, None, :]
    ).all(axis=(1, 2))
    other[other] = close(
        x[other] * ratio[other, None, :], v * nf, steps[other, None, :] + 1e-6
    ).all(axis=(1, 2))
    return first | other


def classic_codes(data, native):
    """Read signed classic BRS codes only when frame size and scaling are verified."""
    import numpy as np

    if data[:4] != bytes((2, 12, 7, 6)):
        return None
    offset = int.from_bytes(data[12:16], "little")
    n = native.total_samples
    stride, tail = divmod(len(data) - offset, n)
    if tail or stride < 2 * native.analog_count:
        return None
    codes = np.ndarray(
        (n, native.analog_count),
        dtype="<i2",
        buffer=data,
        offset=offset,
        strides=(stride, 2),
    )
    meta = native.cfg.analog_channels
    calibrated = codes * [m.a for m in meta] + [m.b for m in meta]
    return codes if np.array_equal(calibrated, np.asarray(native.analog).T) else None


@contextmanager
def brs_reader(bridge):
    import subprocess
    from tempfile import TemporaryDirectory
    from osc_tools.io.oscillogram import _read_bridge_output

    with TemporaryDirectory(dir=ROOT) as tmp:
        folder = Path(tmp) / "read"
        with subprocess.Popen(
            ["dotnet", str(bridge), "--bresler-stream", str(folder)],
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf8",
            bufsize=1,
        ) as proc:

            def read_record(path):
                if "\n" in str(path) or "\r" in str(path):
                    raise ValueError("invalid path")
                proc.stdin.write(str(path) + "\n")
                proc.stdin.flush()
                messages = []
                while True:
                    line = proc.stdout.readline()
                    if not line:
                        raise RuntimeError("bridge stopped")
                    if line.strip() == "0":
                        return _read_bridge_output(folder, path, False)
                    if line.strip() == "1":
                        raise ValueError(" ".join(messages))
                    messages.append(line.strip())

            try:
                yield read_record
            finally:
                proc.stdin.close()


@contextmanager
def checkpoints(path, signature):
    import sqlite3

    db = sqlite3.connect(path)
    try:
        db.execute(
            "CREATE TABLE IF NOT EXISTS results(id TEXT PRIMARY KEY, payload TEXT NOT NULL)"
        )
        db.execute("CREATE TABLE IF NOT EXISTS run(signature TEXT NOT NULL)")
        existing = db.execute("SELECT signature FROM run").fetchall()
        if not existing:
            db.execute("INSERT INTO run VALUES (?)", (signature,))
        elif existing != [(signature,)]:
            raise ValueError("different checkpoint inputs")
        db.commit()
        if db.execute("pragma quick_check").fetchone() != ("ok",):
            raise ValueError("bad checkpoint")
        yield db
        db.commit()
    finally:
        db.close()


def screen_groups(
    groups, pairs, get_pair, get_native, dest, controls, db=None, limit=None
):
    import numpy as np
    from osc_tools.io.analog_trace import analog_fingerprint
    from concurrent.futures import ThreadPoolExecutor
    from time import perf_counter

    counts = []
    done = set()
    comparisons = []
    errors = []
    if db is not None:
        for vid, payload in db.execute("SELECT id,payload FROM results ORDER BY id"):
            row, details, error = json.loads(payload)
            if row:
                counts.append(tuple(row))
            comparisons.extend(details)
            if error:
                errors.append(tuple(error))
            if not vid.startswith("pair-"):
                done.add(vid)
        print("restored", len(done), flush=True)
    start = len(done)

    def save(vid, row, details, error=None):
        if db is None:
            return
        db.execute(
            "INSERT INTO results VALUES (?,?)", (vid, json.dumps([row, details, error]))
        )
        done.add(vid)
        if len(done) % 100 == 0 or limit and len(done) - start >= limit:
            db.commit()
            if len(done) % 500 == 0:
                print("saved", len(done), flush=True)
            if limit and len(done) - start >= limit:
                raise InterruptedError("checkpoint requested")

    baseline = {
        (r["brs"], r["pair"])
        for r in controls
        if r["primary_close"] == "True" or r["within_P5"] == "True"
    }
    # Preserve the independent, time-matched potential miss for a separate full check.
    watch = {
        (r["brs"], r["pair"])
        for r in controls
        if float(r["start_us"]) == 0 and (r["brs"], r["pair"]) not in baseline
    }

    def feature(vid):
        try:
            view = get_pair(vid)
            return (
                vid,
                (sample_features(view), analog_fingerprint(view[4].T).ordered),
                None,
            )
        except (ValueError, OSError, IndexError, ZeroDivisionError) as e:
            return vid, None, str(e)

    with ThreadPoolExecutor(4) as pool:
        for shape, versions in sorted(
            groups.items(), key=lambda item: len(pairs[item[0]])
        ):
            versions = set(versions) - done
            if not versions:
                continue
            t = perf_counter()
            keys = []
            samples = []
            by_code = defaultdict(set)
            for key, sample, error in pool.map(feature, sorted(pairs[shape])):
                if error is not None:
                    errors.append(("pair", key, error))
                    if db is not None:
                        db.execute(
                            "INSERT OR IGNORE INTO results VALUES (?,?)",
                            ("pair-" + key, json.dumps([None, [], errors[-1]])),
                        )
                    continue
                keys.append(key)
                samples.append(sample[0])
                by_code[sample[1]].add(key)
            if not samples:
                for vid in versions:
                    errors.append(("brs", vid, "no readable pair in group"))
                    save(vid, None, [], errors[-1])
                continue
            features = tuple(np.stack(v) for v in zip(*samples))
            if len(keys) > 100:
                print(
                    "indexed",
                    shape,
                    len(keys),
                    round(perf_counter() - t, 2),
                    flush=True,
                )
            for vid in sorted(versions):
                try:
                    native, registration, codes = get_native(vid)
                except (OSError, ValueError) as e:
                    errors.append(("brs", vid, str(e)))
                    save(vid, None, [], errors[-1])
                    continue
                if (
                    native.analog_count,
                    native.total_samples,
                    native.cfg.sample_rates[0][0],
                ) != shape:
                    raise ValueError("native shape")
                t = perf_counter()
                keep = {
                    keys[i] for i in np.flatnonzero(screen_samples(native, features))
                }
                raw_hits = (
                    by_code.get(analog_fingerprint(codes.T).ordered, set())
                    if codes is not None
                    else set()
                )
                via_sample = keep.copy()
                keep.update(raw_hits)
                elapsed = perf_counter() - t
                forced = {w for v, w in watch if v == vid} - keep
                counts.append(
                    (
                        vid,
                        *shape,
                        len(pairs[shape]),
                        len(keys),
                        len(keep),
                        len(forced),
                        codes is not None,
                        len(raw_hits),
                        elapsed,
                    )
                )
                offset = len(comparisons)
                for w in sorted(keep | forced):
                    view = get_pair(w)
                    result = evidence(native, view, registration)
                    identical = (
                        np.array_equal(codes, view[4]) if codes is not None else None
                    )
                    if w in raw_hits and not identical:
                        raise ValueError("code comparison failed")
                    comparisons.append(
                        dict(
                            brs=vid,
                            pair=w,
                            screen=w in keep,
                            sample_match=w in via_sample,
                            identical_codes=identical,
                            native_offsets=json.dumps(
                                [m.b for m in native.cfg.analog_channels]
                            ),
                            decision="review",
                            reviewer="",
                            **result,
                        )
                    )
                save(vid, counts[-1], comparisons[offset:])
    if db is not None:
        db.commit()
        if set(v for vs in groups.values() for v in vs) != {r[0] for r in counts} | {
            v for kind, v, _ in errors if kind == "brs"
        }:
            raise ValueError("incomplete coverage")
    counts.sort()
    comparisons.sort(key=lambda r: (r["brs"], r["pair"]))
    errors = sorted(set(errors))
    hits = {
        (r["brs"], r["pair"])
        for r in comparisons
        if r["screen"] and (r["primary_close"] or r["within_P5"])
    }
    if not baseline or not baseline <= hits:
        raise ValueError("lost positive controls")
    table(
        "screen.csv",
        "brs analog samples rate total indexed kept forced codes_available code_hits seconds",
        counts,
    )
    table("matches.csv", " ".join(comparisons[0]), (r.values() for r in comparisons))
    if errors:
        table("deferred.csv", "kind version reason", errors)
    print("index", len(counts), len(comparisons), len(hits), len(errors))


def evidence(native, view, registration=None):
    import numpy as np
    from osc_tools.io.analog_trace import analog_fingerprint

    fields, header, clock, x, raw, record = view

    def unit(u):
        return u.strip().replace("В", "V").replace("А", "A")

    scaled = []
    for v, m, r in zip(native.analog, native.cfg.analog_channels, fields, strict=True):
        side = r[12] if len(r) == 13 else "S"
        if side not in ("S", "P"):
            raise ValueError("invalid scale")
        factor = (
            1
            if side == m.pors
            else m.primary / m.secondary
            if m.pors == "S"
            else m.secondary / m.primary
        )
        scaled.append(v.astype(float) * factor)
    y = np.asarray(scaled).T
    if x.shape != y.shape:
        raise ValueError("shape mismatch")
    mask = np.isnan(x)
    tol = np.abs(np.array([float(r[5]) for r in fields])) * 1.1 + 1e-6
    bits = (
        record.bits[:, : len(record.names)]
        if record
        else np.empty((len(x), 0), dtype=np.int8)
    )
    nb = np.asarray(native.status, dtype=np.int8).reshape(len(native.status), len(x)).T
    projection = "unverified"
    projected = None
    if registration is not None:
        total, positions = registration
        if len(positions) != nb.shape[1]:
            raise ValueError("registration mismatch")
        if bits.shape[1] == total:
            projection = "physical"
            projected = bits[:, np.array(positions, dtype=int) - 1]
        elif bits.shape[1] == len(positions):
            projection = "rank_candidate"
            projected = bits
    ticks = clock[:, 1].astype(float) * header[2]
    grid = np.arange(len(x)) * 1e6 / header[1]
    # Historical exports can specify their own transformer ratios.
    nf = np.array(
        [
            m.primary / m.secondary if m.pors == "S" else 1.0
            for m in native.cfg.analog_channels
        ]
    )
    xf = np.array(
        [
            float(r[10]) / float(r[11]) if len(r) == 13 and r[12] == "S" else 1.0
            for r in fields
        ]
    )

    native_units = [si(m.unit) for m in native.cfg.analog_channels]
    export_units = [si(r[4]) for r in fields]
    compatible = all(
        a == b and a in ("A", "V") for (a, _), (b, _) in zip(native_units, export_units)
    )
    nf = nf * [f for _, f in native_units]
    xf = xf * [f for _, f in export_units]
    ref = np.asarray(native.analog).T * nf
    export = x * xf
    steps = np.abs(nf * [m.a for m in native.cfg.analog_channels]) + np.abs(
        xf * [float(r[5]) for r in fields]
    )
    return dict(
        mapped_bit_errors=int(np.count_nonzero(nb != projected))
        if projected is not None
        else None,
        mapped_names=native.status_channel_ids
        == [record.names[i - 1] for i in positions]
        if projection == "physical" and record
        else None,
        native_edges=int(np.count_nonzero(np.diff(nb, axis=0))),
        export_edges=int(np.count_nonzero(np.diff(projected.astype(np.int8), axis=0)))
        if projected is not None
        else None,
        registration=json.dumps(registration),
        projection=projection,
        mapped_bits=np.array_equal(nb, projected) if projected is not None else None,
        mapped_edges=np.array_equal(
            np.diff(nb, axis=0), np.diff(projected.astype(np.int8), axis=0)
        )
        if projected is not None
        else None,
        different_positions=json.dumps(
            [
                registration[1][i]
                for i in np.flatnonzero(np.any(nb != projected, axis=0))
            ]
        )
        if projected is not None
        else None,
        encoding=record.encoding if record else "",
        si_compatible=compatible,
        declared_sides=all(len(r) == 13 for r in fields),
        primary_close=compatible
        and np.allclose(export, ref, atol=steps + 1e-6, rtol=3e-6, equal_nan=True),
        primary_exact=compatible and np.array_equal(export, ref, equal_nan=True),
        primary_steps=json.dumps(steps.tolist()),
        export_ratio=json.dumps(xf.tolist()),
        fmt=header[0],
        raw_dtype=raw.dtype.str,
        scale=json.dumps(
            [
                (
                    r[4],
                    r[5],
                    r[6],
                    r[12] if len(r) == 13 else "S",
                    m.unit,
                    m.pors,
                    m.primary,
                    m.secondary,
                )
                for r, m in zip(fields, native.cfg.analog_channels)
            ],
            ensure_ascii=False,
        ),
        source_bits=len(native.status),
        export_bits=len(bits.T),
        code_min=float(raw.min()),
        code_max=float(raw.max()),
        tick_non_grid=int(np.count_nonzero(np.abs(ticks - grid) > 0.000001)),
        raw=analog_fingerprint(raw.T).ordered,
        scaled=analog_fingerprint(x.T).ordered,
        native=analog_fingerprint(y.T).ordered,
        exact=np.array_equal(x, y, equal_nan=True),
        within_P5=np.allclose(y, x, atol=tol, rtol=3e-6, equal_nan=True),
        varying=analog_fingerprint(y.T).varying,
        missing=int(mask.sum()),
        same_mask=np.array_equal(mask, np.isnan(y)),
        units=all(
            unit(m.unit) == unit(r[4])
            for m, r in zip(native.cfg.analog_channels, fields)
        ),
        names=native.analog_channel_ids == [r[1] for r in fields],
        digital_names=native.status_channel_ids == (record.names if record else []),
        bits=np.array_equal(nb, bits),
        edges=np.array_equal(
            np.diff(nb, axis=0), np.diff(bits.astype(np.int8), axis=0)
        ),
        start_us=(native.start_timestamp - header[4][0]).total_seconds() * 1e6,
        trigger_us=(native.trigger_timestamp - header[5][0]).total_seconds() * 1e6,
        tick_hash=sha256(clock.astype("<f8").tobytes()).hexdigest(),
        grid_error_us=float(np.max(np.abs(ticks - grid))),
        native_tick_error_us=float(np.max(np.abs(ticks - native.time * 1e6))),
        changed_codes=int(np.count_nonzero(raw.astype("f4").astype(float) != raw))
        if header[0] == "BINARY32"
        else 0,
    )


def audit_dfr(root, source, dest, inventory, control=None, full=False, limit=None):
    from osc_tools.io.oscillogram import load_oscillogram, iter_ekra_records
    from osc_tools.io.analog_trace import analog_view
    from osc_tools.io.discrete_trace import decode

    def rows(name):
        with ((source if name == "candidates.csv" else inventory) / name).open(
            encoding="utf-8-sig", newline=""
        ) as stream:
            yield from csv.DictReader(stream, delimiter=";")

    index = SupplyIndex()
    repeat(index, root)
    pairs = defaultdict(set)
    ids = {}
    for r in rows("candidates.csv"):
        shape = (int(r["analog"] or 0), int(r["samples"] or 0), float(r["rate"] or 0))
        if r["kind"] == "pair":
            pairs[shape].add(r["source"])
        if r["kind"] == "ekra-dfr":
            ids[r["source"]] = shape
    pilot = {x["sha"] for x in json.loads(read(ROOT / "brs07-pilot.json"))}
    selected = {r["version"] for r in rows("links.csv") if r["primary_sha256"] in pilot}
    selected.update(
        sorted(
            r["source"]
            for r in rows("candidates.csv")
            if r["kind"] == "bresler"
            and r["same_rate_count"] == "1"
            and r["source"] not in selected
        )[:100]
    )
    # Keep the original pilot and add a deterministic slice of each multiplicity.
    strata = defaultdict(list)
    for row in rows("candidates.csv"):
        if row["kind"] == "bresler" and row["source"] not in selected:
            count = int(row["same_rate_count"])
            if 2 <= count <= 9:
                strata[count].append(row["source"])
    for versions in strata.values():
        selected.update(sorted(versions)[:10])
    brs = {
        r["source"]: (int(r["analog"]), int(r["samples"]), float(r["rate"]))
        for r in rows("candidates.csv")
        if r["source"] in selected and 1 <= int(r["same_rate_count"]) <= 9
    }
    if control:
        with (control / "brs.csv").open(encoding="utf-8-sig", newline="") as f:
            controls = list(csv.DictReader(f, delimiter=";"))
        wanted = {r["brs"] for r in controls}
        largest = set(sorted(pairs, key=lambda k: len(pairs[k]), reverse=True)[:3])
        cohorts = defaultdict(list)
        for row in rows("candidates.csv"):
            if row["kind"] != "bresler" or row["error"]:
                continue
            key = int(row["analog"]), int(row["samples"]), float(row["rate"])
            if key in largest:
                cohorts[key].append(row["source"])
        brs = {v: k for v, k in brs.items() if v in wanted}
        for k, versions in cohorts.items():
            for v in sorted(versions)[:12]:
                brs[v] = k
    if full:
        brs = {}
        excluded = []
        for r in rows("candidates.csv"):
            if r["kind"] != "bresler":
                continue
            if r["error"] or not int(r["same_rate_count"]):
                excluded.append((r["source"], r["error"] or "no same-rate candidate"))
                continue
            shape = int(r["analog"]), int(r["samples"]), float(r["rate"])
            if len(pairs[shape]) != int(r["same_rate_count"]):
                raise ValueError("candidate mismatch")
            brs[r["source"]] = shape
        table("outside.csv", "version reason", excluded)
    needed = set().union(*(pairs[k] for k in brs.values()))
    if not control:
        for k in ids.values():
            needed.update(pairs[k])
    roots = [system_path(p) for p in [CONFIG["roots"]["october"], *CONFIG["waves"]]]
    local = {}
    for r in rows("origins.csv"):
        vid = r["version"]
        if (
            (vid in needed or vid in brs)
            and (vid not in index.outputs or (full and vid in brs))
            and r["supply"] != "V1"
        ):
            local[vid] = [
                (roots[int(r["root"])] / path, h)
                for role, chain, path, h in json.loads(r["components"])
                if not chain and role in (".cfg", ".dat", ".brs")
            ]

    def checked(path, h):
        data = path.read_bytes()
        if sha256(data).hexdigest() != h:
            raise ValueError("changed component")
        return data

    from functools import lru_cache

    @lru_cache(maxsize=16)
    def get_pair(vid):
        parts = local.get(vid)
        if vid in index.outputs:
            parts = [(root / path, h) for path, h in zip(*index.outputs[vid])]
        files = {p.suffix.lower(): checked(p, h) for p, h in parts}
        cfg, dat = files[".cfg"], files[".dat"]
        enc, *view = analog_view(cfg, dat, include_codes=True)
        if enc == "cp1251" and any(r[4] in ("Ђ", "Є‚") for r in view[0]):
            alternative = cfg.decode("cp866").encode("utf8")
            _, *decoded = analog_view(alternative, dat, include_codes=True)
            if all(r[4] in ("А", "В", "кВ", "A", "V", "kV") for r in decoded[0]):
                enc, view = "cp866", decoded
        nd = int(cfg.splitlines()[1].split(b",")[2].strip()[:-1])
        return (*view, decode(cfg, dat, enc) if nd else None)

    if control:

        def get_native(vid):
            path, h = (
                local[vid][0]
                if vid in local
                else (root / index.outputs[vid][0][0], index.outputs[vid][1][0])
            )
            try:
                data = checked(path, h)
            except (OSError, ValueError):
                if vid not in index.outputs:
                    raise
                path = root / index.outputs[vid][0][0]
                data = checked(path, index.outputs[vid][1][0])
            native = reader(path)
            return native, registered_inputs(data), classic_codes(data, native)

        groups = defaultdict(list)
        for v, k in brs.items():
            groups[k].append(v)
        if full:
            signature = sha256((dest / "inputs.json").read_bytes()).hexdigest()
            with (
                checkpoints(dest / "progress.sqlite", signature) as db,
                brs_reader(os.environ["OSC_FORMATS_BRIDGE"]) as reader,
            ):
                return screen_groups(
                    groups, pairs, get_pair, get_native, dest, controls, db, limit
                )
        reader = load_oscillogram
        return screen_groups(groups, pairs, get_pair, get_native, dest, controls)
    cache = {v: get_pair(v) for v in sorted(needed)}
    print("decoded", len(cache), flush=True)

    def identity(hashes):
        return sha256(json.dumps(sorted(hashes)).encode()).hexdigest()

    records = {}
    for item in json.loads(read(ROOT / "dfr07.json")):
        parts = item["parts"]
        first, h = parts[0]
        (path,) = [
            p / first
            for p in roots
            if (p / first).is_file()
            and sha256((p / first).read_bytes()).hexdigest() == h
        ]
        rec = load_oscillogram(path)
        vid = identity(h for _, h in parts)
        if (
            identity(sha256(p.read_bytes()).hexdigest() for p in rec.source_parts)
            != vid
        ):
            raise ValueError("changed record")
        records[vid] = rec
    if records.keys() != ids.keys():
        raise ValueError("DFR inventory mismatch")
    report = []
    for vid, shape in ids.items():
        rec = records[vid]
        for other in sorted(pairs[shape]):
            report.append(
                dict(
                    dfr=vid,
                    pair=other,
                    decision="review",
                    reviewer="",
                    **evidence(rec, cache[other]),
                )
            )
    if len(report) != sum(
        int(r["same_rate_count"])
        for r in rows("candidates.csv")
        if r["kind"] == "ekra-dfr"
    ):
        raise ValueError("DFR candidate count")
    print(
        "comparisons",
        len(report),
        Counter((r["within_P5"], r["bits"]) for r in report),
        flush=True,
    )
    brs_report = []
    deferred = []
    for vid, shape in brs.items():
        path, h = (
            local[vid][0]
            if vid in local
            else (root / index.outputs[vid][0][0], index.outputs[vid][1][0])
        )
        data = checked(path, h)
        try:
            registration = registered_inputs(data)
            native = load_oscillogram(path)
        except (ValueError, OSError) as exc:
            deferred.extend((vid, other, str(exc)) for other in sorted(pairs[shape]))
            continue
        if (
            native.analog_count,
            native.total_samples,
            native.cfg.sample_rates[0][0],
        ) != shape:
            raise ValueError("BRS shape mismatch")
        for other in sorted(pairs[shape]):
            brs_report.append(
                dict(
                    brs=vid,
                    pair=other,
                    decision="review",
                    reviewer="",
                    **evidence(native, cache[other], registration),
                )
            )
    if len(brs_report) + len(deferred) != sum(len(pairs[k]) for k in brs.values()):
        raise ValueError("incomplete BRS comparison")
    if deferred:
        with (dest / "deferred.csv").open(
            "x", encoding="utf-8-sig", newline=""
        ) as stream:
            writer = csv.writer(stream, delimiter=";")
            writer.writerow(["brs", "pair", "error"])
            writer.writerows(deferred)
    print(
        "BRS",
        len(brs_report),
        Counter((r["within_P5"], r["bits"]) for r in brs_report),
        flush=True,
    )
    folders = []
    for vid, v in index.versions.items():
        if v.kind != "ekra-dfr":
            continue
        parts = {system_path(root / p): h for p, h in zip(*index.outputs[vid])}
        for p, h in parts.items():
            checked(p, h)
        seen = set()
        try:
            for rec in iter_ekra_records(list(parts)):
                group = {system_path(p) for p in rec.source_parts}
                if not group <= parts.keys() or group & seen:
                    raise ValueError("unexpected parts")
                seen.update(group)
                key = identity(parts[p] for p in group)
                folders.append((vid, key, len(group), key in records, ""))
            if seen != parts.keys():
                raise ValueError("unused components")
        except (ValueError, OSError) as exc:
            folders.append((vid, "", len(parts) - len(seen), False, str(exc)))
    print("folders", Counter((x[3], bool(x[4])) for x in folders))
    for filename, columns, data in [
        ("brs.csv", brs_report[0].keys(), [r.values() for r in brs_report]),
        ("dfr.csv", report[0].keys(), [r.values() for r in report]),
        ("folders.csv", ["folder", "record", "parts", "in_P1", "error"], folders),
    ]:
        with (dest / filename).open("x", encoding="utf-8-sig", newline="") as f:
            w = csv.writer(f, delimiter=";")
            w.writerow(columns)
            w.writerows(data)


def checksums(paths):
    import hashlib

    result = {}
    for path in paths:
        with path.open("rb") as stream:
            result[str(path)] = hashlib.file_digest(stream, "sha256").hexdigest()
    return result


def main():
    global CONFIG, OUT
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument("--v1-root", type=Path)
    group.add_argument("--candidates", action="store_true")
    group.add_argument("--audit-dfr", type=Path)
    parser.add_argument("--source", type=Path, default=ROOT / "links09")
    parser.add_argument("--dest", type=Path, required=True)
    parser.add_argument(
        "--screen-brs",
        type=Path,
        help="Completed control run with brs.csv; requires --audit-dfr",
    )
    parser.add_argument("--full-brs", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--stop-after", type=int)
    args = parser.parse_args()
    if (
        args.full_brs
        and not args.screen_brs
        or (args.resume or args.stop_after is not None)
        and not args.full_brs
    ):
        parser.error("full run needs --screen-brs and --full-brs")
    if args.screen_brs and not args.audit_dfr:
        parser.error("--screen-brs requires --audit-dfr")
    CONFIG = json.loads(read(ROOT / "config.json"))
    inputs = [
        ROOT / name
        for name in (
            "config.json",
            "transfer07.json",
            "scan03.jsonl",
            "occurrences03.jsonl",
            "headers07-v2.jsonl",
            "dfr07.json",
            "brs07-pilot.json",
        )
    ]
    inputs.extend(
        Path(p)
        for p in (
            "scripts/plan_links.py",
            "osc_tools/io/supply_links.py",
            "osc_tools/io/analog_trace.py",
            "osc_tools/io/discrete_trace.py",
            "osc_tools/io/oscillogram.py",
        )
    )
    if args.v1_root:
        inputs.extend(Path(CONFIG["tables"][k]) for k in "ABD")
    else:
        bridge = os.environ.get("OSC_FORMATS_BRIDGE")
        if not bridge:
            parser.error("set OSC_FORMATS_BRIDGE")
        inputs.append(Path(bridge))
        names = ["links.csv", "origins.csv"]
        if args.audit_dfr:
            names.append("candidates.csv")
        inventory = args.source
        if args.source == ROOT / "links09":
            previous = json.loads(read(ROOT / "links09-audit/before.json"))["hashes"]
        else:
            prior = json.loads(read(args.source / "complete.json"))
            if args.audit_dfr:
                inventory = Path(prior["inventory"])
            previous = {**prior["inputs"], **prior["outputs"]}
            for path, h in prior["inputs"].items():
                if (
                    path in {str(x) for x in inputs if x.suffix != ".py"}
                    and checksums([Path(path)])[path] != h
                ):
                    raise ValueError("changed upstream input " + path)
        files = [
            (args.source if name == "candidates.csv" else inventory) / name
            for name in names
        ]
        inputs.extend(files)
        for path, h in checksums(files).items():
            if previous[path] != h:
                raise ValueError("mixed input " + path)
    if args.screen_brs:
        controls = args.screen_brs / "brs.csv"
        manifest = args.screen_brs / "complete.json"
        old_run = json.loads(read(manifest))
        if checksums([controls])[str(controls)] != old_run["outputs"][str(controls)]:
            raise ValueError("changed controls")
        inputs.extend([manifest, controls])
    before = checksums(inputs)
    if args.source == ROOT / "links09" and not args.v1_root:
        for path, h in before.items():
            if path in previous and not path.endswith(".py") and previous[path] != h:
                raise ValueError(path)
    OUT = args.dest
    if args.full_brs:
        before.update(
            checksums([args.audit_dfr / "SHA256.json", args.audit_dfr / "summary.json"])
        )
        inputs.extend([args.audit_dfr / "SHA256.json", args.audit_dfr / "summary.json"])
    if args.resume:
        if (
            (OUT / "complete.json").exists()
            or not (OUT / "progress.sqlite").is_file()
            or json.loads(read(OUT / "inputs.json")) != before
        ):
            raise ValueError("not an unfinished matching run")
    else:
        OUT.mkdir(parents=True, exist_ok=False)
        (OUT / "inputs.json").write_text(json.dumps(before, indent=2), "utf8")
    if args.audit_dfr:
        try:
            audit_dfr(
                args.audit_dfr,
                args.source,
                OUT,
                inventory,
                args.screen_brs,
                args.full_brs,
                args.stop_after,
            )
        except InterruptedError as e:
            if str(e) != "checkpoint requested":
                raise
            print(e)
            return
    elif args.candidates:
        rows = list(candidate_rows(args.source))
        if len(rows) != len({(r[0], r[1]) for r in rows}):
            raise ValueError("duplicate candidate")
        table(
            "candidates.csv",
            "kind source V1_folders analog samples rate error same_rate_count other_rate_count",
            rows,
        )
    else:
        index = SupplyIndex()
        errors = old(index)
        transfer = repeat(index, args.v1_root)
        stats = output(index)
        past = history(index)
        (OUT / "summary.json").write_text(
            json.dumps(
                dict(**stats, **past, errors=errors, transfer=transfer),
                indent=2,
                sort_keys=True,
            ),
            "utf8",
        )
    if before != checksums(inputs):
        raise ValueError("inputs changed during run")
    state = dict(
        inventory=str(args.source),
        inputs=before,
        outputs=checksums(sorted(OUT.iterdir())),
    )
    (OUT / "complete.json").write_text(json.dumps(state, indent=2), "utf8")


if __name__ == "__main__":
    main()
