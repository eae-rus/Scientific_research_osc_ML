"""Independent read-only search and verified publication of complete file groups."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, ExitStack
import hashlib
import json
import os
from pathlib import Path, PurePosixPath, PureWindowsPath
import shutil
import tempfile
import time
import uuid

from .archive_reader import safe_archive_member
from .inventory import inventory, plan_import, system_path, _group, directories

FORMATS = ("pair", "cff", "bresler", "ekra-dfr", "ndr", "parma",
           "blackbox", "res3", "neva", "osc", "dex")
PROFILE = "search-1"
RULES = "components-1"


def _digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def _identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def _write(path, obj):
    with tempfile.NamedTemporaryFile("w", dir=path.parent, delete=False, encoding="utf8") as stream:
        tmp = Path(stream.name)
        json.dump(obj, stream, ensure_ascii=False, sort_keys=True)
        stream.flush()
        os.fsync(stream.fileno())
    tmp.replace(path)


def _link(path):
    return path.is_symlink() or getattr(path, "is_junction", lambda: False)()


def _check_folder(path):
    if _link(path) or not path.is_dir():
        raise ValueError("unsafe or missing run directory")


@contextmanager
def _lock(path):
    """Release automatically on process exit, including an interrupted run."""
    if _link(path):
        raise ValueError("unsafe lock")
    with path.open("a+b") as stream:
        stream.seek(0)
        if os.name == "nt":
            import msvcrt
            msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
        else:
            import fcntl
            fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        yield


def _check_source(path, part):
    stat = path.stat()
    if _link(path) or (stat.st_size, stat.st_mtime_ns) != (part["size"], part["mtime_ns"]):
        raise ValueError("source changed")


def _verify(folder, parts):
    _check_folder(folder)
    expected = {PurePosixPath(p["path"]).name: p for p in parts}
    if len(expected) != len(parts) or set(expected) != {p.name for p in folder.iterdir()}:
        raise ValueError("unexpected output components")
    for name, part in expected.items():
        path = folder / name
        if _link(path) or not path.is_file() or path.stat().st_size != part["size"] or _digest(path) != part["sha256"]:
            raise ValueError("output digest mismatch")


def _publish(job, destination):
    group, sources = job
    parts = group["components"]
    if len(group["component_id"]) != 64 or not all(c in "0123456789abcdef" for c in group["component_id"]):
        raise ValueError("invalid component identity")
    final = destination / "groups" / group["component_id"]
    for source, part in zip(sources, parts, strict=True):
        _check_source(source, part)
    if final.exists() or _link(final):
        _verify(final, parts)
        return "verified"
    with tempfile.TemporaryDirectory(dir=destination / "staging") as work:
        staged = Path(work) / "group"
        staged.mkdir()
        for source, part in zip(sources, parts):
            name = PurePosixPath(part["path"]).name
            if not safe_archive_member(name):
                raise ValueError("unsafe output name")
            shutil.copyfile(source, staged / name)
        _verify(staged, parts)
        for source, part in zip(sources, parts):
            _check_source(source, part)
        staged.rename(final)
    return "copied"


def _attempt(job, destination):
    try:
        return _publish(job, destination), None
    except (ValueError, OSError) as exc:
        return "failed", str(exc)


def copy_verified(plan, destination, journal, *, workers=1):
    """Consume bounded batches of (planned group, source paths) using one journal writer."""
    if not 1 <= workers <= 8:
        raise ValueError("workers must be in 1..8")
    for folder in ("groups", "staging"):
        _check_folder(destination / folder)
    from itertools import islice
    jobs = iter(plan)
    with ThreadPoolExecutor(max_workers=workers) as pool:
        while batch := list(islice(jobs, workers * 4)):
            for group, _ in batch:
                journal("pending", group)
            for (group, _), (state, error) in zip(batch, pool.map(
                    lambda job: _attempt(job, destination), batch)):
                journal(state, group, error)
                yield group, state


def _jobs(root, tag, profile, work, write, counts, on_file=None):
    extracted = {}
    policy = dict(profile["limits"], archives="nested", hashes=True)
    events = inventory(root, policy, extraction_root=work, extracted=extracted,
                       hash_kinds=set(profile["formats"]), on_file=on_file)
    dfr = defaultdict(list)
    archives = {}

    def groups():
        for event in events:
            if event["event"] == "group":
                if (event["kind"] == "ekra-dfr" and "ekra-dfr" in profile["formats"]
                        and event["status"] == "needs_header_grouping"):
                    item = event["components"][0]
                    dfr[tuple(item["chain"]), PurePosixPath(item["path"]).parent].append(item)
                else:
                    yield event
                continue
            write("observed", dict(event, root=tag))
            counts["files"] += event["event"] == "file"
            if event.get("error") or event.get("ambiguous"):
                counts["issues"] += 1
            if event.get("kind") == "archive" and not event["chain"]:
                archives[event["path"]] = event
        for parts in dfr.values():
            group = _group("ekra-dfr", parts)
            group["component_id"] = _identity(["dfr-folder", sorted(
                (PurePosixPath(p["path"]).name, p["sha256"]) for p in parts)])
            group.update(status="complete", complete=True)
            yield group

    for group in plan_import(groups(), {}, {"kinds": profile["formats"]}):
        group["root"] = tag
        counts["groups"] += 1
        if group["decision"] == "exclude":
            counts["excluded"] += 1
            write("excluded", group)
        elif not group["complete"]:
            counts["issues"] += 1
            counts["review"] += 1
            write("review", group)
        else:
            paths = [extracted[tuple(p["chain"]), p["path"]] if p["chain"] else root / p["path"]
                     for p in group["components"]]
            yield group, paths
    for name, part in archives.items():
        _check_source(root / name, part)


def _validate_previous(folder, run_id):
    """Never treat a partial output as ready. Only an unterminated final record may be ignored."""
    previous = set()
    for path in folder.glob("*.jsonl"):
        if _link(path):
            raise ValueError("unsafe journal")
        with path.open("rb") as stream:
            for line in stream:
                try:
                    entry = json.loads(line)
                except (json.JSONDecodeError, UnicodeError):
                    if line.endswith(b"\n"):
                        raise
                    break
                if entry["run_id"] != run_id:
                    raise ValueError("foreign journal")
                if entry["state"] in {"pending", "verified", "copied", "origin"}:
                    previous.add(entry["origin"])
    return previous


def _origin(group):
    return _identity([group["root"], group.get("component_id"),
                      [(p["chain"], p["path"]) for p in group["components"]]])


def _source_path(root, part):
    """Format the original path even when a Windows run is read on another OS."""
    if root.startswith("\\\\?\\UNC\\"):
        root = "\\\\" + root[8:]
    else:
        root = root.removeprefix("\\\\?\\")
    base = PureWindowsPath(root) if PureWindowsPath(root).drive else PurePosixPath(root)
    outer, *nested = [*part["chain"], part["path"]]
    return "!/".join([str(base / outer), *nested])


def _remember(group, roots, sources):
    kind = group["kind"]
    main = {"pair": ".cfg", "parma": ".do", "ndr": "f0"}.get(kind)
    for part in group["components"]:
        if main and part["role"] != main:
            continue
        md5 = part["md5"] if kind == "ekra-dfr" else group["candidate_md5"]
        path = _source_path(roots[group["root"]], part)
        sources[md5].append((group["component_id"], PurePosixPath(part["path"]).name, path))


def _source_tables(sources, ready):
    legacy, paths, conflicts = {}, {}, []
    for md5, rows in sources.items():
        valid = [(key, name, path) for key, name, path in rows if key in ready]
        if not valid:
            continue
        paths[md5] = sorted({path for _, _, path in valid})
        if len({(key, name if ready[key] == "ekra-dfr" else None)
                for key, name, _ in valid}) > 1:
            conflicts.append(md5)
        else:
            _, name, path = min(valid, key=lambda row: ("!/" in row[2], row[2]))
            legacy[md5] = [name, path]
    return legacy, paths, sorted(conflicts)


def _execute(profile, dest, run_id, workers, progress):
    started = time.perf_counter()
    previous = _validate_previous(dest / "journals", run_id)
    counts = Counter(files=0, groups=0, copied=0, verified=0, aliases=0, written_bytes=0,
                     excluded=0, failed=0, review=0, issues=0)
    seen, known, sources, ready = set(), set(), defaultdict(list), {}
    attempt = uuid.uuid4().hex
    summary = dict(run_id=run_id, attempt=attempt, status="running", workers=workers,
                   formats=profile["formats"], profile=PROFILE)
    scanned = 0
    active_root = None

    def notify(phase, root=None):
        if progress:
            progress(dict(phase=phase, root=root or active_root, scanned=scanned,
                          run_id=run_id, counts=dict(counts)))

    def on_file():
        nonlocal scanned
        scanned += 1
        notify("scan")

    _write(dest / "summary.json", summary)
    journal_path = dest / "journals" / (attempt + ".jsonl")
    with journal_path.open("x", encoding="utf8") as stream:
        checksums = {}

        def write(state, group, error=None):
            record = dict(run_id=run_id, state=state, data=group, error=error)
            if "components" in group:
                record["origin"] = _origin(group)
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")
            if state != "observed":
                stream.flush()

        write("started", profile)

        def unique_jobs():
            nonlocal active_root
            for tag, root in sorted(profile["roots"].items()):
                active_root = tag
                notify("start")
                work = stack.enter_context(tempfile.TemporaryDirectory(dir=dest / "staging"))
                for group, paths in _jobs(system_path(root), tag, profile, work, write, counts,
                                          on_file if progress else None):
                    key = group["component_id"]
                    seen.add(_origin(group))
                    if key in known:
                        _remember(group, profile["roots"], sources)
                        counts["aliases"] += 1
                        write("origin", group)
                        continue
                    known.add(key)
                    yield group, paths
        # Keep all extraction contexts alive until the last outstanding batch finishes.
        with ExitStack() as stack:
            for group, state in copy_verified(unique_jobs(), dest, write, workers=workers):
                counts[state] += 1
                if state == "failed":
                    counts["issues"] += 1
                    notify("copy", group["root"])
                    continue
                parts = group["components"]
                key = group["component_id"]
                paths = ["groups/" + key + "/" + PurePosixPath(p["path"]).name for p in parts]
                checksums.update((path, part["sha256"]) for path, part in zip(paths, parts))
                write("outputs", dict(component_id=key, paths=paths,
                                      sha256=[p["sha256"] for p in parts]))
                if state == "copied":
                    counts["written_bytes"] += sum(p["size"] for p in parts)
                notify("copy", group["root"])
                ready[key] = group["kind"]
                _remember(group, profile["roots"], sources)
        for missed in previous - seen:
            write("missing_previous", {"origin": missed})
            counts["issues"] += 1
        for folder in (dest / "groups").iterdir():
            if folder.name not in known:
                write("unreferenced_output", {"name": folder.name})
                counts["issues"] += 1
        if any((dest / "staging").iterdir()):
            counts["issues"] += 1
            write("uncommitted_staging", {})
        if not counts["copied"] and not counts["verified"]:
            counts["issues"] += 1
            write("no_verified_groups", {})
        legacy, paths, conflicts = _source_tables(sources, ready)
        counts["legacy_conflicts"] = len(conflicts)
        _write(dest / "_hash_table.json", legacy)
        _write(dest / "_source_paths.json", paths)
        _write(dest / "conflicts.json", conflicts)
        summary.update(status="incomplete" if counts["issues"] else "complete",
                       counts=counts, seconds=round(time.perf_counter() - started, 4))
        write("finished", summary)
        os.fsync(stream.fileno())
    notify("manifest")
    for path in [dest / "run.json", dest / "_hash_table.json", dest / "_source_paths.json", dest / "conflicts.json",
                 *(dest / "journals").glob("*.jsonl")]:
        checksums[path.relative_to(dest).as_posix()] = _digest(path)
    _write(dest / "SHA256.json", checksums)
    summary["manifest_sha256"] = _digest(dest / "SHA256.json")
    _write(dest / "summary.json", summary)
    notify("finished")
    return summary


def verify(destination, *, progress=None):
    """Check a closed run on another computer without opening any source paths."""
    dest = system_path(destination)
    _check_folder(dest)
    for name in ("summary.json", "SHA256.json"):
        if _link(dest / name):
            raise ValueError("linked metadata")
    report = json.loads((dest / "summary.json").read_text(encoding="utf8"))
    if report["status"] not in ("complete", "incomplete"):
        raise ValueError("unfinished run")
    if _digest(dest / "SHA256.json") != report["manifest_sha256"]:
        raise ValueError("manifest mismatch")
    remaining = json.loads((dest / "SHA256.json").read_text(encoding="utf8"))
    total = len(remaining)
    if progress:
        progress(dict(phase="verify", checked=0, total=total))
    for entries in directories(dest):
        for path, error in entries:
            name = path.relative_to(dest).as_posix()
            if error:
                raise ValueError("inaccessible transfer item")
            if name in {".lock", "summary.json", "SHA256.json"}:
                continue
            if remaining.pop(name, None) != _digest(path):
                raise ValueError("unexpected or changed transfer item")
            if progress:
                progress(dict(phase="verify", checked=total - len(remaining), total=total))
    if remaining:
        raise ValueError("missing transfer item")
    run = json.loads((dest / "run.json").read_text(encoding="utf8"))
    if run["run_id"] != report["run_id"]:
        raise ValueError("unexpected run id")
    if uuid.UUID(report["attempt"]).hex != report["attempt"]:
        raise ValueError("invalid attempt")
    final = None
    with (dest / "journals" / (report["attempt"] + ".jsonl")).open(encoding="utf8") as stream:
        for line in stream:
            final = json.loads(line)
    if not final or final["state"] != "finished" or final["data"] != {
        k: v for k, v in report.items() if k != "manifest_sha256"
    }:
        raise ValueError("summary does not match journal")
    if progress:
        progress(dict(phase="verified", checked=total, total=total))
    return report


def restore_sources(destination, *, progress=None):
    """Export original locations beside a verified run. Never open the original inputs."""
    report = verify(destination, progress=progress)
    dest = system_path(destination)
    roots = json.loads((dest / "run.json").read_text(encoding="utf8"))["profile"]["roots"]
    sources, ready = defaultdict(list), {}
    with (dest / "journals" / (report["attempt"] + ".jsonl")).open(encoding="utf8") as stream:
        for line in stream:
            entry = json.loads(line)
            if entry["state"] in {"copied", "verified", "origin"}:
                group = entry["data"]
                _remember(group, roots, sources)
                if entry["state"] != "origin":
                    ready[group["component_id"]] = group["kind"]
    table, paths, conflicts = _source_tables(sources, ready)
    if set(table) != set(json.loads((dest / "_hash_table.json").read_text(encoding="utf8"))):
        raise ValueError("source keys differ from original run")
    output = dest.with_name(dest.name + "-sources")
    output.mkdir(exist_ok=False)
    _write(output / "_hash_table.json", table)
    _write(output / "_source_paths.json", paths)
    _write(output / "conflicts.json", conflicts)
    return output


def collect(config, *, resume=None, workers=1, progress=None):
    """Create or resume a run. Optional progress receives snapshots on the calling thread."""
    if not 1 <= workers <= 8:
        raise ValueError("workers must be in 1..8")
    if not config.get("device") or not config.get("roots"):
        raise ValueError("device and labelled roots are required")
    roots = {}
    for tag, raw in config["roots"].items():
        if not raw or not tag:
            raise ValueError("missing source")
        root = system_path(raw)
        _check_folder(root)
        roots[tag] = str(root.resolve(strict=True))
    if not config.get("destination"):
        raise ValueError("missing destination")
    dest = system_path(config["destination"])
    if _link(dest):
        raise ValueError("linked destination")
    dest = dest.resolve()
    paths = [dest, *map(Path, roots.values())]
    for i, path in enumerate(paths):
        if any(path.is_relative_to(p) or p.is_relative_to(path) for p in paths[:i]):
            raise ValueError("roots and destination must be disjoint")
    formats = sorted(set(config.get("formats", FORMATS)))
    if not formats or not set(formats).issubset(FORMATS):
        raise ValueError("empty or unsupported format selection")
    code = {name: _digest(Path(__file__).with_name(name)) for name in
            ("collection.py", "inventory.py", "archive_reader.py", "format_detection.py")}
    limits = {"max_depth": 2, "max_members": 5000, "max_member_bytes": 128 * 1024**2,
              "max_total_bytes": 512 * 1024**2}
    if set(config.get("limits", {})) - limits.keys():
        raise ValueError("unsupported archive limits")
    limits.update(config.get("limits", {}))
    if not all(type(v) is int and v > 0 for v in limits.values()) or limits["max_depth"] > 5:
        raise ValueError("invalid archive limits")
    profile = dict(profile=PROFILE, rules=RULES, code=code, device=config["device"],
                   roots=roots, destination=str(dest), formats=formats, limits=limits)
    if resume is None:
        dest.mkdir(parents=True, exist_ok=False)
    _check_folder(dest)
    if resume is not None:
        if _link(dest / "run.json"):
            raise ValueError("linked run metadata")
        saved = json.loads((dest / "run.json").read_text(encoding="utf8"))
        if saved != dict(run_id=resume, profile=profile):
            raise ValueError("run id, code or profile mismatch")
    with _lock(dest / ".lock"):
        if resume is None:
            run_id = uuid.uuid4().hex
            for name in ("groups", "journals", "staging"):
                (dest / name).mkdir()
            _write(dest / "run.json", dict(run_id=run_id, profile=profile))
        else:
            run_id = resume
            for name in ("groups", "journals", "staging"):
                _check_folder(dest / name)
        return _execute(profile, dest, run_id, workers, progress)


def main():
    import argparse
    import sys
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("config", type=Path)
    parser.add_argument("--verify", action="store_true", help="Verify the specified run directory")
    parser.add_argument("--resume", metavar="RUN_ID")
    parser.add_argument("--workers", type=int, default=1)
    args = parser.parse_args()
    try:
        if args.verify:
            report = verify(args.config)
        else:
            config = json.loads(args.config.read_text(encoding="utf-8-sig"))
            report = collect(config, resume=args.resume, workers=args.workers)
    except (ValueError, TypeError, KeyError, OSError) as exc:
        print(f"Collection stopped: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(report, sort_keys=True))
    return 0 if report["status"] == "complete" else 2


if __name__ == "__main__":
    raise SystemExit(main())
