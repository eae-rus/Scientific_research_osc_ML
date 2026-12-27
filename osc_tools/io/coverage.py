"""October reconciliation. All filenames and hashes in its output are private."""
from collections import Counter, defaultdict
import csv
import json
import ntpath
from concurrent.futures import ThreadPoolExecutor
from itertools import islice, zip_longest
from pathlib import PurePosixPath

from .inventory import directories, inspect_file, system_path


def _sources(config):
    """Stream actual files, never use paths supplied by historical index values."""
    for number, root in enumerate([config["roots"]["october"], *config["waves"]]):
        base = system_path(root)
        for entries in directories(base):
            for path, error in entries:
                record = dict(wave=number, path=path.relative_to(base).as_posix())
                if error:
                    yield path, dict(record, error=error)
                    continue
                role = path.suffix.lower()
                if number and role not in {".cfg", ".dat", ".brs", ".in", ".hdr", ".inf", ".xml"}:
                    continue
                yield path, record


def wave_files(config, *, hashes=True, prior=(), workers=1):
    """Emit an ordered snapshot. A prior local prefix never supplies a path to open."""
    if not 1 <= workers <= 8:
        raise ValueError("workers must be in 1..8")
    previous = iter(prior)

    def read(job):
        path, item, line = job
        if "error" in item:
            return item
        if line:
            saved = json.loads(line)
            try:
                info = path.stat()
            except OSError as exc:
                return dict(item, error=type(exc).__name__)
            if (saved["wave"] == item["wave"] and saved["path"] == item["path"]
                    and saved.get("size") == info.st_size and saved.get("mtime_ns") == info.st_mtime_ns
                    and "error" not in saved and len(saved["md5"]) == 32 and len(saved["sha256"]) == 64):
                return saved
        return dict(item, **inspect_file(path, hashes=hashes))

    jobs = ((path, item, next(previous, None)) for path, item in _sources(config))
    if workers == 1:
        yield from map(read, jobs)
    else:
        with ThreadPoolExecutor(max_workers=workers) as pool:
            while batch := list(islice(jobs, 256)):
                yield from pool.map(read, batch)


def checked_records(config, stream):
    """Reuse a trusted local snapshot only if enumerated paths, sizes and mtimes agree."""
    for live, line in zip_longest(wave_files(config, hashes=False), stream):
        if not live or not line:
            raise ValueError("file count changed")
        saved = json.loads(line)
        if any(saved.get(k) != live.get(k) for k in ("wave", "path", "size", "mtime_ns")):
            raise ValueError("snapshot no longer matches inputs")
        if "error" in live and live["error"] != saved.get("error"):
            raise ValueError("input no longer accessible")
        if "error" not in saved and not (len(saved["md5"]) == 32 and len(saved["sha256"]) == 64):
            raise ValueError("invalid digests")
        yield saved


def coverage(records, a, b, d, output):
    """Reconcile D and any missing B-A keys. Keep candidates separate from approvals."""
    files = defaultdict(list)
    hits = defaultdict(list)
    name_counts = Counter()
    unknown_reads = False
    failed = set()
    totals = Counter()
    for item in records:
        wave = item["wave"]
        path = PurePosixPath(item["path"])
        suffix = path.suffix.lower()
        files[wave, item["path"].casefold()].append(item)
        if not wave and suffix == ".cfg":
            name_counts[path.name.casefold()] += 1
        totals["files"] += 1
        if "error" in item:
            totals["read_errors"] += 1
            failed.add(path.name.casefold())
            if "opened" not in item:
                unknown_reads = True
        elif suffix in {".dat", ".brs", ".in"}:
            hits[suffix, item["md5"]].append(item)

    delta = b.keys() - a.keys()
    expected = Counter(ntpath.basename(b[k][0]).casefold() for k in delta
                       if b[k][0].lower().endswith(".cfg"))
    totals["missing_cfg_names"] = (expected - name_counts).total()
    totals["extra_cfg_names"] = (name_counts - expected).total()
    writer = csv.writer(output, lineterminator="\n")
    writer.writerow(["key", "in_delta", "in_D", "extension", "status", "name_hits",
                     "name_match", "candidates_json"])
    for key in sorted(d.keys() | delta):
        filename = ntpath.basename((b if key in delta else d)[key][0]).casefold()
        stem, ext = ntpath.splitext(filename)
        basis = ".dat" if ext == ".cfg" else ext
        candidates = []
        matching_name = False
        unreadable = False
        if ext in {".cfg", ".dat", ".brs", ".in"}:
            for match in hits[basis, key]:
                path = PurePosixPath(match["path"])
                related = [match]
                if basis == ".dat":
                    for role in (".cfg", ".hdr", ".inf", ".xml"):
                        related.extend(files.get((match["wave"], path.with_suffix(role).as_posix().casefold()), ()))
                usable = not any("error" in f for f in related)
                if ext == ".cfg":
                    usable &= sum(f["path"].lower().endswith(".cfg") for f in related) == 1
                unreadable |= not usable
                matching_name |= path.stem.casefold() == stem
                candidates.append(dict(wave=match["wave"], usable=usable,
                    components=[(f["path"], f.get("sha256")) for f in related]))
            if unreadable or (not candidates and (unknown_reads or filename in failed or stem + basis in failed)):
                status = "не удалось прочитать"
            elif len(candidates) > 1:
                status = "несколько кандидатов"
            elif candidates:
                status = "найдено в другом месте" if candidates[0]["wave"] else "подтверждено здесь"
            else:
                status = "нет локально"
        else:
            status = "вне профиля"
        totals[ext if ext in {".cfg", ".dat", ".brs", ".in"} else "other", status] += 1
        if ext == ".dat" and key not in b:
            totals["D-B_DAT"] += 1
        if ext == ".cfg" and key in delta and not matching_name:
            totals["unmatched_cfg_by_hash_and_name"] += 1
        writer.writerow([key, int(key in delta), int(key in d), ext, status,
                         name_counts[filename] if ext == ".cfg" else "", int(matching_name),
                         json.dumps(candidates, ensure_ascii=False)])
    return {"/".join(k) if isinstance(k, tuple) else k: v for k, v in totals.items()}
