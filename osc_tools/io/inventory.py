"""Read-only discovery. Logical paths never contain the Windows I/O prefix."""
from collections import defaultdict
from contextlib import nullcontext
import hashlib
import json
import os
from pathlib import Path, PurePosixPath
import re
import subprocess
import tempfile
import zipfile

from .archive_reader import ARCHIVE_SUFFIXES, ArchiveReader, safe_archive_member
from .format_detection import detect_format, UnsupportedFormatError


def system_path(value):
    """Use extended paths for local and UNC files on Windows."""
    path = os.path.abspath(value)
    if os.name == "nt" and not path.startswith("\\\\?\\"):
        path = "\\\\?\\" + ("UNC\\" + path[2:] if path.startswith("\\\\") else path)
    return Path(path)


def _stamp(info):
    return info.st_dev, info.st_ino, info.st_size, info.st_mtime_ns


def inspect_file(path, *, hashes=False, header_bytes=0):
    """Read an optional prefix and both digests in one pass. Reject unstable input."""
    if not 0 <= header_bytes <= 65536:
        raise ValueError("invalid prefix length")
    result = {"opened": False}
    try:
        before = path.stat()
        result["size"] = before.st_size
        result["mtime_ns"] = before.st_mtime_ns
        if not hashes and not header_bytes:
            return result
        with path.open("rb") as stream:
            result["opened"] = True
            prefix = stream.read(header_bytes)
            if hashes:
                md5 = hashlib.md5(prefix)
                sha = hashlib.sha256(prefix)
                size = len(prefix)
                while chunk := stream.read(1024 * 1024):
                    size += len(chunk)
                    md5.update(chunk)
                    sha.update(chunk)
                if size != before.st_size:
                    return dict(result, error="size_changed")
            if _stamp(os.fstat(stream.fileno())) != _stamp(before):
                return dict(result, error="changed")
        if _stamp(path.stat()) != _stamp(before):
            return dict(result, error="replaced")
        if hashes:
            result.update(md5=md5.hexdigest(), sha256=sha.hexdigest())
        if header_bytes:
            result["header_hex"] = prefix.hex()
    except OSError as exc:
        result["error"] = type(exc).__name__
    return result


def directories(root):
    """One sorted scan per folder. Report links and inaccessible entries explicitly."""
    root = system_path(root)
    if root.is_symlink() or getattr(root, "is_junction", lambda: False)():
        yield [(root, "link")]
        return
    pending = [root]
    while pending:
        folder = pending.pop()
        children, entries = [], []
        try:
            with os.scandir(folder) as stream:
                for item in stream:
                    path = Path(item.path)
                    try:
                        if item.is_symlink() or getattr(item, "is_junction", lambda: False)():
                            entries.append((path, "link"))
                        elif item.is_dir():
                            children.append(path)
                        elif item.is_file():
                            entries.append((path, None))
                        else:
                            entries.append((path, "special"))
                    except OSError as exc:
                        entries.append((path, type(exc).__name__))
        except OSError as exc:
            entries.append((folder, type(exc).__name__))
        yield sorted(entries, key=lambda item: item[0].name)
        pending.extend(sorted(children, reverse=True))


def _slot(name):
    path = PurePosixPath(name.casefold())
    stem, ext = path.stem, path.suffix
    if ext in {".cfg", ".dat", ".hdr", ".inf", ".xml"}:
        return "pair", stem, ext
    if ext == ".do" or re.fullmatch(r"\.d0\d+", ext):
        return "parma", stem, ext
    if ext == ".to" or re.fullmatch(r"\.t0[a-z0-9]*", ext):
        return "trend", stem, ext
    ndr = re.fullmatch(r"(dr\d+)(f[0-3])(\.\d+)", path.name)
    if ndr:
        return "ndr", ndr[1] + ndr[3], ndr[2]
    if re.fullmatch(r"wconfig\.\d+", path.name):
        return "config", ext, "wconfig"
    if ext in ARCHIVE_SUFFIXES:
        kind = "archive"
    elif re.search(r"\.(?:zip|rar|7z)\.\d+$|\.[rz]\d+$", path.name):
        kind = "volume"
    elif ext in {".in", ".dex", ".osc", ".cff"}:
        kind = ext[1:]
    else:
        try:
            kind = detect_format(path.name)
        except UnsupportedFormatError:
            kind = "other"
    return kind, path.name, ext


def _groups(entries):
    by_name = defaultdict(list)
    slots = defaultdict(list)
    for item in entries:
        name = PurePosixPath(item["path"]).name
        kind, key, role = _slot(name)
        item.update(kind=kind, role=role)
        by_name[name.casefold()].append(item)
        slots[kind, key].append(item)
    for matches in by_name.values():
        if len(matches) > 1:
            for item in matches:
                item["ambiguous"] = True
    yield from entries
    used = set()
    for (kind, key), parts in slots.items():
        if kind == "config":
            continue
        if kind == "ndr":
            ext = PurePosixPath(key).suffix
            parts = parts + slots.get(("config", ext), [])
            used.add(ext)
        yield _group(kind, parts)
    for (kind, key), parts in slots.items():
        if kind == "config" and key not in used:
            yield _group(kind, parts)


def _group(kind, parts):
    roles = {f["role"] for f in parts}
    status = "complete"
    if any(f.get("ambiguous") for f in parts):
        status = "ambiguous"
    elif any("error" in f for f in parts):
        status = "unreadable"
    elif kind == "pair":
        if not roles.intersection({".cfg", ".dat"}):
            status = "orphan_sidecar"
        elif ".cfg" not in roles:
            status = "missing_cfg"
        elif ".dat" not in roles:
            status = "missing_dat"
    elif kind == "ndr":
        if "wconfig" not in roles:
            status = "missing_config"
        elif "f0" not in roles or "f1" not in roles:
            status = "check_parts"
    elif kind == "config":
        status = "orphan_config"
    elif kind == "parma" and ".do" not in roles:
        status = "standalone_d01" if roles == {".d01"} else "missing_do"
    elif kind == "ekra-dfr":
        status = "needs_header_grouping"
    elif kind in {"archive", "trend", "other", "in", "volume"}:
        status = "outside_profile"
    if status in {"complete", "needs_header_grouping"} and any(not f.get("size") for f in parts):
        status = "empty"
    decoder = "none"
    if kind in {"pair", "cff"}:
        decoder = "comtrade"
    elif kind in {"bresler", "ndr", "ekra-dfr", "parma", "neva", "blackbox", "res3"}:
        decoder = "native_adapter_required"
    group = dict(event="group", kind=kind, status=status, components=parts,
                 decoder=decoder, complete=status == "complete", decoded=False, copied=False)
    if kind == "ekra-dfr":
        group["neighborhood"] = (parts[0]["chain"], str(PurePosixPath(parts[0]["path"]).parent))
    if all("sha256" in f for f in parts):
        slots = sorted((f["role"], f["size"], f["sha256"]) for f in parts)
        group["component_id"] = hashlib.sha256(json.dumps([kind, slots]).encode()).hexdigest()
        primary = {"pair": ".dat", "parma": ".do", "ndr": "f0"}.get(kind, parts[0]["role"])
        keys = [f["md5"] for f in parts if f["role"] == primary]
        if len(keys) == 1:
            group["candidate_md5"] = keys[0]
    return group


def inventory(root, policy=None, *, extraction_root=None, extracted=None,
              hash_kinds=None, on_file=None):
    """Yield file, group and error events. Limit content I/O for selective collection.

    With hash_kinds omitted, preserve full inventory hashing. on_file is called
    before buffering a folder's entries, including for large flat folders.
    """
    if (extraction_root is None) != (extracted is None):
        raise ValueError("provide both extraction directory and lookup")
    options = dict(policy or {})
    mode = options.pop("archives", "skip")
    depth = options.pop("max_depth", 2)
    hashes = options.pop("hashes", False)
    prefix = options.pop("header_bytes", 0)
    if mode not in {"skip", "list", "nested"} or not 0 <= depth <= 5 or not 0 <= prefix <= 65536:
        raise ValueError("invalid inventory policy")
    if mode == "list" and (hashes or prefix):
        raise ValueError("list mode never extracts members, use nested for content")
    base = system_path(root)
    reader = ArchiveReader(**options) if mode != "skip" else None
    remaining = reader.max_members if reader else 0
    errors = (OSError, ValueError, RuntimeError, zipfile.BadZipFile, subprocess.SubprocessError, EOFError)

    def selected(kind):
        return hash_kinds is None or kind in hash_kinds or (kind == "config" and "ndr" in hash_kinds)

    def members(path, chain):
        nonlocal remaining
        if len(chain) > depth:
            yield dict(event="error", chain=chain, error="depth_limit")
            return
        try:
            items = reader.list(path)
        except errors as exc:
            reason = ("missing_7zip" if path.suffix.lower() in {".7z", ".rar"} and
                      (not reader.seven_zip or isinstance(exc, FileNotFoundError)) else type(exc).__name__)
            yield dict(event="error", chain=chain, error=reason)
            return
        if len(items) > remaining:
            remaining = 0
            yield dict(event="error", chain=chain, error="member_budget")
            return
        remaining -= len(items)
        folders = defaultdict(list)
        counts = defaultdict(int)
        for item in items:
            counts[item["name"].replace("\\", "/").casefold()] += 1
        for item in items:
            name = item["name"].replace("\\", "/")
            if on_file and not item["directory"]:
                on_file()
            record = dict(event="file", path=name, chain=chain, size=item["size"],
                          opened=False, extracted=False)
            if not safe_archive_member(name) or item["link"] or item["encrypted"]:
                yield dict(record, error="unsafe_or_encrypted")
                continue
            if item["directory"]:
                continue
            folders[PurePosixPath(name).parent].append(record)
            kind = _slot(name)[0]
            if counts[name.casefold()] != 1:
                record["error"] = "ambiguous_member"
            elif kind == "volume":
                record["error"] = "volume_not_supported"
            elif kind == "archive" and (mode == "list" or len(chain) >= depth):
                record["error"] = "nested_not_scanned"
            elif kind == "archive" or (mode == "nested" and (hashes or prefix)
                                       and kind != "other" and selected(kind)):
                try:
                    temp = Path(extraction_root or tempfile.gettempdir()).resolve()
                    if system_path(temp).is_relative_to(base.resolve()):
                        raise ValueError("temporary directory inside source")
                    # A collector owns its temporary tree through verification.
                    workdir = (tempfile.TemporaryDirectory(dir=system_path(temp)) if extracted is None
                               else nullcontext(tempfile.mkdtemp(dir=system_path(temp))))
                    with workdir as work:
                        target = reader.extract(path, item, work)
                        if extracted is not None:
                            extracted[tuple(chain), name] = target
                        record["extracted"] = True
                        record.update(inspect_file(target, hashes=hashes, header_bytes=prefix))
                        if kind == "archive":
                            yield from members(target, chain + [name])
                except errors as exc:
                    record["error"] = type(exc).__name__
        for entries in folders.values():
            yield from _groups(entries)

    for paths in directories(base):
        entries = []
        for path, error in paths:
            relative = path.relative_to(base).as_posix()
            if error:
                yield dict(event="error", path=relative, chain=[], error=error)
                continue
            kind = _slot(path.name)[0]
            if on_file:
                on_file()
            item = dict(event="file", path=relative, chain=[],
                        **inspect_file(path, hashes=hashes and selected(kind), header_bytes=prefix))
            entries.append(item)
            if kind == "volume":
                item["error"] = "volume_not_supported"
            elif kind == "archive":
                if reader:
                    yield from members(path, [relative])
                else:
                    item["error"] = "archive_not_scanned"
        yield from _groups(entries)


def plan_import(groups, old_index, rules=None):
    """Preserve each occurrence. A legacy key alone cannot establish identity."""
    rules = rules or {}
    allowed = rules.get("kinds")
    known = set(rules.get("component_ids", ()))
    seen = set()
    for group in groups:
        if group["event"] != "group":
            yield group
            continue
        identity = group.get("component_id")
        key = group.get("candidate_md5")
        decision = "review"
        reason = group["status"]
        if reason == "outside_profile" or (allowed is not None and group["kind"] not in allowed):
            decision, reason = "exclude", "outside_profile"
        elif group["complete"]:
            if not identity:
                decision, reason = "inspect", "hashes_required"
            elif identity in known:
                decision, reason = "retain_origin", "known_components"
            elif identity in seen:
                decision, reason = "retain_origin", "same_components"
            elif key in old_index:
                decision, reason = "review", "legacy_key_only"
            else:
                decision, reason = "candidate", "unseen_components"
            if identity:
                seen.add(identity)
        yield dict(group, decision=decision, reason=reason,
                   new_to_release=(identity not in known if identity and "component_ids" in rules
                                   and group["complete"] else None))
