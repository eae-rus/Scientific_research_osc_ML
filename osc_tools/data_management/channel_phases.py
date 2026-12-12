"""Synchronize COMTRADE phase fields with explicit standardized channel names."""

import argparse
import os
import random
import re
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from tempfile import NamedTemporaryFile
from time import sleep


_PHASE_SUFFIX = re.compile(r"\|\s*phase\s*:\s*([^\s|]+)\s*$", re.IGNORECASE)
_PHASES = {"A", "B", "C", "N", "AB", "BC", "CA", "BA", "CB", "AC", "PS"}
_PHASE_LETTERS = str.maketrans("АВС", "ABC")
_CHANNEL_COUNTS = re.compile(r"\s*(\d+)\s*,\s*(\d+)\s*A\s*,\s*(\d+)\s*D\s*", re.I)


def _canonical_phase(phase: str) -> str:
    return phase.strip().upper().translate(_PHASE_LETTERS)


def phase_from_name(name: str) -> str | None:
    """Read a recognized final phase annotation, including the order of two phases."""
    match = _PHASE_SUFFIX.search(name)
    if match:
        phase = _canonical_phase(match[1])
        if phase in _PHASES:
            return phase
    return None


def has_phase_conflict(name: str, phase: str) -> bool:
    """Detect conflicting populated metadata. An empty field has no stated phase."""
    expected = phase_from_name(name)
    return expected is not None and bool(phase.strip()) and expected != _canonical_phase(phase)


def phase_field_from_name(name: str, field: str) -> str:
    """Replace only the phase value, preserving CFG field spacing."""
    expected = phase_from_name(name)
    if expected is None:
        return field
    leading = field[:len(field) - len(field.lstrip())]
    trailing = field[len(field.rstrip()):] if field.strip() else ""
    return leading + expected + trailing


def synchronize_cfg(data: bytes) -> tuple[bytes, int, int]:
    """Return updated CFG bytes and counts of analog and status changes."""
    if data.startswith(b"\xff\xfe"):
        encoding = "utf-16-le"
    elif data.startswith(b"\xfe\xff"):
        encoding = "utf-16-be"
    else:
        try:
            data.decode("utf-8")
        except UnicodeDecodeError:
            encoding = "cp1251"
        else:
            encoding = "utf-8"

    lines = data.decode(encoding, errors="surrogateescape").splitlines(keepends=True)
    match = _CHANNEL_COUNTS.fullmatch(lines[1]) if len(lines) >= 2 else None
    if match is None:
        raise ValueError("invalid COMTRADE channel counts")
    total, analog, status = map(int, match.groups())
    if total != analog + status or len(lines) <= 2 + total:
        raise ValueError("inconsistent COMTRADE channel counts")

    changes = [0, 0]
    for i in range(2, 2 + total):
        fields = lines[i].split(",")
        section = int(i >= 2 + analog)
        if not fields[0].strip().isdigit() or len(fields) < (3 if section else 10):
            raise ValueError(f"invalid channel row {i + 1}")
        if section and len(fields) == 3:  # COMTRADE 1991 status row without ph
            continue
        if section and len(fields) < 5:
            raise ValueError(f"incomplete status channel row {i + 1}")
        phase = phase_field_from_name(fields[1], fields[2])
        if phase != fields[2]:
            fields[2] = phase
            lines[i] = ",".join(fields)
            changes[section] += 1

    if not any(changes):
        return data, 0, 0
    return "".join(lines).encode(encoding, errors="surrogateescape"), *changes


def _replace_cfg(temporary: Path, path: Path, original: bytes) -> None:
    # Windows readers or antivirus scanners can briefly block atomic replacement.
    delays = (0.02, 0.05, 0.15, 0.35)
    for attempt in range(len(delays) + 1):
        if path.read_bytes() != original:
            raise OSError("CFG changed during processing")
        try:
            os.replace(temporary, path)
            return
        except PermissionError as error:
            if getattr(error, "winerror", None) not in (5, 32, 33) or attempt == len(delays):
                raise
            sleep(delays[attempt])


def _process_cfg(path: Path, apply: bool) -> tuple[Path, int, int, str | None]:
    try:
        original = path.read_bytes()
        updated, analog, status = synchronize_cfg(original)
        if apply and (analog or status):
            # The temporary file lives alongside the CFG so replacement is atomic.
            temporary = None
            try:
                with NamedTemporaryFile(dir=path.parent, suffix=".tmp", delete=False) as file:
                    temporary = Path(file.name)
                    file.write(updated)
                _replace_cfg(temporary, path, original)
            finally:
                if temporary is not None:
                    temporary.unlink(missing_ok=True)
        return path, analog, status, None
    except (OSError, ValueError) as error:
        return path, 0, 0, str(error)


def _cfg_files(root: Path):
    for directory, subdirectories, names in os.walk(root, followlinks=False):
        parent = Path(directory)
        is_junction = getattr(os.path, "isjunction", lambda _: False)
        subdirectories[:] = sorted(name for name in subdirectories if not is_junction(parent / name))
        for name in sorted(names):
            if name.lower().endswith(".cfg"):
                path = parent / name
                if not path.is_symlink():
                    yield path


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Check or synchronize ph with explicit COMTRADE channel names."
    )
    parser.add_argument("directories", type=Path, nargs="+")
    parser.add_argument("--apply", action="store_true", help="Write changes to CFG files.")
    args = parser.parse_args()
    roots = [directory.resolve() for directory in args.directories]
    for i, root in enumerate(roots):
        if not root.is_dir():
            parser.error(f"directory not found: {root}")
        if any(root == other or root in other.parents or other in root.parents for other in roots[:i]):
            parser.error(f"overlapping directory: {root}")

    failed = False
    with ThreadPoolExecutor(max_workers=8) as pool:
        for root in roots:
            print(f"Scanning {root}", flush=True)
            changed = []
            checked = analog = status = errors = 0
            for path, analog_count, status_count, error in pool.map(
                lambda path: _process_cfg(path, args.apply), _cfg_files(root)
            ):
                checked += 1
                if error:
                    errors += 1
                    if errors <= 10:
                        print(f"{path}: {error}", file=sys.stderr, flush=True)
                elif analog_count or status_count:
                    changed.append(path)
                    analog += analog_count
                    status += status_count
            action = "updated" if args.apply else "would update"
            print(
                f"Checked {checked} CFG, {action} {len(changed)} "
                f"({analog} analog, {status} status phases), errors: {errors}",
                flush=True,
            )
            for path in random.sample(changed, min(5, len(changed))):
                print(f"  {path.relative_to(root)}", flush=True)
            failed |= errors > 0
    return int(failed)


if __name__ == "__main__":
    sys.exit(main())
