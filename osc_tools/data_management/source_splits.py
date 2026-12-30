"""Stage 10 split plans on complete historical names. No dataset writes."""

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from random import Random

from osc_tools.core.group_split import assign_keys

_NAME = re.compile(r"([^_\s]+)_(?:Bus (\d+)|Diff current)(?: *_event N\d+)?")


def identity(name: str) -> tuple[str, int | None]:
    """A canonical H and optional bus. Diff current is not bus zero."""
    match = _NAME.fullmatch(name)
    if not match:
        raise ValueError(f"unknown historical file_name: {name!r}")
    return match[1].casefold(), int(match[2]) if match[2] is not None else None


def source_overlaps(parts: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Audit an existing split without rewriting or deduplicating its rows."""
    seen = defaultdict(set)
    for part, names in parts.items():
        for name in names:
            seen[identity(name)[0]].add(part)
    return {h: sorted(seen[h]) for h in sorted(seen) if len(seen[h]) > 1}


def plan_splits(
    names: Iterable[str], *, seed: int = 42, validation: float = 0.1, test: float = 0.2
) -> dict[str, list[str]]:
    """Return an independent proposal. Original rows, including repeats, stay together."""
    ordered = sorted(names)
    if not ordered:
        raise ValueError("empty input")
    keys = [identity(name)[0] for name in ordered]
    indices = assign_keys(keys, "historical-H", validation, test, seed)
    result = {
        ("test" if part == "holdout" else part): [ordered[i] for i in positions]
        for part, positions in indices.items()
    }
    for part, required in (
        ("train", True),
        ("validation", validation > 0),
        ("test", test > 0),
    ):
        if required and not result[part]:
            raise ValueError(f"empty {part} partition, check H counts and fractions")
    return result


def plan_folds(
    names: Iterable[str], *, folds: int, seed: int = 42
) -> list[dict[str, list[str]]]:
    """Round-robin by distinct H. No stratification or event identity is inferred."""
    ordered = sorted(names)
    keys = sorted({identity(name)[0] for name in ordered})
    if not 2 <= folds <= len(keys):
        raise ValueError("invalid fold count")
    Random(seed).shuffle(keys)
    assignment = {h: i % folds for i, h in enumerate(keys)}
    result = [{"train": [], "test": []} for _ in range(folds)]
    for name in ordered:
        test = assignment[identity(name)[0]]
        for i, part in enumerate(result):
            part["test" if i == test else "train"].append(name)
    return result
