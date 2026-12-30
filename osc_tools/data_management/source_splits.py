"""Stage 10 split plans on complete historical names. No dataset writes."""

import re
from collections import defaultdict
from collections.abc import Iterable, Mapping
from random import Random

from osc_tools.core.group_split import assign_keys
from osc_tools.features.position_norm import PARTITIONS, audit_splits

_NAME = re.compile(r"([^_\s]+)_(?:Bus (\d+)|Diff current)(?: *_event N\d+)?")


def identity(name: str) -> tuple[str, int | None]:
    """A canonical H and optional bus. Diff current is not bus zero."""
    match = _NAME.fullmatch(name)
    if not match:
        raise ValueError(f"unknown historical file_name: {name!r}")
    return match[1].casefold(), int(match[2]) if match[2] is not None else None


def source_overlaps(parts: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    """Audit an existing split without rewriting or deduplicating its rows."""
    return _overlaps(
        {part: {identity(name)[0] for name in names} for part, names in parts.items()}
    )


def _overlaps(parts: Mapping[str, Iterable[str]]) -> dict[str, list[str]]:
    seen = defaultdict(set)
    for part, sources in parts.items():
        for source in sources:
            seen[source].add(part)
    return {h: sorted(seen[h]) for h in sorted(seen) if len(seen[h]) > 1}


class SplitLinks:
    """Explicit H → version → confirmed event. No inference from names or hashes."""

    def __init__(self, versions: Mapping[str, str], events: Mapping[str, str]) -> None:
        self._versions: dict[str, str] = {}
        self._events = dict(events)
        for h, version in versions.items():
            if not h.strip() or not version.strip():
                raise ValueError("empty source or version")
            if self._versions.setdefault(h.casefold(), version) != version:
                raise ValueError("ambiguous source version")
        if any(
            not version.strip() or not event.strip()
            for version, event in events.items()
        ):
            raise ValueError("empty version or event, omit unconfirmed links")

    def group_key(self, h: str) -> str:
        """Keep unknown H distinct. An event label cannot collide with a version or H."""
        version = self._versions.get(h.casefold())
        if version is None:
            return "h:" + h.casefold()
        event = self._events.get(version)
        return "event:" + event if event is not None else "version:" + version

    def audit(self, parts: Mapping[str, Iterable[str]]) -> dict:
        """Report crossings at each level independently for one split."""
        sources = {}
        versions = {}
        missing = set()
        for part, members in parts.items():
            if part == "deferred":
                continue
            if part not in PARTITIONS:
                raise ValueError("unknown partition")
            sources[part] = {identity(name)[0] for name in members}
            versions[part] = set()
            for h in sources[part]:
                version = self._versions.get(h)
                if version is None:
                    missing.add(h)
                else:
                    versions[part].add(version)
        result = audit_splits(versions, self._events)
        return {
            "sources": _overlaps(sources),
            "versions": result["versions"],
            "events": result["events"],
            "unknown_sources": sorted(missing),
            "unknown_events": result["unknown"],
        }


def _ranking_keys(names: list[str], links: SplitLinks | None) -> dict[str, str]:
    """Rank by the first canonical H within each group, never by external labels."""
    sources = {name: identity(name)[0] for name in set(names)}
    if links is None:
        return sources
    representative = {}
    for h in sorted(set(sources.values())):
        representative.setdefault(links.group_key(h), h)
    return {name: representative[links.group_key(h)] for name, h in sources.items()}


def plan_splits(
    names: Iterable[str],
    *,
    seed: int = 42,
    validation: float = 0.1,
    test: float = 0.2,
    links: SplitLinks | None = None,
) -> dict[str, list[str]]:
    """Return an independent proposal. Original rows, including repeats, stay together."""
    ordered = sorted(names)
    if not ordered:
        raise ValueError("empty input")
    by_name = _ranking_keys(ordered, links)
    keys = [by_name[name] for name in ordered]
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
    names: Iterable[str], *, folds: int, seed: int = 42, links: SplitLinks | None = None
) -> list[dict[str, list[str]]]:
    """Round-robin by explicit group keys, without label stratification."""
    ordered = sorted(names)
    by_name = _ranking_keys(ordered, links)
    keys = sorted(set(by_name.values()))
    if not 2 <= folds <= len(keys):
        raise ValueError("invalid fold count")
    Random(seed).shuffle(keys)
    assignment = {h: i % folds for i, h in enumerate(keys)}
    result = [{"train": [], "test": []} for _ in range(folds)]
    for name in ordered:
        test = assignment[by_name[name]]
        for i, part in enumerate(result):
            part["test" if i == test else "train"].append(name)
    return result
