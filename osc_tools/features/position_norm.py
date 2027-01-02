"""Opt-in P8 checks. No inferred bus, P/S conversion or event linkage."""

from collections import defaultdict
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from math import isfinite

FACTORS = {"Ip": 20, "Iz": 5, "Ub": 3, "Uc": 3}


@dataclass(frozen=True)
class Nominal:
    version: str
    position: int
    bus: int
    quantity: str
    ps: str
    base: float | str
    status: str
    origin: str


def _ps(value):
    return value.upper() if value in ("p", "s", "P", "S") else None


def _divisor(quantity: str, base: float | str) -> float | None:
    if isinstance(base, bool) or quantity not in FACTORS:
        return None
    try:
        value = FACTORS[quantity] * float(base)
    except (ValueError, TypeError, OverflowError):
        return None
    return value if value > 0 and isfinite(value) else None


def checked_scale(
    status: str, allowed: Iterable[str], quantity: str, base: float | str
) -> tuple[str, float | None]:
    """Проверить разрешение и делитель без предположений о позиции и стороне ТТ/ТН."""
    if status not in ((allowed,) if isinstance(allowed, str) else allowed):
        return "denied", None
    divisor = _divisor(quantity, base)
    return ("base", None) if divisor is None else ("ok", divisor)


def scale_issues(row, cfg_ps):
    """Report simultaneous causes even when the status already denies use."""
    if _ps(row.ps) is None:
        yield "missing_ps" if not row.ps else "unknown_ps"
    if _ps(cfg_ps) is None:
        yield "unknown_cfg_ps"
    elif _ps(row.ps) is not None and _ps(row.ps) != _ps(cfg_ps):
        yield "ps_mismatch"
    if type(row.bus) is not int or row.bus < 0 or row.quantity not in FACTORS:
        yield "unknown_assignment"
    elif _divisor(row.quantity, row.base) is None:
        yield "missing_base" if row.base in (None, "") else "invalid_base"


@dataclass(frozen=True)
class ChannelResult:
    channel: dict
    status: str
    values: list[float] | None
    candidates: tuple[Nominal, ...]


class NominalIndex:
    """Index complete evidence rows. Never merge fields across sources."""

    def __init__(self, rows, *, allowed):
        self.allowed = frozenset([allowed] if isinstance(allowed, str) else allowed)
        if any(
            not isinstance(status, str) or not status.strip() for status in self.allowed
        ):
            raise ValueError("expected explicit nominal statuses")
        self.rows = {}
        self._conflicts = {}
        for row in rows:
            key = row.version, row.position
            if (
                not isinstance(row.version, str)
                or not row.version.strip()
                or type(row.position) is not int
                or row.position < 1
                or not isinstance(row.origin, str)
                or not row.origin.strip()
            ):
                raise ValueError("incomplete nominal identity")
            if key in self.rows and self.rows[key] != row:
                if key not in self._conflicts:
                    self._conflicts[key] = [self.rows[key]]
                self._conflicts[key].append(row)
                self.rows[key] = None
            else:
                self.rows[key] = row

    def checked_divisor(
        self, channel: Mapping, *, bus: int, quantity: str
    ) -> tuple[str, float | None]:
        """Resolve an analog ledger entry before shortening names. No P/S conversion."""
        if not channel.get("included", True):
            return "excluded", None
        if (
            channel["kind"] != "A"
            or channel.get("issues")
            or channel.get("action") == "defer"
        ):
            return "unresolved", None
        position = channel["source_position"]
        if type(position) is not int or position < 1:
            raise ValueError("invalid source position")
        key = channel["version"], position
        if key not in self.rows:
            return "missing", None
        row = self.rows[key]
        if row is None:
            return "conflict", None
        result = checked_scale(row.status, self.allowed, row.quantity, row.base)
        if result[0] == "denied":
            return result
        if (
            type(bus) is not int
            or bus < 0
            or type(row.bus) is not int
            or row.bus != bus
            or row.quantity != quantity
            or quantity not in FACTORS
            or _ps(row.ps) is None
            or _ps(row.ps) != _ps(channel["ps"])
        ):
            return "scale", None
        return result

    def normalize(
        self, channel: Mapping, values: Iterable, *, bus: int, quantity: str
    ) -> tuple[str, list[float] | None]:
        """Return normalized scalar samples or the reason for rejecting the channel."""
        status, divisor = self.checked_divisor(channel, bus=bus, quantity=quantity)
        if divisor is None:
            return status, None
        result = []
        for value in values:
            try:
                scaled = float(value) / divisor
            except (ValueError, TypeError, OverflowError):
                return "invalid_sample", None
            if not isfinite(scaled):
                return "nonfinite", None
            result.append(scaled)
        return ("ok", result) if result else ("empty", None)

    def normalize_records(self, records, assignments, *, exclusions=None):
        """Yield each analog position in original order, including omitted inputs.

        assignments maps (version, original analog position) to (bus, quantity).
        Each pair is verified before its first result. No output files are created.
        """
        from itertools import groupby

        from osc_tools.io.position_csv import _layout, _read_record

        records = list(records)
        _, ledger, _, originals = _layout(records, exclusions)
        remaining = set(assignments)
        for version, position in remaining:
            if type(position) is not int or position < 1:
                raise ValueError("invalid assignment position")
        for entry in ledger:
            if entry["kind"] == "A":
                remaining.discard((entry["version"], entry["source_position"]))
        if remaining:
            raise ValueError("assignment outside analog ledger")
        groups = groupby(ledger, key=lambda row: row["version"])
        for record, (version, channels) in zip(records, groups, strict=True):
            analog = _read_record(record, originals).record.analog
            for channel in channels:
                if channel["kind"] != "A":
                    continue
                key = version, channel["source_position"]
                row = self.rows.get(key)
                candidates = (
                    (row,) if row is not None else tuple(self._conflicts.get(key, ()))
                )
                if not channel["included"]:
                    status, values = "excluded", None
                elif key not in assignments:
                    status, values = "unassigned", None
                else:
                    bus, quantity = assignments[key]
                    status, values = self.normalize(
                        channel,
                        analog[channel["position"] - 1],
                        bus=bus,
                        quantity=quantity,
                    )
                yield ChannelResult(channel, status, values, candidates)


PARTITIONS = ("train", "validation", "test")


def audit_splits(parts, groups):
    """Check one existing split or fold without deriving identity from bus/window names.

    Each partition supplies version IDs (one per record, bus or window).
    Unknown events stay separate, including when a version itself crosses a boundary.
    """
    versions = defaultdict(set)
    events = defaultdict(set)
    unknown = set()
    for part, members in parts.items():
        if part == "deferred":
            continue
        if part not in PARTITIONS:
            raise ValueError("unknown partition")
        for version in members:
            if not version:
                raise ValueError("missing version")
            versions[version].add(part)
            event = groups.get(version)
            if event:
                events[event].add(part)
            else:
                unknown.add(version)

    def overlaps(index):
        return {key: sorted(names) for key, names in index.items() if len(names) > 1}

    return {
        "versions": overlaps(versions),
        "events": overlaps(events),
        "unknown": sorted(unknown),
    }


def split_events(versions, groups, assignments):
    """Expand an explicit event -> partition plan. Unconfirmed versions stay deferred."""
    parts = {name: [] for name in (*PARTITIONS, "deferred")}
    for version in versions:
        event = groups.get(version)
        part = assignments.get(event, "deferred") if event else "deferred"
        if part not in parts:
            raise ValueError("unknown partition")
        parts[part].append(version)
    return parts
