"""Opt-in P8 checks. No inferred bus, P/S conversion or event linkage."""

from collections import defaultdict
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
    base: float
    status: str
    origin: str


class NominalIndex:
    """Index complete evidence rows. Never merge fields across sources."""

    def __init__(self, rows, *, allowed):
        self.allowed = frozenset([allowed] if isinstance(allowed, str) else allowed)
        if any(
            not isinstance(status, str) or not status.strip() for status in self.allowed
        ):
            raise ValueError("expected explicit nominal statuses")
        self.rows = {}
        for row in rows:
            key = row.version, row.position
            if (
                not row.version
                or type(row.position) is not int
                or row.position < 1
                or not row.origin
            ):
                raise ValueError("incomplete nominal identity")
            if key in self.rows and self.rows[key] != row:
                self.rows[key] = None
            else:
                self.rows[key] = row

    def normalize(self, channel, values, *, bus, quantity):
        """Use one analog ledger entry before bus splitting. Return status and samples."""
        if not channel.get("included", True):
            return "excluded", None
        if (
            channel["kind"] != "A"
            or channel.get("issues")
            or channel.get("action") == "defer"
        ):
            return "unresolved", None
        key = channel["version"], channel["source_position"]
        if key not in self.rows:
            return "missing", None
        row = self.rows[key]
        if row is None:
            return "conflict", None
        if row.status not in self.allowed:
            return "denied", None
        if (
            type(bus) is not int
            or bus < 0
            or type(row.bus) is not int
            or row.bus != bus
            or row.quantity != quantity
            or quantity not in FACTORS
            or row.ps not in ("P", "S")
            or row.ps != channel["ps"]
        ):
            return "scale", None
        try:
            divisor = FACTORS[quantity] * float(row.base)
        except (ValueError, TypeError, OverflowError):
            return "base", None
        if divisor <= 0 or not isfinite(divisor):
            return "base", None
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
