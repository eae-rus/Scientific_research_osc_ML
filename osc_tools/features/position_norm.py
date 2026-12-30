"""Opt-in P8 checks. No inferred bus, P/S conversion or event linkage."""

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
        self.allowed = frozenset(allowed)
        self.rows = {}
        for row in rows:
            key = row.version, row.position
            if not row.version or row.position < 1 or not row.origin:
                raise ValueError("incomplete nominal identity")
            if key in self.rows and self.rows[key] != row:
                self.rows[key] = None
            else:
                self.rows[key] = row

    def normalize(self, channel, values, *, bus, quantity):
        """Use one analog ledger entry before bus splitting. Return status and samples."""
        if channel["kind"] != "A" or channel.get("issues"):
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
            row.bus != bus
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
        result = [float(value) / divisor for value in values]
        return ("ok", result) if all(map(isfinite, result)) else ("nonfinite", None)


def split_events(versions, groups, assignments):
    """Expand an explicit event -> partition plan. Unconfirmed versions stay deferred."""
    parts = {name: [] for name in ("train", "validation", "test", "deferred")}
    for version in versions:
        event = groups.get(version)
        part = assignments.get(event, "deferred") if event else "deferred"
        if part not in parts:
            raise ValueError("unknown partition")
        parts[part].append(version)
    return parts
