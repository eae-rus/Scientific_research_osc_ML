"""Read-only checks of legacy normalization rows against explicit physical positions."""

import csv
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from types import MappingProxyType

from .position_norm import ChannelResult, Nominal, NominalIndex, scale_issues


@dataclass(frozen=True, slots=True)
class _Fields(Mapping[str, str]):
    """All rows share the same header index, including sparse 293-column files."""

    columns: Mapping[str, int]
    cells: tuple[str, ...]

    def __getitem__(self, column):
        return self.cells[self.columns[column]]

    def __iter__(self):
        return iter(self.columns)

    def __len__(self):
        return len(self.columns)


@dataclass(frozen=True, slots=True)
class SourceRow:
    name: str
    number: int
    fields: Mapping[str, str]


@dataclass(frozen=True)
class LegacyCheck:
    name: str
    source: SourceRow | None
    result: ChannelResult
    issues: tuple[str, ...]


def nominal_key(name: str, number: int, index: Mapping[str, object]) -> str | None:
    """Единый ключ H. Служебная строка nan не участвует в поиске."""
    key = name.casefold() if name else ""
    if key == "nan":
        return None
    if not key.strip() or key in index:
        raise ValueError(f"empty or duplicate nominal name at row {number}")
    return key


class LegacyNominals:
    """Index by historical name only. Never use a DAT or pair hash to select a row."""

    def __init__(self, path, *, delimiter=",", name_column="name"):
        self.path = Path(path)
        self._rows = {}
        self.service_rows = []
        with self.path.open(encoding="utf-8-sig", newline="") as stream:
            reader = csv.reader(stream, delimiter=delimiter, strict=True)
            header = next(reader, [])
            if not {name_column, "norm"}.issubset(header) or len(set(header)) != len(
                header
            ):
                raise ValueError("missing or ambiguous nominal columns")
            columns = MappingProxyType({key: i for i, key in enumerate(header)})
            for number, fields in enumerate(reader, 2):
                if len(fields) != len(header):
                    raise ValueError(f"wrong nominal column count at row {number}")
                raw = _Fields(columns, tuple(fields))
                name = raw[name_column]
                key = nominal_key(name, number, self._rows)
                row = SourceRow(name, number, raw)
                if key is None:
                    self.service_rows.append(row)
                else:
                    self._rows[key] = row

    def lookup(self, name: str) -> SourceRow | None:
        return self._rows.get(name.casefold())

    def index_for(
        self,
        name: str,
        version: str,
        assignments: Mapping[tuple[str, int], tuple[int, str]],
        *,
        allowed: Iterable[str],
    ) -> NominalIndex:
        """Scope the index to one historical H, even for identical pair hashes."""
        source = self.lookup(name)
        rows = []
        for (key, position), (bus, quantity) in assignments.items():
            if key != version:
                raise ValueError("assignment belongs to another version")
            if source is None:
                continue
            prefix = f"{bus}{quantity}"
            rows.append(
                Nominal(
                    version,
                    position,
                    bus,
                    quantity,
                    source.fields.get(prefix + "_PS", ""),
                    source.fields.get(prefix + "_base", ""),
                    source.fields["norm"],
                    f"{self.path}:{source.number}",
                )
            )
        # Two H can legitimately share a version yet have different coefficients.
        return NominalIndex(rows, allowed=allowed)

    def check(
        self,
        name: str,
        record: dict,
        assignments: Mapping[tuple[str, int], tuple[int, str]],
        *,
        allowed: Iterable[str],
        exclusions: dict | None = None,
    ) -> Iterable[LegacyCheck]:
        """Bind one H to one verified record. Preserve every source field for audit."""
        source = self.lookup(name)
        index = self.index_for(name, record["version"], assignments, allowed=allowed)
        for result in index.normalize_records(
            [record], assignments, exclusions=exclusions
        ):
            issues = []
            if source is None:
                issues.append("missing_name")
            elif result.candidates:
                (row,) = result.candidates
                if row.status not in index.allowed:
                    issues.append("denied")
                issues.extend(scale_issues(row, result.channel["ps"]))
            yield LegacyCheck(name, source, result, tuple(issues))
