"""Explicit, one-based D positions for ML projection and contact comparisons."""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass, field

import numpy as np
import polars as pl

from osc_tools.core.comtrade_custom import Comtrade
from osc_tools.io.sample_table import check_sample_step, classify_label, numeric_samples

_CODE = re.compile(r"ML_[1-3](?:_[0-9]+)*")


@dataclass(frozen=True)
class LabelProfile:
    """Allowed fields, not a promise that each field is annotated in every file."""

    fields: tuple[str, ...]
    positions: Mapping[tuple[str, str], int] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if (
            not isinstance(self.fields, tuple)
            or not self.fields
            or any(
                not isinstance(c, str) or not _CODE.fullmatch(c) for c in self.fields
            )
            or len(set(self.fields)) != len(self.fields)
        ):
            raise ValueError("expected unique ML fields")
        for (group, name), pos in self.positions.items():
            if not group or name not in self.fields or type(pos) is not int or pos < 1:
                raise ValueError("invalid ML position binding")

    def check_columns(self, columns: list[str]) -> None:
        extra = [c for c in columns if c.startswith("ML_") and c not in self.fields]
        if extra:
            raise ValueError(f"ML fields outside profile: {extra}")

    def inspect(self, record: Comtrade, group: str) -> LabelSelection:
        """Keep every ML position of this exact bus, including unresolved repeats."""
        match = re.fullmatch(r".+_Bus ([0-9]+)", group)
        if not match:
            raise ValueError(f"expected a full bus group: {group}")
        return self._selection(record, group, self.index(record).get(match[1], {}))

    @staticmethod
    def index(record: Comtrade) -> dict[str, dict[str, list[int]]]:
        """Index all original D labels once per record without scanning sample arrays."""
        buses = {}
        for pos, name in enumerate(record.status_channel_ids, 1):
            match = re.fullmatch(r"MLsignal_([0-9]+)_(.*)", name.strip())
            if match:
                fields = buses.setdefault(match[1], {})
                fields.setdefault("ML_" + match[2], []).append(pos)
        return buses

    def _selection(
        self, record: Comtrade, group: str, candidates: dict[str, list[int]]
    ) -> LabelSelection:

        raw = {
            f"D__{pos}": record.status[pos - 1]
            for pos in sorted(p for positions in candidates.values() for p in positions)
        }
        selected = {}
        for name in self.fields:
            available = candidates.get(name, [])
            pos = self.positions.get((group, name))
            if pos is not None:
                if pos not in available:
                    raise ValueError(f"{group}: D{pos} is not {name}")
                selected[name] = pos
            elif len(available) == 1:
                selected[name] = available[0]
        return LabelSelection(
            group,
            self,
            dict(candidates),
            selected,
            pl.DataFrame(raw),
            record.total_samples,
        )


@dataclass(frozen=True)
class LabelSelection:
    group: str
    profile: LabelProfile
    candidates: dict[str, list[int]]
    selected: dict[str, int]
    physical: pl.DataFrame
    samples: int | None = None

    def compare_window(self, frame: pl.DataFrame) -> dict:
        """Audit a single complete bus or event window using zero-based sample indices.

        Compare every candidate, even unresolved repeats. No index shift, filling,
        inference of origin or choice of label by agreement. Intervals are inclusive.
        """
        if frame.is_empty() or not {"file_name", "sample"} <= set(frame.columns):
            raise ValueError("expected nonempty file_name and sample keys")
        name = frame["file_name"][0]
        if (
            not isinstance(name, str)
            or frame["file_name"].n_unique() != 1
            or not re.fullmatch(re.escape(self.group) + r"(?: *_event N[0-9]+)?", name)
        ):
            raise ValueError(f"expected one window of {self.group}")
        frame = numeric_samples(frame)
        check_sample_step(frame)
        start, end = frame["sample"][0], frame["sample"][-1]
        length = self.physical.height if self.samples is None else self.samples
        if start < 0 or end >= length:
            raise ValueError("window outside original sample range")
        self.profile.check_columns(frame.columns)
        self.profile.check_columns(list(self.candidates))
        positions = {}
        fields = {}
        for column in self.profile.fields:
            sources = self.candidates.get(column, [])
            labels = None
            if column in frame.columns:
                labels = classify_label(frame[column]).to_numpy()
                fields[column] = {
                    "positions": sources,
                    "missing": int((labels == -1).sum()),
                    "invalid": int((labels == -2).sum()),
                    "ones": int((labels == 1).sum()),
                }
            for pos in sources:
                bits = self.physical[f"D__{pos}"].slice(start, frame.height).to_numpy()
                result = {
                    "field": column,
                    "selected": self.selected.get(column) == pos,
                    "ones": int((bits == 1).sum()),
                    "compared": 0,
                    "different": None,
                }
                if labels is not None:
                    valid = labels >= 0
                    delta = valid & (bits != labels)
                    result.update(
                        compared=int(valid.sum()),
                        different=int(delta.sum()) if valid.any() else None,
                        csv_only=_intervals(delta & (labels == 1), start),
                        dat_only=_intervals(delta & (bits == 1), start),
                    )
                positions[pos] = result
        return {
            "file_name": name,
            "first": start,
            "last": end,
            "fields": fields,
            "positions": positions,
            "absent_fields": [k for k in self.profile.fields if k not in fields],
        }

    def project(self) -> pl.DataFrame:
        """Refuse unknown and unresolved D inputs. Missing fields stay absent."""
        self.profile.check_columns(list(self.candidates))
        ambiguous = {k: v for k, v in self.candidates.items() if k not in self.selected}
        if ambiguous:
            raise ValueError(f"{self.group}: ambiguous ML positions {ambiguous}")
        return self.physical.select(
            pl.col(f"D__{pos}").alias(name) for name, pos in self.selected.items()
        )


def _intervals(mask: np.ndarray, start: int) -> list[tuple[int, int]]:
    """Переходы на границах окна не считаются фронтами исходного сигнала."""
    edges = np.flatnonzero(np.diff(mask, prepend=False, append=False))
    return [(start + int(a), start + int(b) - 1) for a, b in edges.reshape(-1, 2)]


def compare_contacts(
    before: Comtrade, after: Comtrade, *, positions: Mapping[int, int] | None = None
) -> dict:
    """Compare on a common sample grid. Optional map is source D → destination D.

    Counts by (name, y) distinguish missing contacts from changed bits. Exact
    matches compare all declared samples and never constitute a position map.
    """
    if before.total_samples != after.total_samples or not np.array_equal(
        before.time, after.time
    ):
        raise ValueError("different reader time grids")
    mapping = dict(positions or {})
    if any(
        type(i) is not int or not 1 <= i <= len(record.status)
        for record, indices in ((before, mapping), (after, mapping.values()))
        for i in indices
    ) or len(set(mapping.values())) != len(mapping):
        raise ValueError("invalid digital position map")

    def keys(record: Comtrade) -> list[tuple[str, int, bytes]]:
        return [
            (ch.name, ch.y, np.packbits(bits).tobytes())
            for ch, bits in zip(record.cfg.status_channels, record.status, strict=True)
        ]

    left, right = keys(before), keys(after)
    matches = defaultdict(list)
    for pos, key in enumerate(right, 1):
        matches[key].append(pos)
    rows = []
    for pos, key in enumerate(left, 1):
        target = mapping.get(pos)
        rows.append(
            {
                "source": pos,
                "equal_positions": matches.get(key, []),
                "mapped": target,
                "mapped_equal": None if target is None else key == right[target - 1],
                "mapped_bits_equal": None
                if target is None
                else key[2] == right[target - 1][2],
            }
        )
    source = Counter(k[:2] for k in left)
    dest = Counter(k[:2] for k in right)
    return {
        "channels": rows,
        "counts": [
            {
                "name": name,
                "y": y,
                "before": source[name, y],
                "after": dest[name, y],
                "deficit": max(0, source[name, y] - dest[name, y]),
            }
            for name, y in (source | dest)
        ],
        "unmatched_signals": sum((Counter(left) - Counter(right)).values()),
    }
