"""Opt-in, position-based precomputation for isolated historical CSV copies."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
import polars as pl

from osc_tools.features.feature_frame import (
    CLARKE_CHANNELS,
    FFT_WINDOW,
    RAW_CHANNELS,
    SAMPLING_RATE,
    feature_frame,
)
from osc_tools.features.legacy_nominals import LegacyNominals
from osc_tools.ml.labels import add_base_labels, clean_labels, get_ml_columns

from .feature_cache import checked_frame, digest
from .source_splits import identity


@dataclass(frozen=True)
class Signal:
    column: str
    source_position: int
    ps: str


@dataclass(frozen=True)
class GroupPlan:
    version: str
    signals: dict[str, Signal]
    voltage: str | None = None

    @classmethod
    def from_ledger(
        cls,
        version: str,
        ledger: Iterable[dict],
        bindings: Mapping[str, tuple[int, str]],
        *,
        voltage: str | None = None,
    ) -> GroupPlan:
        """Bind model roles to (original A position, historical CSV column).

        The caller confirms the bus and role. Never derive P/S from a short name.
        """
        by_position = {}
        for row in ledger:
            if row["version"] != version or row["kind"] != "A":
                continue
            pos = row["source_position"]
            if type(pos) is not int or pos < 1 or pos in by_position:
                raise ValueError("invalid or duplicate source position")
            by_position[pos] = row
        signals = {}
        for role, (pos, column) in bindings.items():
            row = by_position.get(pos)
            if (
                type(pos) is not int
                or not row
                or not row["included"]
                or row.get("position") is None
                or row.get("issues")
                or row.get("action") == "defer"
            ):
                raise ValueError(f"unavailable source A{pos} for {role}")
            signals[role] = Signal(column, pos, row["ps"])
        return cls(version, signals, voltage)


def select_voltage(group: pl.DataFrame, plan: GroupPlan) -> str:
    """Выбрать один источник на всю группу. Нулевая амплитуда не означает обрыв."""
    if plan.voltage not in (None, "BB", "CL"):
        raise ValueError("invalid voltage selection")
    present = set()
    for kind in ("BB", "CL"):
        for phase in "ABCN":
            key = f"U{phase} {kind}"
            column = plan.signals[key].column if key in plan.signals else key
            if (
                column in group.columns
                and group[column].cast(pl.Float64).is_finite().any()
            ):
                present.add(kind)
                break
    if plan.voltage is not None:
        if plan.voltage not in present:
            raise ValueError(f"missing selected voltage {plan.voltage}")
        return plan.voltage
    if not present:
        raise ValueError("no measured BB or CL")
    if len(present) != 1:
        raise ValueError("both BB and CL present, select one explicitly")
    return present.pop()


@dataclass(frozen=True, kw_only=True)
class CheckedPrecompute:
    """Paths are relative to cwd. Never creates splits or reads historical caches."""

    source: Path
    nominals: Path
    split: str
    groups: dict[str, GroupPlan]
    allowed: tuple[str, ...]
    num_harmonics: int = 9
    phase_polar_h1_angle_only: bool = False

    def _signature(self) -> dict:
        if self.split not in ("train", "validation", "test"):
            raise ValueError("invalid split")
        if (
            type(self.num_harmonics) is not int
            or not 1 <= self.num_harmonics <= FFT_WINDOW // 2
        ):
            raise ValueError("invalid harmonic count")
        if not self.allowed or isinstance(self.allowed, str):
            raise ValueError("explicit tuple of allowed statuses required")
        return {
            "schema": 1,
            "split": self.split,
            "source": digest(self.source),
            "nominals": digest(self.nominals),
            "allowed": sorted(self.allowed),
            "groups": {name: asdict(plan) for name, plan in self.groups.items()},
            "harmonics": self.num_harmonics,
            "h1_only": self.phase_polar_h1_angle_only,
            "window": FFT_WINDOW,
            "rate": SAMPLING_RATE,
            "channels": list(RAW_CHANNELS),
            "numpy": np.__version__,
            "polars": pl.__version__,
        }

    def load(self, folder: Path) -> pl.DataFrame:
        """Read only an exact match. No fallback to train.csv or test_precomputed.csv."""
        return checked_frame(folder, self._signature)

    def build(self, folder: Path) -> pl.DataFrame:
        """Create a separate cache or reuse a verified match. Never overwrite a mismatch."""
        return checked_frame(folder, self._signature, self._calculate)

    def _normalize(
        self, group: pl.DataFrame, name: str, table: LegacyNominals
    ) -> tuple[np.ndarray, str]:
        """Отсчёты × 8 в относительных единицах. Пропуск в обязательном входе запрещён."""
        h, bus = identity(name)
        if bus is None:
            raise ValueError("Diff current has no approved eight-channel mapping")
        plan = self.groups[name]
        voltage = select_voltage(group, plan)
        quantities = {"IA": "Ip", "IB": "Ip", "IC": "Ip", "IN": "Iz"}
        quantities.update(
            {
                f"U{phase} {voltage}": "Ub" if voltage == "BB" else "Uc"
                for phase in "ABCN"
            }
        )
        assignments = {}
        columns = set()
        for role, quantity in quantities.items():
            signal = plan.signals.get(role)
            if signal is None or signal.column not in group.columns:
                raise ValueError(f"missing required channel {role}")
            key = plan.version, signal.source_position
            if key in assignments or signal.column in columns:
                raise ValueError(f"reused source position or column at {role}")
            assignments[key] = bus, quantity
            columns.add(signal.column)
        index = table.index_for(h, plan.version, assignments, allowed=self.allowed)
        raw = np.empty((group.height, 8), dtype=np.float32)
        for i, (role, quantity) in enumerate(quantities.items()):
            signal = plan.signals[role]
            channel = {
                "kind": "A",
                "version": plan.version,
                "source_position": signal.source_position,
                "ps": signal.ps,
            }
            samples = group[signal.column].cast(pl.Float64)
            if samples.null_count():
                raise ValueError(f"{role}: null sample")
            if samples.is_nan().any():
                raise ValueError(f"{role}: NaN sample")
            status, values = index.normalize(
                channel, samples, bus=bus, quantity=quantity
            )
            if status != "ok":
                raise ValueError(f"{role} at A{signal.source_position}: {status}")
            raw[:, i] = values
        if not np.isfinite(raw).all():
            raise ValueError("nonfinite normalized input")
        return raw, voltage

    def _calculate(self) -> pl.DataFrame:
        with self.source.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, strict=True), [])
        if len(header) != len(set(header)) or not {"file_name", "sample"} <= set(
            header
        ):
            raise ValueError("missing keys or duplicate CSV header")
        data = pl.read_csv(
            self.source,
            schema_overrides={"file_name": pl.String, "sample": pl.Int64},
            infer_schema_length=None,
        )
        if (
            data.is_empty()
            or data["file_name"].null_count()
            or data["sample"].null_count()
        ):
            raise ValueError("missing input rows or keys")
        if set(data["file_name"].unique()) != set(self.groups):
            raise ValueError("group plan does not cover exactly the input names")
        table = LegacyNominals(self.nominals)
        labeled = add_base_labels(clean_labels(data))
        order = []
        ready = []
        selected = {}

        def batches() -> Iterator[tuple[pl.DataFrame, np.ndarray, np.ndarray]]:
            for group in labeled.with_row_index("__order").partition_by(
                "file_name", maintain_order=True
            ):
                name = group["file_name"][0]
                try:
                    values, selected[name] = self._normalize(group, name, table)
                except ValueError as exc:
                    raise ValueError(f"{name}: {exc}") from exc
                order.extend(group["__order"])
                ready.append(np.arange(group.height) >= FFT_WINDOW - 1)
                # Все восемь позиций проверены. Измеренный ноль не маскируется.
                yield group, values, np.zeros(8, dtype=bool)

        features = feature_frame(
            batches(),
            get_ml_columns(labeled),
            self.num_harmonics,
            self.phase_polar_h1_angle_only,
        )
        features = (
            features.with_columns(
                pl.Series("__order", order),
                pl.Series("fft_ready", np.concatenate(ready)),
            )
            .sort("__order")
            .drop("__order")
        )
        if not features.select("file_name", "sample").equals(
            data.select("file_name", "sample")
        ):
            raise ValueError("precomputed keys differ from input")
        # До конца первого окна фазоры и мощности неизвестны. Мгновенные
        # токи, напряжения и компоненты Кларка доступны с первого отсчёта.
        instantaneous = set(RAW_CHANNELS + CLARKE_CHANNELS)
        spectral = [
            c
            for c in features.columns
            if c not in instantaneous
            and c not in {"sample", "file_name", "fft_ready"}
            and not c.startswith(("ML_", "Target_"))
        ]
        features = features.with_columns(
            pl.when(pl.col("fft_ready")).then(pl.col(spectral)).otherwise(None)
        )
        # Сохраняем и непринятые повторы, и исходные пропуски отдельно от признаков.
        return features.with_columns(
            pl.col("file_name").replace_strict(selected).alias("voltage_source"),
            *(
                data[c].alias("source__" + c)
                for c in header
                if c not in ("file_name", "sample")
            ),
        )
