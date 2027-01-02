"""Opt-in, position-based precomputation for isolated historical CSV copies."""

from __future__ import annotations

import csv
from collections.abc import Iterable, Iterator, Mapping
from dataclasses import asdict, dataclass, field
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
from osc_tools.io.position_csv import read_original, verify_original
from osc_tools.io.sample_table import check_sample_step, classify_label, numeric_samples
from osc_tools.ml.labels import add_base_labels, clean_labels, get_ml_columns

from .feature_cache import (
    calculation_inputs,
    checked_frame,
)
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

    def validate(self) -> None:
        """Validate full bindings before comparing identities or opening a cache."""
        if not isinstance(self.version, str) or not self.version.strip():
            raise ValueError("missing version")
        if self.voltage not in (None, "BB", "CL"):
            raise ValueError("invalid voltage selection")
        for role, signal in self.signals.items():
            if type(signal.source_position) is not int or signal.source_position < 1:
                raise ValueError(f"invalid source position at {role}")
            column = signal.column
            if not isinstance(column, str) or not column.strip():
                raise ValueError(f"empty source column at {role}")
            if column in {
                "file_name",
                "sample",
                "__order",
                "fft_ready",
                "voltage_source",
            } or column.startswith(("ML_", "Target_", "source__", "D__")):
                raise ValueError(f"reserved column {column} at {role}")

    def compare_analogs(
        self, frame: pl.DataFrame, pair: dict, *, roles: Iterable[str] | None = None
    ) -> dict:
        """Compare mapped rows of one unnormalized window, including partial profiles."""
        self.validate()
        if (
            frame.is_empty()
            or not {"file_name", "sample"} <= set(frame.columns)
            or frame["file_name"].n_unique() != 1
            or not frame["file_name"][0]
        ):
            raise ValueError("expected one named analog window")
        group = numeric_samples(frame)
        check_sample_step(group)
        start = group["sample"][0]
        stop = start + group.height
        record = read_original(pair, self.version)
        if start < 0 or stop > record.total_samples:
            raise ValueError("window outside analog pair")
        result = {}
        for role in self.signals if roles is None else roles:
            signal = self.signals.get(role)
            if not signal or signal.column not in group.columns or role in result:
                raise ValueError(f"missing or repeated analog binding: {role}")
            pos = signal.source_position
            if pos > len(record.analog):
                raise ValueError(f"{self.version}: missing A{pos}")
            expected = np.asarray(record.analog[pos - 1][start:stop], dtype=np.float32)
            actual = group[signal.column].cast(pl.Float32).to_numpy()
            if not np.isfinite(actual).all() or not np.isfinite(expected).all():
                raise ValueError(f"{role}: incomplete analog samples")
            different = np.flatnonzero(actual != expected)
            result[role] = {
                "position": pos,
                "compared": group.height,
                "different": int(different.size),
                "first": start + int(different[0]) if different.size else None,
            }
        if not result:
            raise ValueError("no analog roles to compare")
        return result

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
                or row["included"] is not True
                or type(row.get("position")) is not int
                or row["position"] < 1
                or row.get("issues")
                or row.get("action") == "defer"
            ):
                raise ValueError(f"unavailable source A{pos} for {role}")
            signals[role] = Signal(column, pos, row["ps"])
        plan = cls(version, signals, voltage)
        plan.validate()
        return plan


@dataclass(frozen=True)
class VoltageCoverage:
    """Counts across four phase inputs, including neutral, before normalization."""

    missing_columns: tuple[str, ...]
    nulls: int
    nan: int
    infinite: int
    zeros: int
    nonzero: int

    @property
    def measured(self) -> bool:
        return bool(self.zeros or self.nonzero)


@dataclass(frozen=True)
class InputReport:
    file_name: str
    samples: int
    coverage: dict[str, VoltageCoverage]
    selected: str | None
    error: str | None
    # Per input field, before any historical zero filling.
    missing_labels: dict[str, int] = field(default_factory=dict)
    invalid_labels: dict[str, int] = field(default_factory=dict)


def voltage_coverage(
    group: pl.DataFrame, signals: Mapping[str, Signal]
) -> dict[str, VoltageCoverage]:
    result = {}
    for kind in ("BB", "CL"):
        missing = []
        nulls = nan = infinite = zeros = nonzero = 0
        for phase in "ABCN":
            key = f"U{phase} {kind}"
            column = signals[key].column if key in signals else key
            if column not in group.columns:
                missing.append(column)
                continue
            values = group[column].cast(pl.Float64)
            # В NumPy null и NaN объединяются. Число исходных null берём до перехода.
            absent = values.null_count()
            array = values.to_numpy()
            n_nan = int(np.isnan(array).sum())
            n_inf = int(np.isinf(array).sum())
            n_zero = int((array == 0).sum())
            nulls += absent
            nan += n_nan - absent
            infinite += n_inf
            zeros += n_zero
            nonzero += len(array) - n_nan - n_inf - n_zero
        result[kind] = VoltageCoverage(
            tuple(missing), nulls, nan, infinite, zeros, nonzero
        )
    return result


def select_voltage(group: pl.DataFrame, plan: GroupPlan) -> str:
    """Выбрать один источник на всю группу. Нулевая амплитуда не означает обрыв."""
    plan.validate()
    return choose_voltage(voltage_coverage(group, plan.signals), plan.voltage)


def choose_voltage(coverage: dict[str, VoltageCoverage], selected: str | None) -> str:
    present = {kind for kind, stats in coverage.items() if stats.measured}
    if selected is not None:
        if selected not in present:
            raise ValueError(f"missing selected voltage {selected}")
        return selected
    if not present:
        raise ValueError("no measured BB or CL")
    if len(present) != 1:
        raise ValueError("both BB and CL present, select one explicitly")
    return present.pop()


def input_quantities(voltage: str | None) -> dict[str, str]:
    """Порядок входов IA…UN. Без выбранного источника делитель U неизвестен."""
    result = dict.fromkeys(RAW_CHANNELS[:3], "Ip")
    result["IN"] = "Iz"
    for role in RAW_CHANNELS[4:]:
        key = f"{role} {voltage}" if voltage else role
        result[key] = {"BB": "Ub", "CL": "Uc"}.get(voltage, "")
    return result


def scale_samples(samples: pl.Series, divisor: float, out: np.ndarray, role: str) -> None:
    """Один канал в порядке отсчётов. Деление в Float64, округление до Float32 один раз."""
    with np.errstate(over="ignore", invalid="ignore"):
        np.divide(samples.to_numpy(), divisor, out=out, dtype=np.float64)
    if not np.isfinite(out).all():
        raise ValueError(f"{role}: nonfinite normalized input")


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
    required_labels: tuple[str, ...] | None = None
    analog_pairs: Mapping[str, dict] | None = None

    def _pair(self, version: str) -> dict:
        if self.analog_pairs is None or version not in self.analog_pairs:
            raise ValueError(f"missing analog pair for {version}")
        return self.analog_pairs[version]

    def _validate_options(self) -> None:
        fields = self.required_labels
        if fields is not None and (
            not isinstance(fields, tuple)
            or not fields
            or any(not isinstance(c, str) or not c.startswith("ML_") for c in fields)
            or len(set(fields)) != len(fields)
        ):
            raise ValueError("expected a nonempty tuple of unique ML_ fields")
        if self.split not in ("train", "validation", "test"):
            raise ValueError("invalid split")
        if (
            type(self.num_harmonics) is not int
            or not 1 <= self.num_harmonics <= FFT_WINDOW // 2
        ):
            raise ValueError("invalid harmonic count")
        if not self.allowed or isinstance(self.allowed, str):
            raise ValueError("explicit tuple of allowed statuses required")
        if type(self.phase_polar_h1_angle_only) is not bool:
            raise ValueError("expected boolean h1 flag")

    def _signature(self) -> dict:
        self._validate_options()
        for plan in self.groups.values():
            plan.validate()
        return {
            "schema": 3,
            **(
                {
                    "analog_pairs": {
                        v: verify_original(self._pair(v), v)
                        for v in sorted({plan.version for plan in self.groups.values()})
                    }
                }
                if self.analog_pairs is not None
                else {}
            ),
            **(
                {"required_labels": sorted(self.required_labels)}
                if self.required_labels
                else {}
            ),
            **calculation_inputs(
                self.source,
                self.nominals,
                self.split,
                self.num_harmonics,
                self.phase_polar_h1_angle_only,
                FFT_WINDOW,
                SAMPLING_RATE,
            ),
            "allowed": sorted(self.allowed),
            "groups": {name: asdict(plan) for name, plan in self.groups.items()},
        }

    def load(self, folder: Path) -> pl.DataFrame:
        """Read only an exact match. No fallback to train.csv or test_precomputed.csv."""
        return checked_frame(folder, self._signature)

    def build(self, folder: Path) -> pl.DataFrame:
        """Create a separate cache or reuse a verified match. Never overwrite a mismatch."""
        return checked_frame(folder, self._signature, self._calculate)

    def _normalize(
        self,
        group: pl.DataFrame,
        name: str,
        table: LegacyNominals,
        voltage: str,
        h: str,
        bus: int,
    ) -> np.ndarray:
        """Отсчёты × 8 в относительных единицах. Пропуск в обязательном входе запрещён."""
        if self.analog_pairs is None:
            check_sample_step(group)
        plan = self.groups[name]
        quantities = input_quantities(voltage)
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
        if self.analog_pairs is not None:
            report = plan.compare_analogs(
                group, self._pair(plan.version), roles=quantities
            )
            for role, row in report.items():
                if row["different"]:
                    raise ValueError(
                        f"{plan.version} {role} A{row['position']}: "
                        f"{row['different']} analog differences, first sample {row['first']}"
                    )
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
            status, divisor = index.checked_divisor(channel, bus=bus, quantity=quantity)
            if divisor is None:
                raise ValueError(f"{role} at A{signal.source_position}: {status}")
            scale_samples(samples, divisor, raw[:, i], f"{role} at A{signal.source_position}")
        return raw

    def _read_source(self, *, inspect: bool = False) -> pl.DataFrame:
        with self.source.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, strict=True), [])
        if len(header) != len(set(header)) or not {"file_name", "sample"} <= set(
            header
        ):
            raise ValueError("missing keys or duplicate CSV header")
        schema = {"file_name": pl.String, "sample": pl.String}
        if inspect or self.required_labels:
            labels = [c for c in header if c.startswith("ML_")]
            if self.required_labels and set(labels) != set(self.required_labels):
                missing = sorted(set(self.required_labels) - set(labels))
                extra = sorted(set(labels) - set(self.required_labels))
                raise ValueError(
                    f"ML header mismatch: missing={missing}, extra={extra}"
                )
            schema.update(dict.fromkeys(labels, pl.String))
        data = pl.read_csv(
            self.source,
            schema_overrides=schema,
            infer_schema_length=None,
        )
        if (
            data.is_empty()
            or data["file_name"].null_count()
            or data["sample"].null_count()
        ):
            raise ValueError("missing input rows or keys")
        if "__order" in header:
            raise ValueError("reserved column __order")
        return numeric_samples(data)

    def _groups(
        self,
        data: pl.DataFrame,
        *,
        inspect: bool = False,
    ) -> Iterator[tuple[InputReport, pl.DataFrame, np.ndarray | None]]:
        table = LegacyNominals(self.nominals)
        remaining = set(self.groups)
        labels = get_ml_columns(data) if inspect or self.required_labels else []
        if labels:
            data = data.with_columns(classify_label(data[c]).alias(c) for c in labels)
        for group in data.with_row_index("__order").partition_by(
            "file_name", maintain_order=True
        ):
            name = group["file_name"][0]
            remaining.discard(name)
            plan = self.groups.get(name)
            coverage = {}
            voltage = None
            missing = {}
            invalid = {}
            for column in labels:
                classified = group[column]
                missing[column] = int((classified == -1).sum())
                invalid[column] = int((classified == -2).sum())
            try:
                if plan is not None:
                    plan.validate()
                coverage = voltage_coverage(group, plan.signals if plan else {})
                if plan is None:
                    raise ValueError("missing group plan")
                h, bus = identity(name)
                if bus is None:
                    raise ValueError(
                        "Diff current has no approved eight-channel mapping"
                    )
                voltage = choose_voltage(coverage, plan.voltage)
                if self.required_labels and (
                    any(missing.values()) or any(invalid.values())
                ):
                    raise ValueError("missing or invalid ML values")
                values = self._normalize(group, name, table, voltage, h, bus)
            except (ValueError, pl.exceptions.InvalidOperationError) as exc:
                yield (
                    InputReport(
                        name,
                        group.height,
                        coverage,
                        voltage,
                        str(exc),
                        missing,
                        invalid,
                    ),
                    group,
                    None,
                )
            else:
                yield (
                    InputReport(
                        name, group.height, coverage, voltage, None, missing, invalid
                    ),
                    group,
                    values,
                )
        for name in sorted(remaining):
            yield (
                InputReport(name, 0, {}, None, "group absent from CSV"),
                pl.DataFrame(),
                None,
            )

    def inspect(self) -> list[InputReport]:
        """Audit all input groups, including failed ones. No FFT, cache or file writes."""
        self._validate_options()
        return [
            report
            for report, _, _ in self._groups(
                self._read_source(inspect=True), inspect=True
            )
        ]

    def _calculate(self) -> pl.DataFrame:
        data = self._read_source()
        header = data.columns
        ml_cols = get_ml_columns(data)
        order = []
        ready = []
        selected = {}

        def batches() -> Iterator[tuple[pl.DataFrame, np.ndarray, np.ndarray]]:
            for report, group, values in self._groups(data):
                if values is None:
                    raise ValueError(f"{report.file_name}: {report.error}")
                selected[report.file_name] = report.selected
                order.extend(group["__order"])
                ready.append(np.arange(group.height) >= FFT_WINDOW - 1)
                # Все восемь позиций проверены. Измеренный ноль не маскируется.
                labels = group.select("file_name", "sample", *ml_cols)
                if not self.required_labels:
                    labels = clean_labels(labels)
                yield (
                    add_base_labels(labels),
                    values,
                    np.zeros(8, dtype=bool),
                )

        features = feature_frame(
            batches(),
            ml_cols,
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
