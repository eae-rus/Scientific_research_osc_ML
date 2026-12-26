"""Versioned spectral feature contracts Phase 5, independent of legacy Phase 4."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, Sequence

import numpy as np

from osc_tools.features.phasor import (
    calculate_symmetrical_components,
    calculate_symmetrical_components_from_line,
)
from .phase5_contracts import (
    CHANNEL_ORDER,
    ChannelProvenance,
    TemporalMode,
    TimebaseContract,
    available_harmonics,
    periods_to_samples,
    spectral_positions,
)


FeatureVersion = Literal["A", "B", "B_H123", "B_PHASE", "B_PHASE_H123"]
SYMMETRIC_NAMES = ("I1", "I2", "I0", "U1", "U2", "U0")
PHASE_CHANNELS = ("IA", "IB", "IC", "UA", "UB", "UC")


@dataclass(frozen=True)
class SpectralFeatureConfig:
    """Сериализуемый feature contract v2 без неявных legacy defaults."""

    version: FeatureVersion
    standard_harmonics: int = 9
    low_periods: tuple[int, ...] = (2, 4, 6, 10)

    def __post_init__(self) -> None:
        if self.version in ("B_H123", "B_PHASE_H123"):
            # Отдельный контракт: три гармоники, без низкочастотных окон.
            # Схемы A/B и их checkpoint остаются неизменными.
            object.__setattr__(self, "standard_harmonics", 3)
            object.__setattr__(self, "low_periods", ())
        elif self.version not in ("A", "B", "B_PHASE"):
            raise ValueError(f"Неизвестный спектральный контракт: {self.version}")

    @property
    def contract_name(self) -> str:
        return f"feature_contract_v2_{self.version.lower()}"

    @property
    def phase_channels(self) -> bool:
        return self.version in ("B_PHASE", "B_PHASE_H123")

    def pdr_context_samples(self, timebase: TimebaseContract) -> int:
        """Размер целого окна РНМ, включая предысторию Фурье."""
        periods = 10 if self.phase_channels else (
            timebase.window_periods + max(self.low_periods, default=1)
        )
        return periods_to_samples(periods, timebase.spp)

    def pdr_positions(self, timebase: TimebaseContract, mode: TemporalMode) -> tuple[int, ...]:
        """Позиции срезов внутри окна РНМ, от первой доступной гармоники."""
        history = 1 if self.phase_channels else max(self.low_periods, default=1)
        total = self.pdr_context_samples(timebase)
        positions = spectral_positions(
            total, timebase.spp, mode, history_periods=history,
            stride_fraction=timebase.stride_fraction,
        )
        if self.phase_channels and positions[-1] != total - 1:
            # У последовательности с округлённым шагом крайний срез нужен для lp10.
            positions += (total - 1,)
        return positions


@dataclass(frozen=True)
class FeatureSchema:
    """Порядок внешних ``magnitude, angle`` признаков и их физические группы."""

    contract_name: str
    names: tuple[str, ...]
    groups: tuple[str, ...]


class SpectralFeatureBuilder:
    """Строитель Phase 5 A/B с NaN propagation и harmonics availability mask."""

    def __init__(self, config: SpectralFeatureConfig) -> None:
        self.config = config
        self.schema = self._schema()

    def _schema(self) -> FeatureSchema:
        names: list[str] = []
        groups: list[str] = []
        harmonics = [f"h{h}" for h in range(1, self.config.standard_harmonics + 1)] + [f"lp{p}" for p in self.config.low_periods]
        bases = SYMMETRIC_NAMES
        if self.config.version == "A":
            bases = CHANNEL_ORDER
        elif self.config.phase_channels:
            bases = PHASE_CHANNELS
        for harmonic in harmonics:
            for base in bases:
                names.extend((f"{base}_{harmonic}_magnitude", f"{base}_{harmonic}_angle"))
                groups.extend((base, base))
            if self.config.version == "A" and harmonic == "h1":
                for base in SYMMETRIC_NAMES:
                    names.extend((f"{base}_{harmonic}_magnitude", f"{base}_{harmonic}_angle"))
                    groups.extend((base, base))
        return FeatureSchema(self.config.contract_name, tuple(names), tuple(groups))

    def build(self, raw: np.ndarray, spp: int, positions: Sequence[int] | None = None,
              voltage_basis: str = "phase", channel_provenance: Sequence[int] | None = None,
              zero_unavailable_low_history: bool = False,
              phasor_backend: str = "fft",
              ) -> tuple[np.ndarray, np.ndarray, dict[str, object]]:
        """Вернуть ``features, missing_mask, metadata`` для raw `(T, 8)` окна.

        Недоступные компоненты помечаются в mask формы mag+angle.
        Недоступные субгармоники фазного входа зануляются, прочие пропуски — NaN.
        """
        raw = np.asarray(raw, dtype=np.float32)
        if raw.ndim != 2 or raw.shape[1] != 8:
            raise ValueError(f"Ожидался raw (T, 8), получен {raw.shape}")
        if channel_provenance is None:
            channel_provenance_array = np.where(
                np.isfinite(raw).any(axis=0),
                int(ChannelProvenance.MEASURED),
                int(ChannelProvenance.MISSING),
            ).astype(np.uint8)
        else:
            channel_provenance_array = np.asarray(channel_provenance, dtype=np.uint8)
            if channel_provenance_array.shape != (8,):
                raise ValueError("channel_provenance должен иметь форму (8,)")
        positions_array = np.asarray((spp - 1,) if positions is None else positions, dtype=np.int64)
        if np.any(positions_array < 0):
            raise ValueError("Позиции FFT не могут быть отрицательными")
        backends = {"fft": self._phasors, "prefix": self._phasors_prefix}
        if phasor_backend not in backends:
            raise ValueError("Расчёт спектра: fft или prefix")
        phasors = backends[phasor_backend]
        standard = phasors(raw, positions_array, spp, self.config.standard_harmonics)
        lows = [phasors(raw, positions_array, spp * period, 1)[:, :, 0] for period in self.config.low_periods]
        available = set(available_harmonics(spp, self.config.standard_harmonics))
        blocks: list[np.ndarray] = []
        for harmonic in range(self.config.standard_harmonics):
            phase = standard[:, :, harmonic]
            if harmonic + 1 not in available:
                phase[:] = np.nan + 1j * np.nan
            if self.config.phase_channels:
                blocks.append(self._phase_block(phase, voltage_basis, channel_provenance_array))
            else:
                blocks.append(self._block(
                    phase, voltage_basis, include_phase=self.config.version == "A",
                    include_symmetric=self.config.version != "A" or harmonic == 0,
                ))
        for phase in lows:
            if self.config.phase_channels:
                blocks.append(self._phase_block(phase, voltage_basis, channel_provenance_array))
            else:
                blocks.append(self._block(phase, voltage_basis, include_phase=self.config.version == "A",
                                          include_symmetric=self.config.version != "A"))
        features = np.concatenate(blocks, axis=1).astype(np.float32)
        missing_mask = ~np.isfinite(features)
        feature_provenance = self._feature_provenance(
            channel_provenance_array, voltage_basis, available
        )
        # Ранний пуск: ноль — заглушка, не измеренная нулевая компонента.
        # Маска остаётся True; недоступность по Найквисту/каналам не снимается.
        if self.config.phase_channels and self.config.low_periods:
            n_low = 2 * len(PHASE_CHANNELS) * len(self.config.low_periods)
            low = features[:, -n_low:]
            low[~np.isfinite(low)] = 0.0
        elif zero_unavailable_low_history:
            for column, name in enumerate(self.schema.names):
                harmonic = name.rsplit("_", 2)[1]
                if harmonic.startswith("lp"):
                    too_early = positions_array < spp * int(harmonic[2:]) - 1
                    features[too_early, column] = 0.0
        return features, missing_mask, {
            "phasor_backend": phasor_backend,
            "zero_unavailable_low_history": zero_unavailable_low_history,
            "feature_contract": self.schema.contract_name, "feature_names": self.schema.names,
            "available_harmonics": sorted(available), "spp": spp, "voltage_basis": voltage_basis,
            "positions": positions_array.tolist(), "position_semantics": "window_end_inclusive",
            "feature_provenance": feature_provenance.tolist(),
        }

    def unavailable_low_history(self, positions: np.ndarray, spp: int) -> np.ndarray:
        """Маска субгармоник, для которых с начала окна ещё не хватает отсчётов."""
        mask = np.zeros((len(positions), len(self.schema.names)), dtype=bool)
        for column, name in enumerate(self.schema.names):
            harmonic = name.rsplit("_", 2)[1]
            if harmonic.startswith("lp"):
                mask[:, column] = positions < spp * int(harmonic[2:]) - 1
        return mask

    def _feature_provenance(
        self,
        channels: np.ndarray,
        voltage_basis: str,
        available: set[int],
    ) -> np.ndarray:
        """Спроецировать provenance физических каналов на feature schema."""

        # РНМ: в следующем опыте проверить общий признак наличия для
        # измеренных и восстановленных фазных величин. В обученных моделях
        # DERIVED и MEASURED различаются, менять кодировку без проверки нельзя.
        current_ok = np.all(channels[:3] != int(ChannelProvenance.MISSING))
        voltage_ok = np.all(channels[4:7] != int(ChannelProvenance.MISSING))
        line_ok = np.count_nonzero(channels[4:7] != ChannelProvenance.MISSING) >= 2
        result: list[int] = []
        for name in self.schema.names:
            base, harmonic, _component = name.rsplit("_", 2)
            if harmonic.startswith("h") and int(harmonic[1:]) not in available:
                result.append(int(ChannelProvenance.MISSING))
            elif self.config.phase_channels and voltage_basis == "line" and base in PHASE_CHANNELS[3:]:
                result.append(int(ChannelProvenance.DERIVED if line_ok else ChannelProvenance.MISSING))
            elif base in CHANNEL_ORDER:
                result.append(int(channels[CHANNEL_ORDER.index(base)]))
            elif base.startswith("I"):
                result.append(int(ChannelProvenance.DERIVED if current_ok else ChannelProvenance.MISSING))
            elif base == "U0" and voltage_basis == "line":
                result.append(int(ChannelProvenance.MISSING))
            else:
                result.append(int(ChannelProvenance.DERIVED if voltage_ok else ChannelProvenance.MISSING))
        return np.asarray(result, dtype=np.uint8)

    @staticmethod
    def _phasors_prefix(raw: np.ndarray, positions: np.ndarray, window: int, count: int) -> np.ndarray:
        """Скользящий ДПФ через накопленные суммы; без FFT каждого окна.

        float64/complex128 для накопления, затем тот же complex64-контракт.
        На каждой частоте хранится лишь (T,8), не (T,8,window). NaN исключает
        только соответствующий канал/окно. В обучении по умолчанию остаётся FFT.
        """
        out = np.full((len(positions), 8, count), np.nan + 1j * np.nan, dtype=np.complex64)
        eligible = (positions >= window - 1) & (positions < len(raw))
        ends = positions[eligible]
        if not len(ends):
            return out
        starts = ends - window + 1
        finite = np.isfinite(raw)
        counts = np.vstack((np.zeros((1, 8), dtype=np.int64), np.cumsum(finite, axis=0)))
        valid = counts[ends + 1] - counts[starts] == window
        safe = np.where(finite, raw, 0).astype(np.float64)
        samples = np.arange(len(raw), dtype=np.float64)
        for harmonic in range(1, min(count, window // 2) + 1):
            omega = 2 * np.pi * harmonic / window
            weighted = safe * np.exp(-1j * omega * samples)[:, None]
            prefix = np.vstack((np.zeros((1, 8), dtype=np.complex128), np.cumsum(weighted, axis=0)))
            unscaled = ((prefix[ends + 1] - prefix[starts]) * np.exp(1j * omega * starts)[:, None]).astype(np.complex64)
            value = 2 * (unscaled / window)  # Порядок округления как у FFT float32.
            out[eligible, :, harmonic - 1] = np.where(valid, value, np.nan + 1j*np.nan)
        return out

    @staticmethod
    def _phasors(raw: np.ndarray, positions: np.ndarray, window: int, count: int) -> np.ndarray:
        out = np.full((len(positions), 8, count), np.nan + 1j * np.nan, dtype=np.complex64)
        for row, end in enumerate(positions):
            start = int(end) - window + 1
            if start < 0 or end >= raw.shape[0]:
                continue
            segment = raw[start:int(end) + 1]
            spectrum = np.fft.fft(segment, axis=0) / window
            max_h = min(count, window // 2)
            out[row, :, :max_h] = (2.0 * spectrum[1:max_h + 1]).T
        return out

    def _block(self, phase: np.ndarray, voltage_basis: str, include_phase: bool,
               include_symmetric: bool) -> np.ndarray:
        symmetric = self._symmetric(phase, voltage_basis)
        complex_values = np.concatenate((phase, symmetric), axis=1) if include_phase and include_symmetric else phase if include_phase else symmetric
        voltage_reference = phase[:, 4]
        voltage_is_valid = np.isfinite(voltage_reference.real) & np.isfinite(voltage_reference.imag)
        reference = np.where(voltage_is_valid, voltage_reference, phase[:, 0])
        return self._polar(complex_values, reference)

    @staticmethod
    def _phase_block(phasors: np.ndarray, voltage_basis: str, provenance: np.ndarray) -> np.ndarray:
        """Шесть пофазных величин с общей угловой опорой для данного среза."""
        indices = (0, 1, 2, 4, 5, 6)
        values = phasors[:, indices]
        values[:, provenance[list(indices)] == ChannelProvenance.MISSING] = np.nan + 1j * np.nan
        if voltage_basis == "line":
            line = values[:, 3:]
            valid = np.isfinite(line)
            # При двух линейных напряжениях третье задаёт закон Кирхгофа.
            closed = np.where(valid, line, -np.where(valid, line, 0).sum(axis=1, keepdims=True))
            # UA+UB+UC=0 задаёт виртуальную нейтраль. U0 из линейных измерений недоступно.
            phase = (closed - np.roll(closed, 1, axis=1)) / 3
            phase[valid.sum(axis=1) < 2] = np.nan + 1j * np.nan
            values[:, 3:] = phase
        ordered = values[:, (3, 4, 5, 0, 1, 2)]
        reference = ordered[np.arange(len(ordered)), np.isfinite(ordered).argmax(axis=1)]
        return SpectralFeatureBuilder._polar(values, reference)

    @staticmethod
    def _polar(complex_values: np.ndarray, reference: np.ndarray) -> np.ndarray:
        angle = (np.angle(complex_values) - np.angle(reference)[:, None]) % (2 * np.pi)
        polar = np.empty((len(complex_values), complex_values.shape[1] * 2), dtype=np.float32)
        polar[:, 0::2] = np.abs(complex_values)
        polar[:, 1::2] = angle
        return polar

    @staticmethod
    def _symmetric(phase: np.ndarray, voltage_basis: str) -> np.ndarray:
        i1, i2, i0 = calculate_symmetrical_components(phase[:, 0], phase[:, 1], phase[:, 2])
        if voltage_basis == "phase":
            u1, u2, u0 = calculate_symmetrical_components(phase[:, 4], phase[:, 5], phase[:, 6])
        elif voltage_basis == "line":
            u1, u2 = calculate_symmetrical_components_from_line(
                phase[:, 4], phase[:, 5], phase[:, 6]
            )
            u0 = np.full(len(phase), np.nan + 1j * np.nan, dtype=np.complex64)
        else:
            u1 = u2 = u0 = np.full(len(phase), np.nan + 1j * np.nan, dtype=np.complex64)
        return np.stack((i1, i2, i0, u1, u2, u0), axis=1)
