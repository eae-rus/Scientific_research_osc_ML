"""Shared feature calculations for historical and validated input groups."""

from collections.abc import Iterable

import numpy as np
import polars as pl

from osc_tools.ml.labels import get_target_columns

from .phasor import (
    calculate_power,
    calculate_symmetrical_components,
    sliding_window_fft,
)
from .polar import calculate_polar_features

FORMULA = "trailing-window-1-pq64"
FFT_WINDOW = 32
SAMPLING_RATE = 1600
RAW_CHANNELS = ("IA", "IB", "IC", "IN", "UA", "UB", "UC", "UN")
SYMMETRIC_CHANNELS = ("I1", "I2", "I0", "U1", "U2", "U0")
CLARKE_CHANNELS = ("I_alpha", "I_beta", "I_zero", "U_alpha", "U_beta", "U_zero")


def harmonic_suffix(index: int) -> str:
    return "" if index == 1 else f"_h{index}"


def feature_columns(mode: str, harmonics: int) -> list[str]:
    """Порядок каналов в CSV, затем гармоник от первой до harmonics."""
    if mode == "raw":
        return list(RAW_CHANNELS)
    if mode == "alpha_beta":
        return list(CLARKE_CHANNELS)
    if mode == "power":
        return [f"{part}_{ch}" for ch in RAW_CHANNELS[:4] for part in ("P", "Q")]
    if mode in ("symmetric", "symmetric_polar"):
        channels = SYMMETRIC_CHANNELS
    elif mode in ("phase_complex", "phase_polar", "phase_polar_h1_angle"):
        channels = RAW_CHANNELS
    else:
        raise ValueError(f"Неизвестный feature_mode: {mode}")
    parts = ("mag", "angle") if "polar" in mode else ("re", "im")
    return [
        f"{ch}{harmonic_suffix(h)}_{part}"
        for ch in channels
        for h in range(1, max(1, int(harmonics)) + 1)
        for part in parts
        if not (mode == "phase_polar_h1_angle" and h > 1 and part == "angle")
    ]


def feature_frame(
    groups: Iterable[tuple[pl.DataFrame, np.ndarray, np.ndarray]],
    ml_cols: list[str],
    num_harmonics: int,
    phase_polar_h1_angle_only: bool,
    window: int = FFT_WINDOW,
    *,
    historical: bool = False,
) -> pl.DataFrame:
    """Признаки для групп (отсчёты × 8) в порядке IA…IN, UA…UN.

    Значения и маску отсутствующих каналов задаёт вызывающий режим.
    Окно window в отсчётах, шаг 1. Углы в радианах. Между группами окна не переносятся.
    Отсутствие задаёт маска группы. При наличии нейтрали её нулевое
    измерение тоже значимо. Опора первой гармоники выбирается в конце
    каждого окна. historical воспроизводит выбор по всей записи.
    """
    target_cols = get_target_columns("base")
    polar_mode = "phase_polar_h1_angle" if phase_polar_h1_angle_only else "phase_polar"
    phase_polar_names = feature_columns(polar_mode, num_harmonics)
    phase_complex_names = feature_columns("phase_complex", num_harmonics)
    symmetric_rect_names = feature_columns("symmetric", num_harmonics)
    symmetric_polar_names = feature_columns("symmetric_polar", num_harmonics)
    power_names = feature_columns("power", num_harmonics)
    alpha_beta_names = CLARKE_CHANNELS

    frames = []
    for file_data, raw_values, missing_ch in groups:
        i_phases_missing = np.any(missing_ch[:3])  # IA, IB, IC
        u_phases_missing = np.any(missing_ch[4:7])  # UA, UB, UC

        # Вычисляем фазоры для всех 8 каналов (несколько гармоник)
        phasors: list[np.ndarray] = []
        for i in range(8):
            p = sliding_window_fft(raw_values[:, i], window, num_harmonics)
            p = np.nan_to_num(p, nan=0.0, posinf=0.0, neginf=0.0).astype(np.complex64)
            phasors.append(p)

        # Phase Polar: magnitude и относительный angle (опора UA/IA на 1-й гармонике)
        complex_features = np.stack(phasors, axis=1)  # (Time, 8, H)
        time_steps = complex_features.shape[0]
        complex_features_flat = complex_features.reshape(time_steps, 8 * num_harmonics)

        ua_phasor = phasors[4][:, 0]
        ia_phasor = phasors[0][:, 0]
        if historical:
            ref_phasor = (
                ua_phasor
                if np.nanmean(np.abs(ua_phasor)) > 1e-4
                else ia_phasor
                if np.nanmean(np.abs(ia_phasor)) > 1e-4
                else None
            )
        else:
            # При малом модуле угол неустойчив. Если обе опоры слабы,
            # оставляем абсолютные углы (единичный фазор с углом 0).
            ref_phasor = np.where(
                (not missing_ch[4]) & (np.abs(ua_phasor) > 1e-4),
                ua_phasor,
                np.where(
                    (not missing_ch[0]) & (np.abs(ia_phasor) > 1e-4), ia_phasor, 1 + 0j
                ),
            )

        phase_polar = calculate_polar_features(complex_features_flat, ref_phasor)
        phase_polar = np.nan_to_num(phase_polar, nan=0.0, posinf=0.0, neginf=0.0)

        # Маркируем отсутствующие каналы в phase_polar значением NaN
        _H = num_harmonics
        for _ch in range(8):
            if missing_ch[_ch]:
                phase_polar[:, _ch * 2 * _H : (_ch + 1) * 2 * _H] = np.nan

        if phase_polar_h1_angle_only:
            phase_polar_reduced_list: list[np.ndarray] = []
            for sig_idx in range(8):
                for harm_idx in range(num_harmonics):
                    flat_idx = sig_idx * num_harmonics + harm_idx
                    mag_col = 2 * flat_idx
                    angle_col = mag_col + 1
                    phase_polar_reduced_list.append(phase_polar[:, mag_col])
                    if harm_idx == 0:
                        phase_polar_reduced_list.append(phase_polar[:, angle_col])
            phase_polar = np.stack(phase_polar_reduced_list, axis=1)

        # Phase Complex: Re/Im для каждого канала и гармоники
        phase_complex_list = []
        for i in range(8):
            for h in range(num_harmonics):
                phase_complex_list.append(phasors[i][:, h].real)
                phase_complex_list.append(phasors[i][:, h].imag)
        phase_complex = np.stack(phase_complex_list, axis=1).astype(np.float32)
        phase_complex = np.nan_to_num(phase_complex, nan=0.0, posinf=0.0, neginf=0.0)

        # Маркируем отсутствующие каналы в phase_complex
        for _ch in range(8):
            if missing_ch[_ch]:
                phase_complex[:, _ch * 2 * _H : (_ch + 1) * 2 * _H] = np.nan

        # Symmetric Components (комплексные значения)
        i1, i2, i0 = calculate_symmetrical_components(
            phasors[0], phasors[1], phasors[2]
        )
        if not (np.allclose(raw_values[:, 3], 0) if historical else missing_ch[3]):
            i0 = phasors[3] / 3

        u1, u2, u0 = calculate_symmetrical_components(
            phasors[4], phasors[5], phasors[6]
        )
        if not (np.allclose(raw_values[:, 7], 0) if historical else missing_ch[7]):
            u0 = phasors[7] / 3

        components = [i1, i2, i0, u1, u2, u0]

        # Symmetric Rect (Re/Im)
        symmetric_rect_list = []
        for comp in components:
            for h in range(num_harmonics):
                symmetric_rect_list.append(comp[:, h].real)
                symmetric_rect_list.append(comp[:, h].imag)
        symmetric_rect = np.stack(symmetric_rect_list, axis=1).astype(np.float32)
        symmetric_rect = np.nan_to_num(symmetric_rect, nan=0.0, posinf=0.0, neginf=0.0)

        # Symmetric Polar (Mag/Angle)
        symmetric_complex = np.stack(components, axis=1)  # (Time, 6, H)
        symmetric_complex_flat = symmetric_complex.reshape(
            time_steps, 6 * num_harmonics
        )
        symmetric_polar = calculate_polar_features(symmetric_complex_flat, ref_phasor)
        symmetric_polar = np.nan_to_num(
            symmetric_polar, nan=0.0, posinf=0.0, neginf=0.0
        )

        # При неполных фазах доступны только непосредственно измеренные IN/3 и UN/3.
        for offset, incomplete, neutral in (
            (0, i_phases_missing, 3), (3, u_phases_missing, 7)
        ):
            if incomplete:
                count = 3 if historical or missing_ch[neutral] else 2
                cols = slice(offset * 2 * _H, (offset + count) * 2 * _H)
                symmetric_rect[:, cols] = np.nan
                symmetric_polar[:, cols] = np.nan

        # Power (P/Q) для пар IA/UA, IB/UB, IC/UC, IN/UN
        power_features = []
        for i_idx, u_idx in zip(range(4), range(4, 8)):
            i_phasor = phasors[i_idx][:, 0]
            u_phasor = phasors[u_idx][:, 0]
            if not historical:
                # Произведения Float32 точны в Float64. При U = I мнимая часть
                # должна быть нулём независимо от векторизации умножения.
                i_phasor = i_phasor.astype(np.complex128)
                u_phasor = u_phasor.astype(np.complex128)
            _, p_act, q_react = calculate_power(u_phasor, i_phasor)
            power_features.append(np.stack([p_act, q_react], axis=1))
        power_data = np.concatenate(power_features, axis=1).astype(np.float32)
        power_data = np.nan_to_num(power_data, nan=0.0, posinf=0.0, neginf=0.0)

        # Маркируем мощности для отсутствующих каналов
        for _pair, (_i, _u) in enumerate(zip(range(4), range(4, 8))):
            if missing_ch[_i] or missing_ch[_u]:
                power_data[:, _pair * 2 : _pair * 2 + 2] = np.nan

        # Alpha-Beta (для токов и напряжений)
        a_i, b_i, c_i = raw_values[:, 0], raw_values[:, 1], raw_values[:, 2]
        i_alpha = (2 / 3) * (a_i - 0.5 * b_i - 0.5 * c_i)
        i_beta = (2 / 3) * (np.sqrt(3) / 2 * (b_i - c_i))
        i_zero = (1 / 3) * (a_i + b_i + c_i)

        a_u, b_u, c_u = raw_values[:, 4], raw_values[:, 5], raw_values[:, 6]
        u_alpha = (2 / 3) * (a_u - 0.5 * b_u - 0.5 * c_u)
        u_beta = (2 / 3) * (np.sqrt(3) / 2 * (b_u - c_u))
        u_zero = (1 / 3) * (a_u + b_u + c_u)

        alpha_beta = np.stack(
            [i_alpha, i_beta, i_zero, u_alpha, u_beta, u_zero], axis=1
        ).astype(np.float32)
        alpha_beta = np.nan_to_num(alpha_beta, nan=0.0, posinf=0.0, neginf=0.0)

        # Маркируем alpha-beta для отсутствующих фаз
        if i_phases_missing:
            alpha_beta[:, :3] = np.nan
        if u_phases_missing:
            alpha_beta[:, 3:] = np.nan

        # Технические нули нужны только для БПФ. В CSV сохраняем маску через NaN.
        if not historical and missing_ch.any():
            raw_values = raw_values.copy()
            raw_values[:, missing_ch] = np.nan

        # Извлекаем метки
        labels = file_data.select(target_cols + ml_cols).to_numpy()

        # Извлекаем метаданные
        samples = file_data["sample"].to_numpy()
        file_names = file_data["file_name"].to_list()

        # Столбцы сохраняют прежний порядок и типы без словаря на каждый отсчёт.
        columns = {
            "sample": pl.Series(samples).cast(pl.Int64),
            "file_name": file_names,
        }
        for names, matrix in (
            (RAW_CHANNELS, raw_values),
            (phase_polar_names, phase_polar),
            (symmetric_rect_names, symmetric_rect),
            (symmetric_polar_names, symmetric_polar),
            (phase_complex_names, phase_complex),
            (power_names, power_data),
            (alpha_beta_names, alpha_beta),
        ):
            for name, values in zip(names, matrix.T, strict=True):
                columns[name] = values.astype(np.float64, copy=False)
        for name, values in zip(target_cols + ml_cols, labels.T, strict=True):
            columns[name] = values.astype(np.int64, copy=False)
        frames.append(pl.DataFrame(columns))

    return pl.concat(frames) if frames else pl.DataFrame()
