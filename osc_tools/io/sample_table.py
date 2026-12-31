"""Shared row and binary label checks. No dependencies on cache or feature code."""

import numpy as np
import polars as pl


def numeric_samples(frame: pl.DataFrame) -> pl.DataFrame:
    """Accept only row keys that survive an exact text → Int64 → text round trip."""
    text = frame["sample"]
    if text.dtype.is_integer():
        numbers = text.cast(pl.Int64, strict=False)
        if numbers.null_count():
            raise ValueError("noncanonical sample: expected Int64 values")
        return frame.with_columns(numbers)
    if text.dtype != pl.String:
        raise ValueError("noncanonical sample: expected text or integer")
    numbers = text.cast(pl.Int64, strict=False)
    if numbers.null_count() or not numbers.cast(pl.String).equals(text):
        raise ValueError("noncanonical sample: expected exact Int64 text")
    return frame.with_columns(numbers)


def check_sample_step(group: pl.DataFrame) -> None:
    samples = group["sample"].to_numpy()
    # Один file_name задаёт одно непрерывное окно. Не склеиваем разрывы
    # и не сортируем исходные строки без подтверждённой временной сетки.
    bad = (samples[1:] <= samples[:-1]) | (np.diff(samples) != 1)
    if bad.any():
        i = int(bad.argmax())
        raise ValueError(f"nonconsecutive samples {samples[i]} -> {samples[i + 1]}")


def classify_label(values: pl.Series) -> pl.Series:
    # Служебные пропуски при чтении DatasetManager не означают отрицательную метку.
    if values.dtype == pl.Boolean:
        return values.cast(pl.Int8).fill_null(-1)
    stripped = values.cast(pl.String).str.strip_chars()
    missing = values.is_null() | stripped.str.to_lowercase().is_in(
        ["", "na", "nan", "null"]
    )
    numbers = stripped.cast(pl.Float64, strict=False)
    valid = numbers.is_in([0.0, 1.0]).fill_null(False)
    return (
        numbers.cast(pl.Int8, strict=False)
        .zip_with(valid, pl.Series([-2], dtype=pl.Int8))
        .set(missing, -1)
    )
