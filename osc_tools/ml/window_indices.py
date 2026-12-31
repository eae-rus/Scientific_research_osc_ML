"""Sliding windows for precomputed CSV groups without a dependency on Torch."""

import polars as pl


def create_indices(
    df: pl.DataFrame,
    window_size: int,
    mode: str = "val",
    stride: int | None = None,
    min_length: int | None = None,
) -> list[int]:
    """Return start rows in samples for contiguous file groups, including the last full window."""
    if "file_name" not in df.columns:
        raise ValueError("DataFrame должен содержать колонку 'file_name'")
    if stride is None:
        stride = max(1, window_size // 2)
    if window_size < 1 or stride < 1:
        raise ValueError("expected positive window and stride")
    if "row_nr" not in df.columns:
        df = df.with_row_index("row_nr")
    stats = (
        df.group_by("file_name")
        .agg(
            pl.col("row_nr").min().alias("start"),
            pl.col("row_nr").max().alias("end"),
            pl.len().alias("length"),
        )
        .sort("start")
    )
    indices = []
    for _, start, end, length in stats.iter_rows():
        if end - start + 1 != length:
            raise ValueError("noncontiguous precomputed group")
        if length >= (min_length if min_length is not None else window_size):
            indices.extend(range(start, end - window_size + 2, stride))
    return indices
