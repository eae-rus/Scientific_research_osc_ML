"""Validate split and calculation before looking up in-memory evaluation indices."""

import polars as pl

from osc_tools.data_management.dataset_manager import DatasetManager
from osc_tools.ml.labels import get_target_columns, prepare_labels_for_experiment
from osc_tools.ml.window_indices import create_indices

EvaluationData = tuple[pl.DataFrame, list[int], list[str]]
_test_data_cache: dict[tuple, EvaluationData] = {}


def _get_test_data_cached(
    data_dir: str,
    window_size: int = 320,
    eval_stride: int = 1,
    norm_coef_path: str | None = None,
    target_level: str = "base",
    eval_split: str = "test",
    *,
    historical: bool = False,
    min_harmonics: int = 1,
    voltage_sources: dict[str, str] | None = None,
) -> EvaluationData:
    """Validate the CSV even on a warm hit, before loading a model."""
    split = str(eval_split or "test").strip().lower()
    manager = DatasetManager(
        data_dir, norm_coef_path=norm_coef_path, historical=historical,
        voltage_sources=voltage_sources,
    )
    # Full evaluation uses the complete nine-harmonic profile, from which a model
    # selects its input columns. Reduced phase angle tables are not equivalent.
    if not historical and not 1 <= min_harmonics <= 9:
        raise ValueError("model requires an unsupported number of harmonics")
    with manager.open_precomputed(split, harmonics=9, h1_only=False) as (
        path,
        digest,
        load,
    ):
        key = (
            path.resolve(),
            digest,
            historical,
            split,
            window_size,
            eval_stride,
            target_level,
        )
        if key not in _test_data_cache:
            frame = load().with_row_index("row_nr")
            frame = prepare_labels_for_experiment(frame, target_level)
            targets = get_target_columns(target_level, frame)
            indices = create_indices(
                frame, window_size=window_size, mode="val", stride=eval_stride
            )
            _test_data_cache[key] = (frame, indices, targets)
        return _test_data_cache[key]
