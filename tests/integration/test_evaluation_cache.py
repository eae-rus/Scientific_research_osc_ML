"""No real splits, checkpoint, training runtime or external configuration required."""

import json
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from osc_tools.data_management.dataset_manager import DatasetManager
from osc_tools.features import feature_frame as features
from scripts.evaluation.evaluation_data import _get_test_data_cached


def inputs(root: Path) -> DatasetManager:
    dm = DatasetManager(str(root))
    n = np.arange(40)
    values = {key: np.zeros(40) for key in dm.ANALOG_COLS_RAW}
    values["IA"] = np.sin(n * 2 * np.pi / 32)
    values["IB"] = np.ones(40)
    values["IC"] = -values["IB"]
    for split, name in (("train", "H1_Bus 1"), ("test", "H2_Bus 1")):
        pl.DataFrame(
            {"file_name": [name] * 40, "sample": n, **values, "ML_1": n % 2}
        ).write_csv(root / f"{split}.csv")
    return dm


def test_audit_example_refuses_unsigned_csv(tmp_path: Path) -> None:
    dm = DatasetManager(str(tmp_path))
    for i, name in enumerate(("train", "test", "test_precomputed"), 1):
        (tmp_path / f"{name}.csv").write_text(
            f"file_name,sample\nH{i}_Bus 1,0\n", encoding="utf8"
        )
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    for operation in (
        lambda: dm.load_test_df(True),
        dm.create_precomputed_test_csv,
        lambda: _get_test_data_cached(str(tmp_path)),
        lambda: dm.create_precomputed_test_csv(force=True),
    ):
        with pytest.raises(ValueError, match="manifest"):
            operation()
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    old = DatasetManager(str(tmp_path), historical=True)
    assert old.load_test_df(True)["file_name"][0] == "H3_Bus 1"


@pytest.mark.parametrize("split", ["train", "test"])
@pytest.mark.parametrize(
    "change",
    ["source_key", "source_value", "output_key", "nominals", "formula", "options"],
)
def test_warm_evaluation_rechecks_bytes_and_parameters(
    tmp_path: Path, split: str, change: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    dm = inputs(tmp_path)

    def evaluate() -> tuple:
        return _get_test_data_cached(str(tmp_path), window_size=32, eval_split=split)

    first = evaluate()
    assert first[1] == list(range(9))
    assert evaluate() is first
    source = tmp_path / f"{split}.csv"
    output = tmp_path / f"{split}_precomputed.csv"
    manifest = output.with_suffix(".csv.manifest.json")
    if change in ("source_key", "output_key"):
        path = source if change == "source_key" else output
        path.write_bytes(path.read_bytes().replace(b"_Bus 1", b"_Bus 2", 1))
    elif change == "source_value":
        source.write_bytes(source.read_bytes().replace(b"0.0", b"1.0", 1))
    elif change == "nominals":
        (tmp_path / dm.NORM_COEF_CSV).write_text("name,norm\nH1,YES\n", encoding="utf8")
    elif change == "formula":
        monkeypatch.setattr(features, "FORMULA", "other")
    else:
        info = json.loads(manifest.read_text(encoding="utf8"))
        info["inputs"]["h1_only"] = True
        manifest.write_text(json.dumps(info), encoding="utf8")
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    with pytest.raises(ValueError, match="damaged|incompatible"):
        evaluate()
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}


def test_csv_parameters_and_row_identity(tmp_path: Path) -> None:
    dm = inputs(tmp_path)
    source = tmp_path / "test.csv"
    raw = pl.read_csv(source)
    raw.with_columns(pl.col("sample").cast(pl.String).str.pad_start(2, "0")).write_csv(
        source
    )
    with pytest.raises(ValueError, match="noncanonical sample"):
        dm.load_test_df(True)
    assert not (tmp_path / dm.PRECOMPUTED_TEST_CSV).exists()
    raw.write_csv(source)
    dm.create_precomputed_test_csv(num_harmonics=2)
    assert dm.load_test_df(True)["sample"].to_list() == list(range(40))
    with pytest.raises(ValueError, match="incompatible"):
        dm.create_precomputed_test_csv(num_harmonics=1)
    with pytest.raises(ValueError, match="incompatible"):
        dm.load_train_df(True, dm.PRECOMPUTED_TEST_CSV)


def test_zero_missing_and_historical_neutral(tmp_path: Path) -> None:
    dm = inputs(tmp_path)
    source = tmp_path / "test.csv"
    raw = pl.read_csv(source)
    measured = dm.load_test_df(True)
    old = DatasetManager(str(tmp_path), historical=True).load_test_df(True, "old.csv")
    assert measured["I0_mag"][31] == 0
    assert old["I0_mag"][31] == pytest.approx(0.15961587)
    raw.with_columns(pl.lit(None).alias("IN")).write_csv(source)
    missing = dm.load_test_df(True, "missing.csv")
    assert missing["I0_mag"][31] == pytest.approx(0.15961587)
    assert np.isnan(missing["IN_mag"][31]) and measured["IN_mag"][31] == 0
    raw.with_columns(
        pl.when(pl.col("sample") > 34).then(1.0).otherwise(0.0).alias("UA")
    ).write_csv(source)
    changed = dm.load_test_df(True, "future.csv")
    assert changed["IA_angle"][31] == measured["IA_angle"][31] == 0
    historical = DatasetManager(str(tmp_path), historical=True).load_test_df(
        True, "old_future.csv"
    )
    assert historical["IA_angle"][31] == pytest.approx(4.71009, abs=1e-5)


def test_indices_do_not_cross_files_or_stall() -> None:
    from osc_tools.ml.window_indices import create_indices

    table = pl.DataFrame({"file_name": ["a", "a", "b", "b", "b"]})
    assert create_indices(table, 1) == list(range(5))
    assert create_indices(table, 2) == [0, 2, 3]
    with pytest.raises(ValueError, match="stride"):
        create_indices(table, 2, stride=0)
    with pytest.raises(ValueError, match="noncontiguous"):
        create_indices(table[[0, 2, 1]], 2)


def test_historical_mode_never_relabels_verified_calculation(tmp_path: Path) -> None:
    dm = inputs(tmp_path)
    output = dm.create_precomputed_test_csv()
    before = output.read_bytes()
    with pytest.raises(ValueError, match="separate legacy"):
        _get_test_data_cached(str(tmp_path), historical=True)
    assert output.read_bytes() == before


def test_discontinuous_source_never_published(tmp_path: Path) -> None:
    dm = inputs(tmp_path)
    source = tmp_path / "test.csv"
    pl.read_csv(source).filter(pl.col("sample") != 15).write_csv(source)
    with pytest.raises(ValueError, match="nonconsecutive samples 14 -> 16"):
        _get_test_data_cached(str(tmp_path))
    assert not (tmp_path / dm.PRECOMPUTED_TEST_CSV).exists()


def test_input_changed_during_csv_calculation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dm = inputs(tmp_path)
    calculate = dm._calculate_csv

    def change(path: Path, harmonics: int, h1_only: bool) -> pl.DataFrame:
        frame = calculate(path, harmonics, h1_only)
        path.write_bytes(path.read_bytes().replace(b"H2_", b"H3_", 1))
        return frame

    monkeypatch.setattr(dm, "_calculate_csv", change)
    with pytest.raises(ValueError, match="inputs changed"):
        dm.load_test_df(True)
    assert not list(tmp_path.glob("*precomputed*"))


def test_empty_diff_current_is_not_normal(tmp_path: Path) -> None:
    dm = inputs(tmp_path)
    name = "H2_Diff current"
    blank = pl.DataFrame(
        {
            "file_name": [name] * 641,
            "sample": range(641),
            **{key: [None] * 641 for key in (*dm.ANALOG_COLS_RAW, "ML_1")},
        }
    )
    blank.write_csv(tmp_path / "test.csv")
    with pytest.raises(ValueError, match="Diff current: no measured analog"):
        dm.load_test_df(True)
    assert not (tmp_path / dm.PRECOMPUTED_TEST_CSV).exists()
    old = DatasetManager(str(tmp_path), historical=True).load_test_df(
        True, "historical.csv"
    )
    assert old["Target_Normal"].sum() == 641
