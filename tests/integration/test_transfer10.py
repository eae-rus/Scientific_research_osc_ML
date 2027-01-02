"""Synthetic cases from the 1B/2A review. No model, records or existing splits."""

from pathlib import Path

import polars as pl
import pytest

from osc_tools.data_management.dataset_manager import DatasetManager
from osc_tools.data_management.label_coverage import (
    EXCLUDED_2A,
    coverage,
    subtype_scores,
    summarize_files,
)
from osc_tools.data_management.source_splits import SplitLinks
from osc_tools.data_management.split_audit import audit_release


def test_grouped_targets(tmp_path: Path) -> None:
    dm = DatasetManager(str(tmp_path))
    rows = pl.DataFrame(
        {
            "file_name": [f"h{i}_Bus 1" for i in range(8) for _ in range(3)],
            "sample": [0, 1, 2] * 8,
            "ML_1": [None, 0, None] * 8,
            "ML_2": [None] * 24,
            "ML_2_4_2": [None, None, 1] * 8,
            "ML_3": [None] * 24,
        }
    )
    rows.write_csv(tmp_path / dm.MAIN_CSV)
    dm.ensure_train_test_split()
    dm.generate_cv_splits(2)
    assert dm.split_coverage()["ML_2_4_2"]["status"] == "excluded_2A"
    for fold in dm.load_cv_splits()["folds"]:
        train, test = dm.load_fold_data(fold["fold"])
        for frame in (train, test):
            assert frame["labels_present"][:3].to_list() == [0, 1, 1]
            assert frame["Target_ML_2"][:3].to_list() == [0, 0, 1]
        stats = fold["stats"]
        assert stats["unannotated"] == {"train": 4, "test": 4}
        assert stats["test_class_counts"]["ML2"] == 4
        assert stats["coverage"]["ML_2"]["missing"] == ["train", "test"]
        assert stats["coverage"]["ML_2_4_2"]["test"]["rows"] == 4
    old = DatasetManager(str(tmp_path), historical=True)
    old.generate_cv_splits(2, force=True)
    assert old.load_cv_splits()["folds"][0]["stats"]["test_class_counts"]["ML2"] == 0
    assert "labels_present" not in old.load_train_df().columns


def test_two_groups_lost_to_one_fold() -> None:
    info = summarize_files(
        pl.DataFrame(
            {
                "file_name": [f"h{i}_Bus 1" for i in range(5)],
                "ML_2": [1] * 5,
                "ML_2_5_1": [0, 0, 1, 1, 1],
                "ML_2_4": [0, 0, 1, 1, 0],
            }
        )
    )
    links = SplitLinks({"h2": "v", "h3": "v"}, {})
    report = coverage(info.head(2), info.tail(3), links)
    field = report["ML_2_5_1"]
    assert field["test"] == {"rows": 3, "sources": 3, "groups": 2}
    assert field["status"] == "no_train"
    assert field["positive_groups"] == 2
    assert report["ML_2_4"]["missing"] == ["train"]
    assert report["ML_2_4"]["status"] == "excluded_2A"
    assert report["ML_2"]["status"] == "both"


def test_2a_is_named_and_does_not_zero_missing_scores() -> None:
    excluded = ["ML_3_5", "ML_3_4_2", "ML_2_4", "ML_2_4_2", "ML_3_3_2"]
    assert set(excluded) == EXCLUDED_2A
    names = [*excluded, "ML_2", "ML_2_5_1"]
    result = subtype_scores(names, [1] * 5 + [0, 0.5])
    assert result["macro_f1"] == 0.25
    assert result["per_field"]["ML_2"] == 0
    assert result["per_field"]["ML_2_4"] is None
    assert subtype_scores(excluded, [0] * 5)["macro_f1"] is None
    assert subtype_scores(["Target_ML_2"], [0.75])["macro_f1"] == 0.75


@pytest.mark.parametrize("other", [("UAB BB", "UBC BB"), ("UA CL", "UB CL", "UC CL")])
def test_missing_phases_with_alternatives(
    tmp_path: Path, other: tuple[str, ...]
) -> None:
    dm = DatasetManager(str(tmp_path))
    frame = pl.DataFrame(
        {
            "sample": range(40),
            "file_name": ["h_Bus 1"] * 40,
            "ML_2": [None, 0] * 20,
            **{k: [1] * 40 for k in ("IA", "IB", "IC", "IN", *other)},
            **{f"U{k} BB": [None] * 40 for k in "ABCN"},
        }
    )
    source = tmp_path / dm.TEST_CSV
    frame.write_csv(source)
    (tmp_path / dm.NORM_COEF_CSV).write_text(
        "name,norm,1Ip_base,1Iz_base,1Ub_base,1Uc_base\nh,YES,1,1,100,50\n", encoding="utf8"
    )
    if "UA CL" in other:
        assert dm.load_test_df(True, "cl.csv")["UA"][0] == pytest.approx(1 / 150)
    else:
        with pytest.raises(ValueError, match=f"missing voltage inputs.*UA BB.*{other[0]}"):
            dm.load_test_df(True)
        assert not (tmp_path / dm.PRECOMPUTED_TEST_CSV).exists()
    old = DatasetManager(str(tmp_path), historical=True)
    assert old._calculate_csv(source, 1, False)["UA"].sum() == 0
    frame.with_columns(pl.lit(0).alias("UA BB")).write_csv(source)
    if "UA CL" in other:
        with pytest.raises(ValueError, match="both BB and CL"):
            dm.load_test_df(True)
        dm = DatasetManager(str(tmp_path), voltage_sources={"h_Bus 1": "BB"})
    result = dm.load_test_df(True)
    assert result["UA"][0] == 0 and result["UB"].is_nan().all()
    assert result["labels_present"].to_list() == [0, 1] * 20
    if "UA CL" in other:
        alternate = DatasetManager(str(tmp_path), voltage_sources={"h_Bus 1": "CL"})
        with pytest.raises(ValueError, match="incompatible"):
            alternate.load_test_df(True)


def test_cache_train_overlap_even_when_payload_equal(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {
            "file_name": ["h_Bus 1", "h_Bus 1", "h_Bus 1_event N1"],
            "sample": ["01", "1", "1"],
            "IA": [1] * 3,
            "ML_2": [0] * 3,
        }
    )
    source = tmp_path / "main.csv"
    frame.write_csv(source)
    paths = {side: tmp_path / f"{side}.csv" for side in ("train", "test")}
    frame.head(1).write_csv(paths["train"])
    frame.tail(2).write_csv(paths["test"])
    cache = tmp_path / "cache.csv"
    pl.concat([frame.head(1), frame.head(1), frame.tail(1)]).write_csv(cache)
    result = audit_release(source, paths, caches={"test": cache})
    assert result["caches"]["test"]["common_by_part"] == {"train": 1, "test": 1}


def test_full_metrics_apply_2a_by_target_name() -> None:
    torch = pytest.importorskip("torch")
    from scripts.evaluation._core.full_evaluation import evaluate_model_full

    targets = torch.tensor([[1, 1], [0, 0]], dtype=torch.float32)
    logits = torch.tensor([[-4, 4], [4, -4]], dtype=torch.float32)
    ds = torch.utils.data.TensorDataset(logits, targets)
    ds.target_columns = ["ML_2_4_2", "ML_2"]
    args = torch.nn.Identity(), torch.utils.data.DataLoader(ds), torch.device("cpu")
    result = evaluate_model_full(*args)
    assert result["f1"] == result["roc_auc"] == 1
    assert result["per_class_f1"] == [None, 1]
    assert result["per_class_support"] == [1, 1]
    assert result["subtypes_2A"]["mask"] == {"ML_2_4_2": False, "ML_2": True}
    assert evaluate_model_full(*args, historical=True)["f1"] == 0.5
    ds.target_columns = ["Target_ML_1", "Target_ML_2"]
    assert evaluate_model_full(*args)["f1"] == 0.5


def test_summary_cannot_mix_macro_policies() -> None:
    pytest.importorskip("torch")
    import pandas as pd

    from scripts.evaluation._core.cache_and_data import needs_full_eval_recalc

    row = pd.Series({"Full Best ROC-AUC": 0.9, "Full Best F1": 0.8})
    assert needs_full_eval_recalc(row, subtype_policy="2A")
    assert not needs_full_eval_recalc(row, subtype_policy="historical")
    row["Full Subtype Policy"] = "2A"
    assert not needs_full_eval_recalc(row, subtype_policy="2A")
    assert needs_full_eval_recalc(row, subtype_policy="historical")
