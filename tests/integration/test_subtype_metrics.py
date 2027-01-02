"""Decision 3A on synthetic multilabel outputs, without model or split files."""

import json
from pathlib import Path

import numpy as np
import pytest

from osc_tools.data_management.label_coverage import (
    EXCLUDED_2A,
    SUBTYPE_POLICY,
    subtype_metrics,
)


def evaluate(
    names: list[str], y: np.ndarray, pred: np.ndarray, historical: bool = False
) -> dict:
    torch = pytest.importorskip("torch")
    from scripts.evaluation._core.full_evaluation import evaluate_model_full

    ds = torch.utils.data.TensorDataset(
        torch.tensor(pred * 8 - 4, dtype=torch.float32),
        torch.tensor(y, dtype=torch.float32),
    )
    ds.target_columns = names
    return evaluate_model_full(
        torch.nn.Identity(),
        torch.utils.data.DataLoader(ds, batch_size=2),
        torch.device("cpu"),
        historical=historical,
    )


@pytest.mark.parametrize(
    "fold,n",
    list(enumerate([20, 17, 21, 18, 21, 21])),
    ids=["main", "cv1", "cv2", "cv3", "cv4", "cv5"],
)
def test_seven_scenarios(fold: int, n: int) -> None:
    names = [f"ML_1_{i}" for i in range(26)] + sorted(EXCLUDED_2A)
    names[:26] = names[fold:26] + names[:fold]
    if fold == 3:
        names[0] = "ML_2_1"  # no_train does not remove a positive test field.
    y = np.zeros((3 + fold, len(names)), dtype=int)
    y[0, :n] = 1
    one = y.copy()
    one[0, n] = 1
    all_empty = y.copy()
    all_empty[0, n:26] = 1
    excluded = y.copy()
    excluded[0, 26] = 1
    for cols, pred, count, expected, fp in [
        (slice(None), y, n, 1, 0),
        (slice(None), one, n + 1, n / (n + 1), 1),
        (slice(None), all_empty, 26, n / 26, 26 - n),
        (slice(None), excluded, n, 1, 1),
        (slice(None), np.zeros_like(y), n, 0, 0),
        (slice(n, 26), y, 0, None, 0),
        (slice(26, None), y, 0, None, 0),
    ]:
        metrics = evaluate(names[cols], y[:, cols], pred[:, cols])
        report = metrics["subtypes"]
        assert report["policy"] == SUBTYPE_POLICY
        assert report["denominator"] == len(report["included"]) == count
        assert metrics["f1"] == expected
        assert sum(item["fp"] for item in report["fields"].values()) == fp
        assert metrics["per_class_support"] == y[:, cols].sum(axis=0).tolist()
        assert metrics["roc_auc"] == (None if not count else 1 if pred.any() else 0.5)


def test_three_outputs_and_historical_replay() -> None:
    names = ["ML_2_1", "ML_3_1", "ML_2_4"]
    y = np.array([[1, 0, 1], [0, 0, 0]])
    exact = evaluate(names, y, y)
    assert exact["f1"] == exact["roc_auc"] == 1
    assert exact["subtypes_2A"]["macro_f1"] == 0.5
    assert exact["per_class_roc_auc"] == [1, None, None]
    assert exact["per_class_f1"] == [1, None, None]
    fields = exact["subtypes"]["fields"]
    assert fields[names[1]]["excluded"] == "empty_3A"
    assert fields[names[2]]["excluded"] == "excluded_2A"
    assert evaluate(names, y, y, historical=True)["f1"] == pytest.approx(2 / 3)
    assert evaluate(["Target_ML_1", "Target_ML_2", "Target_ML_3"], y, y)[
        "f1"
    ] == pytest.approx(2 / 3)
    pred = y.copy()
    pred[1, 1:] = 1
    result = evaluate(names, y, pred)
    assert result["f1"] == 0.5
    assert result["per_class_f1"] == [1, 0, None]
    assert result["per_class_roc_auc"] == [1, None, None]
    assert result["subtypes"]["fields"][names[1]]["fp"] == 1
    assert result["subtypes"]["fields"][names[2]]["fp"] == 1


@pytest.mark.parametrize("value", [0, 1])
def test_csv_reuse_empty_or_zero(tmp_path: Path, value: int) -> None:
    pytest.importorskip("torch")
    import pandas as pd

    from scripts.evaluation._core.cache_and_data import (
        load_existing_summary,
        needs_full_eval_recalc,
        subtype_summary,
    )
    from scripts.evaluation._core.predictions import add_best_final_selection_columns

    name = "ML_2_1"
    y = np.array([[value], [0]])
    report = subtype_metrics([name], y, np.zeros_like(y))
    coverage = {
        name: {"train": {"rows": 0}, "test": {"rows": value}, "status": "no_train"}
    }
    row = subtype_summary(
        {"full_best_subtypes": report, "full_final_subtypes": report}, coverage
    )
    row["Full Best ROC-AUC"] = None if not value else 0.5
    path = tmp_path / "summary.csv"
    add_best_final_selection_columns(pd.DataFrame([row])).to_csv(path, index=False)
    stored = load_existing_summary(path).iloc[0]
    assert json.loads(stored["Full Subtype Coverage"]) == coverage
    assert json.loads(stored["Full Best Subtypes"])[name]["fn"] == value
    assert stored["Full Best F1 Denominator"] == value
    if value:
        assert stored["Selected Test F1"] == stored["Full Best F1"] == 0
    else:
        assert pd.isna(stored["Selected Test F1"]) and pd.isna(stored["Full Best F1"])
    assert not needs_full_eval_recalc(stored, subtype_policy=SUBTYPE_POLICY)
    for other in ("2A", "historical"):
        assert needs_full_eval_recalc(stored, subtype_policy=other)
        old = stored.copy()
        old["Full Subtype Policy"] = other
        assert needs_full_eval_recalc(old, subtype_policy=SUBTYPE_POLICY)
    changed = stored.copy()
    fields = json.loads(changed["Full Best Subtypes"])
    fields[name]["fn"] += 1
    changed["Full Best Subtypes"] = json.dumps(fields)
    assert needs_full_eval_recalc(changed, subtype_policy=SUBTYPE_POLICY)
    stored["Full Best F1 Denominator"] = 9
    assert needs_full_eval_recalc(stored, subtype_policy=SUBTYPE_POLICY)


def test_summary_tracks_actual_inputs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    torch = pytest.importorskip("torch")
    monkeypatch.setenv("MPLCONFIGDIR", str(tmp_path / "mpl"))
    pytest.importorskip("seaborn")
    import pandas as pd
    import polars as pl

    import scripts.evaluation.aggregate_reports as reports
    from osc_tools.data_management.dataset_manager import DatasetManager
    from osc_tools.ml.models import SimpleMLP

    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    root = tmp_path / "runs"
    exp = root / "none_sampl"
    exp.mkdir(parents=True)
    params = {"input_size": 256, "hidden_sizes": [], "output_size": 3}
    config = {
        "data": {"target_level": "full", "window_size": 32, "features": "raw"},
        "model": {"name": "SimpleMLP", "params": params},
    }
    (exp / "metrics.jsonl").write_text('{"epoch":1,"val_f1":0.3}')
    (exp / "config.json").write_text(json.dumps(config))
    model = SimpleMLP(**params)
    with torch.no_grad():
        model.net[0].weight.zero_()
        model.net[0].bias.copy_(torch.tensor([4.0, -4.0, -4.0]))
    for tag in ("best", "final"):
        torch.save(model.state_dict(), exp / f"{tag}_model.pt")
    for side in ("train", "test"):
        frame = pl.DataFrame(
            {
                "file_name": [f"{side}_Bus 1"] * 40,
                "sample": range(40),
                **{c: [1.0] * 40 for c in DatasetManager.ANALOG_COLS_RAW},
                "ML_2_1": [int(side == "test")] * 40,
                "ML_3_1": [0] * 40,
                "ML_2_4": [1] * 40,
            }
        )
        frame.write_csv(tmp_path / f"{side}.csv")
    out = tmp_path / "out"
    source_dir = tmp_path

    def run() -> pd.Series:
        reports.aggregate_reports(
            str(root), str(out), full_eval=True, data_dir=str(source_dir)
        )
        return pd.read_csv(out / "summary_report.csv").iloc[0]

    row = run()
    assert row["Full Eval Samples"] == 9
    assert row["Full Best F1"] == row["Full Final F1"] == 1
    with torch.no_grad():
        model.net[0].bias[1] = 4.0
    torch.save(model.state_dict(), exp / "best_model.pt")
    updated = run()
    assert updated["Full Best F1"] == 0.5
    assert updated["Full Final F1"] == 1
    assert updated["Selected Weights"] == "Final"
    assert json.loads(updated["Full Best Subtypes"])["ML_3_1"]["fp"] == 9

    from scripts.evaluation._core.predictions import (
        _normalize_prediction_columns,
        load_best_final_predictions,
        select_best_final_by_test_f1,
    )

    files = load_best_final_predictions(exp)
    assert files["best"]["y_pred"].equals(files["final"]["y_pred"])
    assert files["best"]["y_pred_ML_3_1"].sum() == 9
    assert files["final"]["y_pred_ML_3_1"].sum() == 0
    picked = select_best_final_by_test_f1(files["best"], files["final"])
    assert (picked["best_f1"], picked["final_f1"], picked["selected_version"]) == (
        0.5,
        1,
        "Final",
    )
    with pytest.raises(ValueError, match="inconsistent named"):
        _normalize_prediction_columns(files["best"].drop(columns="y_pred_ML_2_1"))
    with pytest.raises(ValueError, match="incompatible prediction profiles"):
        select_best_final_by_test_f1(
            files["best"], files["final"][["y_true", "y_pred"]]
        )
    with pytest.raises(ValueError, match="different subtype targets"):
        select_best_final_by_test_f1(
            files["best"], files["final"].assign(y_true_ML_2_1=0)
        )
    assert updated["Full Eval Inputs"] != row["Full Eval Inputs"]
    assert (
        json.loads(updated["Full Subtype Coverage"])["ML_2_1"]["status"] == "no_train"
    )
    # The other side affects the coverage in the same report, even with identical test logits.
    frame.with_columns(pl.lit("train_Bus 1").alias("file_name")).write_csv(
        tmp_path / "train.csv"
    )
    paired = run()
    assert json.loads(paired["Full Subtype Coverage"])["ML_2_1"]["status"] == "both"
    assert paired["Full Best F1"] == 0.5
    config["data"]["window_size"] = 31
    config["model"]["params"]["input_size"] = 248
    (exp / "config.json").write_text(json.dumps(config))
    model = SimpleMLP(**params)
    with torch.no_grad():
        model.net[0].weight.zero_()
        model.net[0].bias.fill_(-4.0)
    for tag in ("best", "final"):
        torch.save(model.state_dict(), exp / f"{tag}_model.pt")
    missed = run()
    assert missed["Full Eval Samples"] == 10
    assert missed["Full Best F1"] == 0
    assert missed["Full Best F1 Denominator"] == 1
    # A stale summary must not bypass precompute verification.
    summary = out / "summary_report.csv"
    previous = summary.read_bytes()
    frame.with_columns(pl.lit(0).alias("ML_2_1")).write_csv(tmp_path / "test.csv")
    with pytest.raises(
        reports.EvaluationInputError, match="incompatible feature cache inputs"
    ):
        run()
    assert summary.read_bytes() == previous

    # Empty denominator with genuine model outputs and a separate valid cache.
    data = tmp_path / "empty"
    data.mkdir()
    for side in ("test", "train"):
        frame.with_columns(
            pl.lit(0).alias("ML_2_1"), pl.lit(f"{side}_Bus 1").alias("file_name")
        ).write_csv(data / f"{side}.csv")
    source_dir = data
    empty = run()
    assert pd.isna(empty["Full Best F1"]) and pd.isna(empty["Selected Test F1"])
    assert pd.isna(empty["Full F1 ML_2_4 (Best)"])
    assert empty["Full Best F1 Denominator"] == 0
    files = load_best_final_predictions(exp)
    assert (
        select_best_final_by_test_f1(files["best"], files["final"])["selected_version"]
        == "N/A"
    )

    def unexpected(*args: object, **kwargs: object) -> None:
        pytest.fail("unchanged summary was recalculated")

    monkeypatch.setattr(reports, "evaluate_full_test_dataset", unexpected)
    repeated = run()
    assert pd.isna(repeated["Full Best F1"])
    mixed = pd.DataFrame([empty, repeated]).assign(
        Fold=[1, 2], **{"Full Subtype Policy": [SUBTYPE_POLICY, "2A"]}
    )
    assert len(reports.aggregate_by_fold_seed(mixed)) == 2
