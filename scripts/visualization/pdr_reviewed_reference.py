"""Recompute chapter 5 from saved decisions on the revised validation reference."""

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.visualization.pdr_memory_stability_comparison import stable, study
from scripts.phase5_experiments.evaluate_pdr_expert_holdout import (
    _cached_prediction_metrics,
)

data = study.data
dest = stable / "paired_reviewed"
sources = ("open_ee", "french_rte")
modes = ["snapshot_2", "snapshot_5", "sequence_1_8", "snapshot_5_h123_deep24"]
titles = ["Два среза", "Пять срезов", "Последовательность", "H123-D24"]


def read(path):
    return json.loads(path.read_text(encoding="utf-8-sig"))


def sparse():
    root = data / "pdr_model_evaluation_phase"
    table = {}
    scores = {}
    labels = pd.read_csv(data / "pdr_expert_labels_v1/records.csv")
    train = set(labels[labels.split == "train"].input_sha256)
    check = labels[labels.split == "validation"][
        ["source", "record_id", "input_sha256"]
    ]
    common_grid = None
    for mode, title in zip(modes, titles):
        for stage, label in [("weak", "до"), ("expert", "после")]:
            arrays = []
            for src in sources:
                path = (
                    root
                    / f"{stage}_{mode}_phase_latest_expert_validation__validation__{src}.npz"
                )
                with np.load(path) as z:
                    block = pd.DataFrame(dict(z))
                block["source"] = src
                arrays.append(block)
            frame = pd.concat(arrays, ignore_index=True)
            assert len(frame) == 13254
            grid = frame[["source", "record_id", "window_idx", "target"]]
            if common_grid is not None:
                pd.testing.assert_frame_equal(grid, common_grid)
            common_grid = grid
            assert (
                frame[(frame.source == "open_ee") & (frame.record_id == 1264)].target
                == 1
            ).all()
            table[title + ", " + label] = _cached_prediction_metrics(
                {k: frame[k].to_numpy() for k in frame}
            )
            if stage == "expert":
                valid = frame.merge(check, validate="many_to_one")
                y, p = valid.target, valid.prediction
                counts = (
                    valid.assign(
                        tp=(y == 1) & (p == 1),
                        tn=(y == 0) & (p == 0),
                        err=(y >= 0) & (y != p),
                    )
                    .groupby(["source", "input_sha256"])[["tp", "tn", "err"]]
                    .sum()
                )
                assert len(counts) == 53

                def f1(a):
                    tp, tn, err = a.T
                    return 100 * (tp / (2 * tp + err) + tn / (2 * tn + err))

                rng = np.random.default_rng(20260910)
                boot = sum(
                    rng.choice(part.to_numpy(), size=(2000, len(part)), axis=0).sum(1)
                    for _, part in counts.groupby(level=0)
                )
                scores[mode] = f1(boot)
                clean = counts[~counts.index.get_level_values(1).isin(train)]
                print(
                    mode,
                    "clean",
                    f1(clean.sum().to_numpy()),
                    "by archive",
                    f1(counts.groupby(level=0).sum().to_numpy()),
                    flush=True,
                )
    print(
        "5 minus 2",
        np.quantile(scores["snapshot_5"] - scores["snapshot_2"], [0.025, 0.975]),
    )
    baseline = read(root / "analytical_validation_v6.json")
    analytical = {}
    names = [
        "Адаптивный",
        "Фазный угловой",
        "Угловой прямой посл.",
        "Фазный мощностной",
        "Мощностной прямой посл.",
        "Двухвыборочный",
        "Пятивыборочный",
        "БМРЗ",
        "БАВР-072",
    ]
    for alg, title in zip(baseline["algorithm_ids"], names, strict=True):
        a = baseline["overall"][alg]
        assert a["n_applicability_samples"] == len(frame)
        analytical[title] = dict(
            direction=a,
            applicability={"macro_f1_score": a["applicability_macro_f1_score"]},
            joint_state_accuracy=a["joint_state_accuracy"],
        )
    rows = {}
    for title, record in (analytical | table).items():
        a = record["direction"]
        rows[title] = [
            a["n_samples"],
            a["accuracy"] * 100,
            a["macro_f1_score"] * 100,
            a["recall"] * 100,
            a["specificity"] * 100,
            record["applicability"]["macro_f1_score"] * 100,
            record["joint_state_accuracy"] * 100,
            a["mcc"],
        ]
    result = pd.DataFrame.from_dict(
        rows,
        orient="index",
        columns=["N", "DIR", "F1 DIR", "FWD", "REV", "F1 VALID", "state", "MCC"],
    )
    result.to_csv(dest / "grid.csv")
    print(result.round(3).to_string())
    fig = study.canvas(10, 7.9)
    fig.set_constrained_layout_pads(hspace=0.09)
    axes = fig.subplots(2, 1, gridspec_kw={"height_ratios": [9, 8]})
    for ax, part in zip(axes, (result.iloc[:9], result.iloc[9:])):
        values = part.to_numpy()
        colors = values.copy()
        colors[:, 0] = 0
        colors[:, -1] *= 100
        ax.imshow(colors, aspect="auto", cmap="Blues", vmin=0, vmax=110)
        ax.set_yticks(range(len(part)), part.index)
        ax.set_xticks(
            range(8),
            [
                "Число\nточек",
                "Верно\nDIR",
                "Macro-F1\nDIR",
                "Полнота\nП",
                "Полнота\nО",
                "Macro-F1\nVALID",
                "Верное\nсостояние",
                "MCC\nDIR",
            ],
        )
        ax.xaxis.tick_top()
        ax.tick_params(length=0, labelsize=10)
        for (i, k), v in np.ndenumerate(values):
            txt = format(v, ".0f" if k == 0 else ".3f" if k == 7 else ".1f")
            ax.text(
                k,
                i,
                txt.replace(".", ","),
                ha="center",
                va="center",
                color="white" if colors[i, k] > 66 else "#132637",
                fontsize=10,
            )
    fig.savefig(study.figs / "pdr_reviewed_comparison.png", dpi=220)


def dense():
    rows = []
    root = data / "pdr_engineering_review_phase/expert/full/records"
    names = ["nn_" + mode + "_phase" for mode in modes] + [
        "adaptive_pdr_mir",
        "phase_pdr_basic",
    ]
    for file in root.glob("*.json"):
        for row in read(file)["rows"]:
            alg = row["algorithm"]
            if alg not in names:
                continue
            metrics = row["metrics"]
            region = metrics["regions"]["all"]["all"]
            cm = np.array(metrics["confusion_ms"])
            rows.append(
                dict(
                    source=row["source"],
                    group=row["cluster"],
                    model=alg,
                    error=region["error_ms"],
                    duration=region["support_ms"],
                    longest=region["max_episode_ms"],
                    extra=cm[0, 1:].sum(),
                    refusal=cm[1:, 0].sum(),
                    direction=cm[1, 2] + cm[2, 1],
                )
            )
    frame = pd.DataFrame(rows)
    assert len(frame) == 54 * len(names)
    keys = ["source", "model"]
    grouped = frame.groupby(keys + ["group"]).agg(
        dict(
            error="sum",
            duration="sum",
            longest="max",
            extra="sum",
            refusal="sum",
            direction="sum",
        )
    )
    grouped["ms_s"] = 1000 * grouped.error / grouped.duration
    grouped["over20"] = grouped.longest > 20
    grouped["over100"] = grouped.longest > 100
    totals = grouped.groupby(level=keys).agg(
        dict(
            ms_s="mean",
            over20="sum",
            over100="sum",
            extra="sum",
            refusal="sum",
            direction="sum",
            error="sum",
        )
    )
    totals.to_csv(dest / "dense.csv")
    print(totals.round(4).to_string())
    fig = study.canvas(9, 3.4)
    for ax, src, name in zip(
        fig.subplots(1, 2, sharey=True), sources, ["Open_EE", "French/RTE"]
    ):
        values = (
            totals.loc[src]
            .loc[["adaptive_pdr_mir"] + ["nn_" + m + "_phase" for m in modes]]
            .ms_s
        )
        bars = ax.barh(
            range(5),
            values,
            height=0.55,
            color=["#627284"] + ["#185f80"] * 3 + ["#087662"],
        )
        ax.set_yticks(range(5), ["Адаптивный"] + titles)
        ax.set(
            title=name, xlabel="Ошибочное время, мс/с", ylim=(4.6, -0.6), xlim=(0, 140)
        )
        ax.bar_label(
            bars, labels=[f"{v:.1f}".replace(".", ",") for v in values], padding=3
        )
        ax.spines[:].set_visible(False)
        ax.set_axisbelow(True)
        ax.grid(axis="x", color="#dfe6eb")
    fig.savefig(study.figs / "pdr_reviewed_dense.png", dpi=220)


if __name__ == "__main__":
    dest.mkdir(exist_ok=True)
    dense()
    sparse()
