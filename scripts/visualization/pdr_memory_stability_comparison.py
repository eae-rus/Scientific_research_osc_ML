"""Paired dense comparison on saved decisions, without fitting or checkpoint selection."""

import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.visualization import pdr_memory_dissertation as study
from osc_tools.pdr.temporal_metrics import temporal_metrics

stable = study.out.with_name(study.out.name + "_stable")


plain_root = stable.with_name(stable.name.replace("memory_stable", "random_plain_stable"))


def training(plain=False):
    root = plain_root if plain else stable
    best, last = (30, 100) if plain else (9, 50)
    h = [json.loads(t) for t in (root / "history.jsonl").read_text().splitlines()]
    epochs = [r["epoch"] for r in h]
    assert epochs == list(range(1, last+1))
    assert min(h, key=lambda r: r["selection_loss"])["epoch"] == best
    fig = study.canvas(9, 3.3)
    axes = fig.subplots(1, 2)
    for ax, metric, ylabel in zip(
        axes,
        ["classification_loss", "stable_switches"],
        ["Потери при классификации", "Число смен состояния при проверке"],
    ):
        for split, color, label in [
            ("train", "#205a96", "Обучение"),
            ("validation", "#a33d18", "Проверка"),
        ]:
            if metric == "stable_switches" and split == "train":
                continue
            vals = [r[split][metric] for r in h]
            ax.plot(epochs, vals, color=color, label=label, lw=1.45)
            ax.scatter([best, last], [vals[best-1], vals[-1]], color=color, s=28)
        ax.axvline(best, ls="--", lw=1, color="#777777")
        ax.set(xticks=[1, 20, 30, 40, 60, 80, 100] if plain else [1, 9, 20, 30, 40, 50], xlabel="Эпоха", ylabel=ylabel)
        ax.grid(color="#dfe6eb", lw=0.65)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].legend(frameon=False)
    fig.savefig(study.figs / ("plain_training.png" if plain else "stable_training.png"), dpi=200)


def compare(expert_only, ablation=False, plain=False):
    study.groups.clear()
    rows = []
    for src, name, cluster, f, y, preds, events in study.all_cases(expert_only):
        dataset = "rtds" if src == "rtds" else "validation"
        joint_off = preds.pop("off", None)
        for epoch in (9, 50):
            yt, preds[f"ep{epoch}"] = study.load(stable / f"{dataset}_{epoch}", name)
            np.testing.assert_array_equal(yt, y, err_msg=name)
        if plain:
            for epoch in (30, 100):
                yt, preds[f"plain{epoch}"] = study.load(plain_root / f"{dataset}_{epoch}", name)
                np.testing.assert_array_equal(yt, y, err_msg=name)
        if name == "open_ee_1264":
            assert len(y) == 7001 and np.all(y[19:] == 1)
        if ablation:
            if joint_off is not None:
                preds["memory_off"] = joint_off
            for epoch in (9, 50):
                path = (
                    stable
                    / f"{dataset}_{epoch}"
                    / "without_correction"
                    / (name + ".npz")
                )
                if src != "rtds" or path.exists():
                    with np.load(path) as z:
                        preds[f"ep{epoch}_off"] = z["prediction"]
        study.analyze(src, f, y, preds, events)
        if name in (
            "open_ee_294",
            "french_rte_3414",
            "french_rte_8407",
            "Oscilogramma2.26_S1",
            "Oscilogramma3.15_S2",
        ):
            study.draw_case(src, name, f, y, preds, comparison=True)
        for model, z in preds.items():
            assert len(z) == len(y)
            err = z != y
            score = study.measure(y, z, f)
            metrics = temporal_metrics(y, z, f, startup_samples=round(f / 50) - 1)
            stability = metrics["stability"]
            edges = np.flatnonzero(np.diff(np.r_[0, err, 0])).reshape(-1, 2)
            durations = (edges[:, 1] - edges[:, 0]) / f
            start = round(0.2 * f)
            stop = next(iter(np.where(y < 0)[0]), len(y))
            rows.append(
                dict(
                    source=src,
                    record=name,
                    cluster=cluster,
                    model=model,
                    ms_per_s=1000 * err.mean(),
                    err_s=score[1],
                    returns=score[2],
                    changed_ms=1000
                    * (z != preds[model.removesuffix("_off")]).sum()
                    / f,
                    returns_s=score[3],
                    long_count=(durations > 0.1).sum(),
                    switches=stability["stable_switches"],
                    direction_edges=stability["stable_direction_switches"],
                    validity_edges=stability["stable_validity_switches"],
                    long_s=durations[durations > 0.1].sum(),
                    refusal_s=((z < 0) & (y >= 0)).sum() / f,
                    restricted_s=max(0, stop - start) / f,
                    restricted_err_s=err[start:stop].sum() / f,
                )
            )
    frame = pd.DataFrame(rows)
    dest = (plain_root if plain else stable) / ("paired_reviewed" + ("_expert" if expert_only else ""))
    dest.mkdir(exist_ok=True)
    if ablation:
        ab = frame[frame.model.str.endswith("_off")]
        ab.to_csv(dest / "without_correction.csv", index=False)
        assert len(ab[ab.source != "rtds"]) == 54 * 3
        if not expert_only:
            assert len(ab[ab.source == "rtds"]) == 6
        frame = frame[~frame.model.str.endswith("_off")]
    assert len(frame) == (6 if plain else 4) * (54 if expert_only else 254)
    frame.to_csv(dest / "records.csv", index=False, encoding="utf-8-sig")
    keys = ["source", "model"]
    agg = frame.groupby(keys)[list(frame)[5:]].sum()
    agg["ms_per_s"] = (
        frame.groupby(keys + ["cluster"]).ms_per_s.mean().groupby(keys).mean()
    )
    agg["restricted_ms_per_s"] = (
        1000 * agg.restricted_err_s / agg.restricted_s.replace(0, np.nan)
    )
    agg.to_csv(dest / "totals.csv")
    paired_intervals(frame, dest)
    print(agg.round(4).to_string())
    with (dest / "events.csv").open("w", newline="") as stream:
        w = csv.writer(stream)
        w.writerow(
            ["event", "target", "model", "eligible", "first", "held", "median_held_ms"]
        )
        for k, v in sorted(study.groups.items()):
            if k[0] in ("start", "end"):
                w.writerow(
                    [
                        *k,
                        len(v),
                        *np.isfinite(v).sum(0),
                        np.nanmedian(np.array(v)[:, 1]),
                    ]
                )


def paired_intervals(frame, dest):
    rng = np.random.default_rng(20260910)
    rows = []
    for source, data in frame.groupby("source"):
        table = data.pivot_table(index="cluster", columns="model", values="ms_per_s")
        idx = rng.integers(len(table), size=(2000, len(table)))
        pairs = [
            ("ep9", "base"),
            ("ep50", "base"),
            ("ep50", "memory"),
            ("ep50", "ep9"),
        ]
        if "plain30" in table:
            pairs.extend((a,b) for a in ("plain30","plain100") for b in ("base","ep50"))
            pairs.append(("plain100","plain30"))
        for left,right in pairs:
            delta = (table[left] - table[right]).to_numpy()
            lower, upper = np.quantile(delta[idx].mean(1), [0.025, 0.975])
            rows.append(
                dict(
                    source=source,
                    left=left,
                    right=right,
                    difference=delta.mean(),
                    lower=lower,
                    upper=upper,
                    improved=(delta < -1e-9).sum(),
                    worse=(delta > 1e-9).sum(),
                    unchanged=(abs(delta) <= 1e-9).sum(),
                )
            )
    pd.DataFrame(rows).to_csv(dest / "differences.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--expert-only", action="store_true")
    parser.add_argument("--ablation", action="store_true")
    parser.add_argument("--plain", action="store_true")
    args = parser.parse_args()
    training(args.plain)
    compare(args.expert_only, args.ablation, args.plain)
