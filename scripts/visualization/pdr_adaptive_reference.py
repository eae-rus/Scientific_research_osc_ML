"""Chapter 5: compare saved decisions with the adaptive relay on identical records."""

from pathlib import Path
import sys
import json
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.visualization.pdr_memory_stability_comparison import (
    study,
    plain_root,
    stable,
)
from osc_tools.pdr.temporal_metrics import temporal_metrics
from scripts.visualization.pdr_plain_coverage import audit

out = plain_root / "paired_reviewed"
data = study.data


def adaptive_cases():
    for file in sorted((study.out / "validation_100/gallery").glob("*.cfg")):
        rec = study.read_comtrade_1999_ascii(file)
        src, rid = file.stem.split("__record_")
        name = src + "_" + str(int(rid))
        y, _ = study.load(study.out / "validation_100", name)
        a = study.states(
            [rec.digital["adaptive_pdr_mir__" + k] for k in ("FWD", "VALID")]
        )
        yield src, name, rec.sample_rate_hz, y, a, None
    for file in sorted((data / "pdr_rtds_review_phase").glob("*.cfg")):
        keys = [x.split(",")[1] for x in file.read_text("cp1251").splitlines()[20:147]]
        cols = [
            20 + keys.index(f"S{s}__adaptive_pdr_mir__{key}")
            for s in (1, 2)
            for key in ("FWD", "VALID")
        ]
        raw = np.loadtxt(
            file.with_suffix(".dat"), delimiter=",", dtype=np.int8, usecols=[23] + cols
        ).T
        for s in (1, 2):
            name = file.stem + f"_S{s}"
            y, _ = study.load(study.out / "rtds_100", name)
            yield "rtds", name, 20000, y, study.states(raw[2 * s - 1 : 2 * s + 1]), {
                k: np.flatnonzero(np.diff(raw[0]) == sign) + 1
                for k, sign in (("start", 1), ("end", -1))
            }


def plot_difference():
    points = pd.read_csv(out / "vs_adaptive.csv").set_index(["source", "model"])
    fig = study.canvas(9.5, 3.65)
    axes = fig.subplots(1, 3, sharey=True)
    models = ["base", "memory", "ep9", "ep50", "plain30", "plain100"]
    labels = [
        "Исходная сеть",
        "Память, 100",
        "Память и штраф, 9",
        "Память и штраф, 50",
        "Штраф, 30",
        "Штраф, 100",
    ]
    for ax, src, title in zip(
        axes, ["open_ee", "french_rte", "rtds"], ["Open_EE", "French/RTE", "RTDS"]
    ):
        rows = points.loc[src].loc[models]
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(axis="y", length=0)
        ax.grid(axis="y", color="#e5eaef")
        ax.axvline(0, color="#343b43", lw=1, ls="--")
        ax.set_title(title)
        x = rows.difference
        ax.errorbar(
            x,
            np.arange(6),
            xerr=[x - rows.lower, rows.upper - x],
            fmt="o",
            ms=5,
            color="#124c78",
            ecolor="#337496",
            capsize=4,
        )
        ax.set(yticks=range(6), yticklabels=labels, ylim=(5.5, -0.5))
        if src != "rtds":
            ax.set(xlim=(-150, 30), xticks=[-140, -100, -60, -20, 0, 20])
        else:
            ax.set(xlim=(-12, 24), xticks=[-10, -5, 0, 5, 10, 15, 20])
    fig.supxlabel("Разность времени ошибки сети и адаптивного РНМ, мс/с", fontsize=11)
    fig.savefig(study.figs / "adaptive_paired.png", dpi=240)
    fig.clear()


def plot_joint():
    for name in ("Oscilogramma2.26_S1", "Oscilogramma3.15_S2"):
        pred = {}
        for root, ep, key in [
            (study.out, 100, "memory"),
            (stable, 9, "ep9"),
            (stable, 50, "ep50"),
            (plain_root, 30, "plain30"),
            (plain_root, 100, "plain100"),
        ]:
            yt, pred[key] = study.load(root / f"rtds_{ep}", name)
            if key == "memory":
                y = yt
            np.testing.assert_array_equal(y, yt)
        cfg = data / "pdr_rtds_review_phase" / (name.split("_S")[0] + ".cfg")
        dig = study.read_comtrade_1999_ascii(cfg).digital
        key = "S" + name[-1] + "__nn_expert_snapshot_5_h123_deep24_phase_last"
        pred["base"] = study.states([dig[key + "__" + k] for k in ("FWD", "VALID")])
        study.draw_case("rtds", name, 20000, y, pred, comparison=True, joint=True)


def plot_change():
    """Current, voltage and relay outputs on the same time scale, second bus."""
    fig = study.canvas(10, 6.2)
    axes = fig.subplots(
        6, 2, sharex="col", gridspec_kw={"height_ratios": [1.4] * 3 + [1] * 3}
    )
    for col, (case, right) in enumerate([("3.15", 2.8), ("2.11", 2.48)]):
        stem = "Oscilogramma" + case
        rec = study.read_comtrade_1999_ascii(
            data / "pdr_rtds_review_phase" / (stem + ".cfg")
        )
        y, _ = study.load(study.out / "rtds_100", stem + "_S2")
        fs = rec.sample_rate_hz
        n = round(fs / 50)
        t = np.arange(len(y)) / fs
        ref = (t >= 0.2) & (t < 1)

        def moving_mean(x):
            c = np.cumsum(
                x, axis=1, dtype=np.complex128 if np.iscomplexobj(x) else float
            )
            return (c - np.roll(c, n, axis=1)) / n

        signals = np.asarray(list(rec.analog.values()), dtype=float)
        rms = []
        for start in (9, 15):
            level = np.sqrt(
                np.maximum(0, moving_mean(signals[start : start + 3] ** 2).mean(0))
            )
            rms.append(level / np.median(level[ref]))
        ph = moving_mean(signals[9:12] * np.exp(-2j * np.pi * 50 * t))
        i1 = np.sqrt(2 * (abs(ph) ** 2).mean(0))
        change = abs(i1 - np.roll(i1, n)) / np.median(i1[ref])
        axes[0, col].set_title("Опыт " + case + ", вторая секция")
        tracks = [
            "adaptive_pdr_mir",
            "nn_expert_snapshot_2_phase_last",
            "nn_expert_snapshot_5_h123_deep24_phase_last",
        ]
        for row, label in enumerate(
            [
                "Ток, о.е.",
                "Напряжение, о.е.",
                "Изменение тока, о.е.",
                "Адаптивный",
                "Два среза",
                "H123-D24",
            ]
        ):
            ax = axes[row, col]
            ax.spines[["top", "right"]].set_visible(False)
            ax.grid(color="#e1e6ed", lw=0.6)
            for status in list(rec.digital.values())[:4]:
                for x in np.flatnonzero(np.diff(status)) + 1:
                    ax.axvline(t[x], ls="--", c="#74818c", lw=0.8)
            if row < 3:
                ax.plot(
                    t,
                    [*rms, change][row],
                    c=["#245986", "#147669", "#6546a6"][row],
                    lw=1,
                )
                if row == 2:
                    ax.axhline(0.25, ls=":", color="#404749")
                ax.set_ylim(
                    0, 1.08 * max([*rms, change][row][(t >= 1.55) & (t <= right)])
                )
            else:
                z = study.states(
                    [rec.digital[f"S2__{tracks[row-3]}__{k}"] for k in ("FWD", "VALID")]
                )
                ax.step(t, y, where="post", c="#258373", lw=2.5)
                ax.step(t, z, where="post", c="#ab351c", lw=1)
                ax.set(yticks=[-1, 0, 1], yticklabels=["Н", "О", "П"], ylim=(-1.3, 1.3))
            if not col:
                ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=6)
            ax.set_xlim(1.55, right)
        axes[-1, col].set_xlabel("Время от начала опыта, с")
    fig.savefig(study.figs / "adaptive_change.png", dpi=220)
    fig.clear()


def sensitivity(joined):
    labels = pd.read_csv(data / "pdr_expert_labels_v1/records.csv")
    train = labels[labels.split == "train"].input_sha256
    duplicate = labels[(labels.split == "validation") & labels.input_sha256.isin(train)]
    names = {f"{r.source}_{int(r.record_id)}" for r in duplicate.itertuples()}
    parts = []
    for source, omit in (("open_ee", {"open_ee_294"}), ("french_rte", names)):
        frame = joined[(joined.source == source) & ~joined.record.isin(omit)]
        means = frame.groupby(["model", "cluster"]).ms_per_s.mean()
        stats = means.groupby(level=0).agg(["size", "mean"]).reset_index()
        stats["source"] = source
        stats["excluded"] = ", ".join(sorted(omit))
        parts.append(stats)
    pd.concat(parts).to_csv(out / "sensitivity.csv", index=False)


def main(*, figures=True):
    df = pd.read_csv(out / "records.csv")
    base = df[df.model == "base"].set_index("record")
    rows = []
    study.groups.clear()
    for src, name, f, y, a, events in adaptive_cases():
        study.analyze(src, f, y, {"adaptive": a}, events)
        score = study.measure(y, a, f)
        stats = temporal_metrics(y, a, f, startup_samples=round(f / 50) - 1)[
            "stability"
        ]
        err = y != a
        lengths = (
            np.diff(
                np.flatnonzero(np.diff(np.r_[0, err, 0])).reshape(-1, 2), axis=1
            ).ravel()
            / f
        )
        start = round(0.2 * f)
        stop = next(iter(np.flatnonzero(y < 0)), len(y))
        rows.append(
            dict(
                restricted_s=max(0, stop - start) / f,
                restricted_err_s=err[start:stop].sum() / f,
                refusal_s=((a < 0) & (y >= 0)).sum() / f,
                source=src,
                record=name,
                cluster=base.loc[name, "cluster"],
                model="adaptive",
                ms_per_s=1000 * err.mean(),
                err_s=score[1],
                returns=score[2],
                returns_s=score[3],
                long_count=(lengths > 0.1).sum(),
                long_s=lengths[lengths > 0.1].sum(),
                direction_edges=stats["stable_direction_switches"],
                validity_edges=stats["stable_validity_switches"],
                switches=stats["stable_switches"],
            )
        )
        if figures and name in (
            "open_ee_294",
            "french_rte_8407",
            "Oscilogramma2.26_S1",
            "Oscilogramma3.15_S2",
        ):
            pred = {}
            for root, ep, key in [
                (study.out, 100, "memory"),
                (stable, 9, "ep9"),
                (stable, 50, "ep50"),
                (plain_root, 30, "plain30"),
                (plain_root, 100, "plain100"),
            ]:
                folder = root / (("rtds_" if events else "validation_") + str(ep))
                yt, pred[key] = study.load(folder, name)
                np.testing.assert_array_equal(y, yt)
            cfg = (
                data / "pdr_rtds_review_phase" / (name.split("_S")[0] + ".cfg")
                if events
                else study.out
                / "validation_100/gallery"
                / (src + "__record_" + name.split("_")[-1].zfill(5) + ".cfg")
            )
            dig = study.read_comtrade_1999_ascii(cfg).digital
            key = (
                "S" + name[-1] + "__nn_expert_snapshot_5_h123_deep24_phase_last"
                if events
                else "H123_base"
            )
            pred["base"] = study.states([dig[key + "__" + k] for k in ("FWD", "VALID")])
            study.draw_case(
                src,
                name,
                f,
                y,
                {k: v for k, v in pred.items() if not k.startswith("plain")},
                comparison=True,
            )
            if events:
                study.draw_case(src, name, f, y, pred, comparison=True)
    a = pd.DataFrame(rows)
    assert len(a) == 254 and set(a.record) == set(base.index)
    a.to_csv(out / "adaptive_records.csv", index=False)
    joined = pd.concat([df, a], ignore_index=True)
    sensitivity(joined)
    means = joined.groupby(["source", "model", "cluster"]).ms_per_s.mean()
    summary = joined.groupby(["source", "model"])[
        [
            "err_s",
            "returns",
            "returns_s",
            "long_count",
            "long_s",
            "direction_edges",
            "validity_edges",
            "switches",
            "restricted_s",
            "restricted_err_s",
            "refusal_s",
        ]
    ].sum()
    summary["ms_per_s"] = means.groupby(level=[0, 1]).mean()
    for src in a.source.unique():
        kind = "rtds" if src == "rtds" else "expert"
        old = json.loads(
            (data / f"pdr_engineering_review_phase/{kind}/full/summary.json").read_text(
                encoding="utf8"
            )
        )
        np.testing.assert_allclose(
            summary.loc[(src, "adaptive"), "ms_per_s"],
            1000
            * old["by_source"][src]["adaptive_pdr_mir"]["errors"]["all"]["group_mean"],
        )
    summary["restricted_ms_per_s"] = (
        1000 * summary.restricted_err_s / summary.restricted_s.replace(0, np.nan)
    )
    assert not joined.duplicated(["record", "model"]).any()
    assert joined.groupby("record").size().eq(7).all()
    assert (
        means.groupby(level=[0, 1])
        .size()
        .unstack()
        .eq(pd.Series({"open_ee": 32, "french_rte": 21, "rtds": 100}), axis=0)
        .all()
        .all()
    )
    summary.to_csv(out / "with_adaptive.csv")
    delta = []
    rng = np.random.default_rng(20260910)
    for src, t in means.unstack("model").groupby(level=0):
        idx = rng.integers(len(t), size=(2000, len(t)))
        for k in t.columns.drop("adaptive"):
            d = (t[k] - t.adaptive).to_numpy()
            lo, hi = np.quantile(d[idx].mean(1), [0.025, 0.975])
            delta.append(
                [src, k, d.mean(), lo, hi, (d < 0).sum(), (d > 0).sum(), (d == 0).sum()]
            )
    pd.DataFrame(
        delta,
        columns=[
            "source",
            "model",
            "difference",
            "lower",
            "upper",
            "better",
            "worse",
            "equal",
        ],
    ).to_csv(out / "vs_adaptive.csv", index=False)
    print(summary.xs("adaptive", level=1).to_string())
    events = pd.read_csv(out / "events.csv")
    events = events[
        ((events.event == "start") & (events.target == 0))
        | ((events.event == "end") & (events.target == 1))
    ].copy()
    for k, v in study.groups.items():
        if k[:2] in (("start", 0), ("end", 1)):
            events.loc[len(events) + 100] = [
                *k,
                len(v),
                *np.isfinite(v).sum(0),
                np.nanmedian(np.array(v)[:, 1]),
            ]
    events.to_csv(out / "events_with_adaptive.csv", index=False)
    if figures:
        audit()
        plot_difference()
        plot_joint()
        plot_change()


if __name__ == "__main__":
    main()
