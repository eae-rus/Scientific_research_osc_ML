"""Paired review of the 100th epoch. Only validation and RTDS records."""

import csv, json, sys
from collections import defaultdict
from pathlib import Path
import numpy as np

root = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(root))
from scripts.phase5_experiments.analyze_pdr_returns import measure
from scripts.phase5_experiments.pdr_response_windows import analyze, groups
from osc_tools.pdr.expert_labels import read_comtrade_1999_ascii

data = root / "data/phase5"
out = root / "experiments/phase5/pdr_expert_snapshot_5_stride5_h123_deep24_phase_memory"
figs = root / "docs/Dissertation/manuscript/figures/ch05"


def load(folder, name):
    with np.load(folder / (name + ".npz")) as z:
        return np.maximum(z["truth"].astype(int), -1), z["prediction"]


def states(a):
    return np.where(a[1], a[0].astype(int), -1)


def all_cases(expert_only=False):
    folder = out / "validation_100"
    recs = {}
    for path in (data / "pdr_engineering_review_phase/expert/full/records").glob(
        "*.json"
    ):
        row = json.loads(path.read_text(encoding="utf8"))["rows"][0]
        recs[row["record"]] = row["cluster"]
    for cfg in sorted((folder / "gallery").glob("*.cfg")):
        src, rid = cfg.stem.split("__record_")
        name = src + "_" + str(int(rid))
        y, b = load(folder, name)
        rec = read_comtrade_1999_ascii(cfg)
        a = states([rec.digital["H123_base__" + k] for k in ("FWD", "VALID")])
        with np.load(folder / "without_correction" / (name + ".npz")) as z:
            c = z["prediction"]
        yield src, name, recs[cfg.stem], rec.sample_rate_hz, y, dict(
            base=a, memory=b, off=c
        ), None
    if expert_only:
        return
    folder = out / "rtds_100"
    for cfg in sorted((data / "pdr_rtds_review_phase").glob("*.cfg")):
        lines = cfg.read_text("cp1251").splitlines()
        keys = [x.split(",")[1] for x in lines[20:147]]
        cols = [
            20 + keys.index(f"S{s}__nn_expert_snapshot_5_h123_deep24_phase_last__{key}")
            for s in (1, 2)
            for key in ("FWD", "VALID")
        ]
        raw = np.loadtxt(
            cfg.with_suffix(".dat"), delimiter=",", dtype=np.int8, usecols=[23] + cols
        ).T
        for s in (1, 2):
            name = cfg.stem + f"_S{s}"
            y, b = load(folder, name)
            a = states(raw[2 * s - 1 : 2 * s + 1])
            yield "rtds", name, cfg.stem, 20000, y, dict(base=a, memory=b), {
                k: np.flatnonzero(np.diff(raw[0]) == sign) + 1
                for k, sign in (("start", 1), ("end", -1))
            }


def review():
    results = defaultdict(list)
    groups.clear()
    paired = []
    for src, name, cluster, f, y, preds, events in all_cases():
        analyze(src, f, y, preds, events)
        extra = out / "rtds_100" / "without_correction" / (name + ".npz")
        variants = dict(preds)
        if src == "rtds" and extra.is_file():
            with np.load(extra) as zz:
                variants["off"] = zz["prediction"]
        row = {"source": src, "record": name, "duration_ms": 1000 * len(y) / f}
        for method, track in variants.items():
            score = measure(y, track, f)
            row[method + "_ms"] = round(1000 * score[1], 5)
            row[method + "_returns"] = int(score[2])
            row[method + "_returns_ms"] = round(1000 * score[3], 5)
        paired.append(row)
        for model, z in preds.items():
            stop = next(iter(np.where(y < 0)[0]), len(y))
            start = round(0.2 * f)
            err = z != y
            durations = (
                np.diff(
                    np.flatnonzero(np.diff(np.r_[0, err, 0])).reshape(-1, 2), axis=1
                ).ravel()
                / f
            )
            score = measure(y, z, f)
            results[src, model].append(
                [
                    cluster,
                    name,
                    err.mean(),
                    score[2],
                    score[3],
                    (durations > 0.1).sum(),
                    durations[durations > 0.1].sum(),
                    err[start:stop].sum() / f,
                    max(0, stop - start) / f,
                    (z != preds["memory"]).sum() / f,
                    score[1],
                ]
            )
            if model == "memory" and name in (
                "open_ee_294",
                "french_rte_3414",
                "Oscilogramma3.15_S2",
                "Oscilogramma2.11_S2",
                "Oscilogramma2.26_S1",
            ):
                draw_case(src, name, f, y, preds)
    for key, rows in sorted(results.items()):
        src, model = key
        c = defaultdict(list)
        for r in rows:
            c[r[0]].append(r[2])
        a = np.array([r[3:] for r in rows]).sum(0)
        if model != "off":
            folder = out / ("rtds_100" if src == "rtds" else "validation_100")
            expected = json.loads((folder / "summary.json").read_text(encoding="utf8"))[
                "by_source"
            ][src][model]["errors"]["all"]
            np.testing.assert_allclose(a[-1] * 1000, expected["error_ms"], atol=0.01)
            np.testing.assert_allclose(
                np.mean([np.mean(z) for z in c.values()]), expected["group_mean"]
            )
        print(
            key,
            len(rows),
            len(c),
            round(np.mean([np.mean(z) for z in c.values()]) * 1000, 3),
            a.round(5),
            round(1000 * a[4] / a[5], 3) if a[5] else None,
            flush=True,
        )
    assert len(paired) == 254
    with (out / "paired_memory_100.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.DictWriter(stream, fieldnames=list(paired[0]))
        writer.writeheader()
        writer.writerows(paired)
    for k, v in sorted(groups.items()):
        if k[0] in ("start", "end"):
            print(
                k,
                len(v),
                np.isfinite(v).sum(0),
                [
                    float(np.nanmedian(x)) if np.isfinite(x).any() else None
                    for x in np.array(v).T
                ],
            )


from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg
from matplotlib.patches import FancyBboxPatch


def canvas(w, h):
    fig = Figure(figsize=(w, h), layout="constrained")
    FigureCanvasAgg(fig)
    return fig


def draw_case(src, name, f, y, preds, *, comparison=False, samples=None, joint=False):
    rt = src == "rtds"
    if rt:
        stem, section = name.split("_S")
        cfg = data / "pdr_rtds_review_phase" / (stem + ".cfg")
        offset = 9 * (int(section) - 1)
        key = "S" + section + "__"
        limits = (1.55, 2.4 if "2.26" in name else 3.1)
    else:
        cfg = (
            out
            / "validation_100/gallery"
            / (src + "__record_" + name.split("_")[-1].zfill(5) + ".cfg")
        )
        key = ""
        limits = (0.3, 1.45) if "294" in name else (0.2, 2.15)
        if comparison:
            if name == "open_ee_294":
                limits = (0.3, 2.4)
            elif name == "french_rte_8407":
                limits = (0.3, 1.35)
    if samples is not None:
        limits = (1.19, 1.30)
    rec = read_comtrade_1999_ascii(cfg)
    a = states([rec.digital[key + "adaptive_pdr_mir__" + k] for k in ("FWD", "VALID")])
    cols = list(rec.analog)
    if rt:
        cols = cols[offset : offset + 3] + cols[offset + 6 : offset + 9]
    from osc_tools.pdr.expert_labels import _read_text

    info = {
        r[1].strip(): r
        for r in list(csv.reader(_read_text(cfg).splitlines()))[2 : 2 + len(rec.analog)]
    }
    tracks = [
        ("Эксперт", y),
        ("Адаптивный", a),
        ("H123-D24", preds["base"]),
        ("С памятью", preds["memory"]),
    ]
    if comparison:
        tracks = [
            tracks[0],
            tracks[2],
            ("Опыт 1", preds["memory"]),
            ("Эпоха 9", preds["ep9"]),
            ("Эпоха 50", preds["ep50"]),
        ]
    if "plain30" in preds:
        tracks = [tracks[0], tracks[1], ("С памятью", preds["ep50"]),
                  ("Эпоха 30", preds["plain30"]), ("Эпоха 100", preds["plain100"])]
    if comparison:
        tracks.insert(1, ("Адаптивный", a))
    if joint:
        tracks = [("Эталон", y), ("Адаптивный", a), ("H123-D24", preds["base"]),
                  ("Память, 100", preds["memory"]), ("Память и штраф, 9", preds["ep9"]),
                  ("Память и штраф, 50", preds["ep50"]), ("Штраф, 30", preds["plain30"]),
                  ("Штраф, 100", preds["plain100"])]
    fig = canvas(9, 8.4 if joint else 6.9 if comparison else 5.5)
    axes = fig.subplots(
        2 + len(tracks),
        1,
        sharex=True,
        gridspec_kw=dict(height_ratios=[2, 2] + [1] * len(tracks)),
    )
    t = np.arange(len(y)) / f
    for i, ax in enumerate(axes):
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(color="#dfe6eb", lw=0.65)
        if i < 2:
            for col, c in zip(
                cols[3 * i : 3 * i + 3], ["#175992", "#b43d24", "#088062"]
            ):
                r = info[col]
                ax.plot(
                    t,
                    rec.analog[col] * float(r[5]) + float(r[6]),
                    color=c,
                    lw=0.7,
                    label=r[2].strip() if rt else col,
                )
            ax.set_ylabel(("Ток, А", "Напряжение, В")[i])
        else:
            label, track = tracks[i - 2]
            ax.step(t, track, where="post", color="#173956", lw=1.15)
            if samples is not None and label == "Эпоха 100":
                ax.scatter(t[samples], track[samples], color="#ae2812", s=25, zorder=6)
            edges = np.flatnonzero(np.diff(np.r_[0, track != y, 0])).reshape(-1, 2)
            ax.broken_barh(
                [(l / f, (r - l) / f) for l, r in edges],
                (-1.25, 2.5),
                facecolors="#f49e68",
                alpha=0.5,
            )
            ax.set(yticks=[-1, 0, 1], yticklabels=["Н", "О", "П"], ylim=(-1.25, 1.25))
            ax.set_ylabel(
                label,
                rotation=0,
                ha="right",
                va="center",
                labelpad=9,
            )
        if rt:
            for z in list(rec.digital.values())[:4]:
                for x in np.flatnonzero(np.diff(z)):
                    ax.axvline(t[x + 1], ls="--", c="#6f7582", lw=0.85)
    axes[0].legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1), frameon=False)
    axes[-1].set(xlim=limits, xlabel="Время от начала записи, с")
    prefix = "stable_" if comparison else "memory_"
    if "plain30" in preds:
        prefix = "plain_"
    if joint:
        prefix = "joint_"
    fig.savefig(figs / (prefix + name + ".png"), dpi=200)
    fig.clear()


def training():
    h = [json.loads(t) for t in (out / "history.jsonl").read_text().splitlines()]
    assert [x["epoch"] for x in h] == list(range(1, 101))
    fig = canvas(9, 3.1)
    axes = fig.subplots(1, 2)
    for ax, metric, label in zip(
        axes, ["loss", "state_error"], ["Функция потерь", "Ошибочные решения, %"]
    ):
        for key, color, title in [
            ("train", "#245b93", "Обучение"),
            ("validation", "#b93e21", "Проверка"),
        ]:
            ax.plot(
                range(1, 101),
                [x[key][metric] * (100 if metric == "state_error" else 1) for x in h],
                lw=1.35,
                color=color,
                label=title,
            )
        ax.set(
            xlim=(1, 100),
            xticks=[1, 20, 40, 60, 80, 100],
            xlabel="Номер эпохи",
            ylabel=label,
        )
        ax.spines[["right", "top"]].set_visible(False)
        ax.grid(alpha=0.25)
    axes[0].legend(frameon=False, ncol=2, loc="upper center", bbox_to_anchor=(0.5, 1.2))
    fig.savefig(figs / "memory_training.png", dpi=210)


def diagram():
    fig = canvas(10, 4)
    ax = fig.subplots()
    ax.set(xlim=(0, 100), ylim=(0, 40))
    ax.axis("off")

    def box(x, y, w, h, label, shade="#edf4fa"):
        ax.add_patch(
            FancyBboxPatch(
                (x, y),
                w,
                h,
                boxstyle="round,pad=0.1,rounding_size=0.8",
                fc=shade,
                ec="#335570",
                lw=1.2,
            )
        )
        ax.text(
            x + w / 2,
            y + h / 2,
            label,
            ha="center",
            va="center",
            fontsize=11.5,
            color="#123854",
        )

    def arrow(x, y, u, v):
        ax.annotate(
            "",
            (u, v),
            (x, y),
            arrowprops=dict(
                arrowstyle="-|>", lw=1.45, color="#36566b", shrinkA=0, shrinkB=1
            ),
        )

    box(1, 28, 15, 9, "Токи и\nнапряжения")
    box(20, 28, 16, 9, "Слои 1–12")
    box(41, 28, 18, 9, "Коррекция\nамплитуд", "#fce6cd")
    box(64, 28, 15, 9, "Слои 13–24")
    box(83, 28, 16, 9, "Выходы\nРНМ")
    for x, u in [(16, 20), (36, 41), (59, 64), (79, 83)]:
        arrow(x, 32.5, u, 32.5)
    box(36, 13, 28, 9, "Расчёт 64 коэффициентов\nот 0,8 до 1,2", "#fce6cd")
    arrow(50, 22, 50, 28)
    box(20, 1, 64, 7, "Память  ·  задержки 5 и 20 мс", "#dcf1ed")
    arrow(28, 28, 28, 8)
    arrow(28, 17.5, 36, 17.5)
    ax.plot([28], [17.5], "o", ms=4, color="#36566b")
    ax.text(26, 20, "Состояние\nслоя 12", ha="right", va="center", fontsize=11)
    ax.plot([91, 91], [28, 4.5], lw=1.45, color="#36566b")
    arrow(91, 4.5, 84, 4.5)
    ax.text(
        89,
        17,
        "Оценки направления\nи применимости",
        ha="right",
        va="center",
        fontsize=11,
    )
    arrow(50, 8, 50, 13)
    fig.savefig(figs / "memory_scheme.png", dpi=210)


if __name__ == "__main__":
    diagram()
    training()
    review()
