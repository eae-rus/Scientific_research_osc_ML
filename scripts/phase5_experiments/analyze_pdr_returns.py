from pathlib import Path as P
import sys
sys.path.insert(0,str(P(__file__).resolve().parents[2]))
import numpy as np, csv

ROOT = P(__file__).resolve().parents[2]
d = ROOT / "data/phase5"


def records():
    for src in ["open_ee", "french_rte"]:
        root = d / "pdr_expert_labels_v1" / src
        with np.load(root / "expert_labels.npz") as z:
            off, dr, sm = [z[k] for k in ("offsets", "directions", "samples")]
        for i, r in enumerate(
            csv.DictReader((root / "records.csv").open(encoding="utf-8-sig"))
        ):
            if r["split"] not in ["train", "validation"]:
                continue
            rid = int(r["record_id"])
            stem = f"{src}__record_{rid:05d}"
            p = d / "pdr_expert_gallery_phase" / r["split"] / src / (stem + ".npz")
            if not p.exists():
                raise FileNotFoundError(p)
            sl = slice(off[i], off[i + 1])
            y = dr[sl]
            assert np.array_equal(sm[sl], np.arange(len(y))) and len(y) == int(
                r["n_samples"]
            )
            f = round(len(y) / float(r["duration_sec"]))
            with np.load(p) as a:
                for mode in ["snapshot_5_h123_deep24", "snapshot_2"]:
                    k = mode + "_phase__"
                    b = np.full(len(y), -999)
                    b[a[k + "samples"]] = np.where(
                        a[k + "probability_valid"] >= 0.5,
                        a[k + "direction"].astype(int),
                        -999,
                    )
                    yield r["split"], src, rid, mode, f, y, b


def measure(y, b, f):
    edges = np.r_[0, np.flatnonzero(np.diff(b)) + 1, len(b)]
    i, j = edges[1:-2], edges[2:-1]
    ok = (
        (j - i < 0.005 * f)
        & (i >= 0.2 * f)
        & (b[i - 1] == b[j])
        & (b[i] >= 0)
        & (b[j] >= 0)
    )
    t = np.cumsum(np.r_[0, np.diff(y) != 0])
    ok &= (t[i - 1] == t[j]) & (y[j] == b[j])
    err = y != b
    v = np.where(np.diff(np.r_[0, err, 0]))[0].reshape(-1, 2)
    return [
        len(y) / f,
        err.sum() / f,
        ok.sum(),
        (j - i)[ok].sum() / f,
        ((y >= 0) & (b >= 0) & err).sum() / f,
        ((y < 0) & err).sum() / f,
        ((b < 0) & err).sum() / f,
        max([0] + list((v[:, 1] - v[:, 0]) / f)),
    ]


from collections import defaultdict


def main():
    o = defaultdict(list)
    for split, src, rid, m, f, y, b in records():
        o[split, src, m].append([rid, *measure(y, b, f)])
    columns = [
        "record",
        "seconds",
        "error_s",
        "returns",
        "returns_s",
        "wrong_direction_s",
        "missed_invalid_s",
        "refusal_s",
        "max_error_s",
    ]
    with (d / "pdr_expert_gallery_phase/return_episodes.csv").open(
        "w", encoding="utf-8-sig", newline=""
    ) as stream:
        writer = csv.writer(stream)
        writer.writerow(["split", "source", "model"] + columns)
        for k, v in o.items():
            writer.writerows([*k, *line] for line in v)
    for k, v in o.items():
        x = np.array(v)
        print(
            k,
            len(v),
            x[:, 1:].sum(0).round(3),
            (x[:, 3] > 0).sum(),
            [(int(z[0]), int(z[3])) for z in sorted(v, key=lambda z: -z[3])[:4]],
            [(int(z[0]), round(z[5], 3)) for z in sorted(v, key=lambda z: -z[5])[:3]],
        )
    from matplotlib import pyplot as plt

    x = {}
    for split, src, rid, m, f, y, b in records():
        if src == "open_ee" and rid in (294, 150, 34237, 980):
            x.setdefault(rid, []).append(b)
            if len(x[rid]) != 2:
                continue
            cfg = next(
                (d / "pdr_manual_labels").rglob(f"open_ee__record_{rid:05d}.cfg")
            )
            sig = np.loadtxt(
                cfg.with_suffix(".dat"), delimiter=",", usecols=range(2, 8)
            )

            if rid not in (294, 34237):
                continue
            from osc_tools.pdr.expert_labels import read_comtrade_1999_ascii
            channels = read_comtrade_1999_ascii(cfg).digital
            teacher = np.where(channels["adaptive_pdr_mir__VALID"],
                               channels["adaptive_pdr_mir__FWD"].astype(int), -999)
            lo, hi = (0.3, 1.45) if rid == 294 else (2.4, 2.7)
            t = np.arange(len(y)) / f
            fig, axes = plt.subplots(
                6,
                1,
                sharex=True,
                figsize=(10, 5.7),
                layout="constrained",
                gridspec_kw={"height_ratios": [2, 2, 1, 1, 1, 1]},
            )
            for i, ax in enumerate(axes):
                ax.spines[["right", "top"]].set_visible(False)
                ax.grid(color="#dae1e8")
                if i < 2:
                    for j, c in enumerate(["#245690", "#af3e21", "#007970"]):
                        ax.plot(t, sig[:, 3 * i + j], color=c, lw=0.8, label="ABC"[j])
                    ax.set_ylabel(["Ток, А", "Напряжение, В"][i])
                else:
                    z = [y, teacher, *x[rid]][i - 2]
                    ax.step(t, np.maximum(z, -1), where="post", color="#143559")
                    ax.fill_between(
                        t,
                        0,
                        1,
                        where=z != y,
                        transform=ax.get_xaxis_transform(),
                        color="#fba076",
                        alpha=0.45,
                        step="post",
                    )
                    ax.set(
                        yticks=[-1, 0, 1], yticklabels=["Н", "О", "П"], ylim=(-1.3, 1.3)
                    )
                    ax.set_ylabel(
                        ["Эксперт", "Адаптивный", "H123-D24", "Два среза"][i - 2],
                        rotation=0,
                        ha="right",
                        va="center",
                        labelpad=9,
                    )
            axes[0].legend(
                loc="lower center", bbox_to_anchor=(0.5, 1), ncol=3, frameon=False
            )
            axes[-1].set(xlim=(lo, hi), xlabel="Время от начала записи, с")
            path = ROOT / P(
                f"docs/Dissertation/manuscript/figures/ch05/pdr_returns_{rid}.png"
            )
            fig.savefig(path, dpi=180)
            plt.close(fig)


if __name__ == "__main__":
    main()
