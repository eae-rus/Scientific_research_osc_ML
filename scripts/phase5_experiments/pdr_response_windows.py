"""First and sustained output within 20 ms. A adaptive, P phase, H H123-D24. + rising, - falling."""

from pathlib import Path
import numpy as np, sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from collections import defaultdict

d = Path(__file__).resolve().parents[2] / "data/phase5"
groups = defaultdict(list)


def analyze(src, f, y, models, events=None):
    for i in np.flatnonzero((y[1:] != y[:-1]) & (y[1:] >= 0) & (y[:-1] >= 0)) + 1:
        n = round(0.020 * f)
        if i + n >= len(y) or np.any(y[i : i + n + 1] != y[i]):
            continue
        for name, z in models.items():

            def calc(k):
                a = z[k : k + n + 1] == y[i]
                b = np.flatnonzero(np.diff(np.r_[0, a, 0])).reshape(-1, 2)
                return [
                    next((1000 * l / f for l, r in b if r - l >= h), np.nan)
                    for h in (1, int(np.ceil(0.005 * f)))
                ]

            groups[src, y[i], name].append(calc(i))
            if events:
                for event, times in events.items():
                    for k in times:
                        if 0 <= i - k <= n and np.all(y[k - 1 : i] == y[i - 1]):
                            groups[event, int(y[i]), name].append(calc(k))


def state(rec, key):
    return np.where(rec[key + "__VALID"], rec[key + "__FWD"].astype(int), -1)


from osc_tools.pdr.expert_labels import read_comtrade_1999_ascii


def main():
    groups.clear()
    for path in (d / "pdr_expert_gallery_phase/validation").glob("*/*.npz"):
        rec = read_comtrade_1999_ascii(
            next((d / "pdr_manual_labels").rglob(path.stem + ".cfg"))
        )
        with np.load(path) as a:
            k = "snapshot_5_h123_deep24_phase__"
            z = np.full(rec.n_samples, -1)
            z[a[k + "samples"]] = np.where(
                a[k + "probability_valid"] >= 0.5, a[k + "direction"].astype(int), -1
            )
        analyze(
            path.parent.name,
            rec.sample_rate_hz,
            state(rec.digital, "expert"),
            dict(
                A=state(rec.digital, "adaptive_pdr_mir"),
                P=state(rec.digital, "phase_pdr_basic"),
                H=z,
            ),
        )
    for path in (d / "pdr_rtds_review_phase").glob("*.cfg"):
        lines = path.read_text("cp1251").splitlines()
        keys = [x.split(",")[1] for x in lines[20:147]]
        cols = [
            k
            for k in keys
            if any(
                t + "__" in k
                for t in [
                    "expert",
                    "adaptive_pdr_mir",
                    "phase_pdr_basic",
                    "nn_expert_snapshot_5_h123_deep24_phase_last",
                ]
            )
            and (k.count("__") == 2)
        ]
        cols = keys[:4] + [
            k
            for k in cols
            if k.split("__")[1]
            in (
                "expert",
                "adaptive_pdr_mir",
                "phase_pdr_basic",
                "nn_expert_snapshot_5_h123_deep24_phase_last",
            )
        ]
        rec = dict(
            zip(
                cols,
                np.loadtxt(
                    path.with_suffix(".dat"),
                    delimiter=",",
                    dtype=np.int8,
                    usecols=[20 + keys.index(k) for k in cols],
                ).T,
            )
        )
        for p in ("S1__", "S2__"):
            analyze(
                "RTDS",
                20000,
                state(rec, p + "expert"),
                dict(
                    A=state(rec, p + "adaptive_pdr_mir"),
                    P=state(rec, p + "phase_pdr_basic"),
                    H=state(rec, p + "nn_expert_snapshot_5_h123_deep24_phase_last"),
                ),
                {
                    label + sign: np.flatnonzero(np.diff(rec[key]) == direction) + 1
                    for label, key in zip(("VV1", "VV2", "SV", "KZ"), keys)
                    for sign, direction in (("+", 1), ("-", -1))
                },
            )
    for k, v in sorted(groups.items()):
        print(
            k,
            len(v),
            np.isfinite(v).sum(0),
            [
                np.median(x[np.isfinite(x)]) if np.isfinite(x).any() else None
                for x in np.array(v).T
            ],
        )


if __name__ == "__main__":
    main()
