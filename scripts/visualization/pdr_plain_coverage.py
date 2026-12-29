from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.phase5_experiments.run_pdr_memory import expert
from scripts.visualization.pdr_memory_stability_comparison import study,stable
from scripts.visualization.pdr_memory_stability_comparison import plain_root
import numpy as np
import pandas as pd


def audit():
    rows = []
    for name, _, _, _, tb, truth, mask in expert("validation"):
        f = tb.sampling_rate_hz
        valid = np.flatnonzero(mask)
        valid = valid[valid >= 10 * tb.spp - 1]
        samples = valid[np.linspace(0, len(valid)-1, min(256, len(valid)), dtype=int)]
        if name == "french_rte_347":
            case = next(c for c in study.all_cases(True) if c[1]==name)
            src,_,_,rate,y,preds,_ = case
            for ep in (9,50):
                _,preds[f"ep{ep}"]=study.load(stable/f"validation_{ep}", name)
            for ep in (30,100):
                _,preds[f"plain{ep}"]=study.load(plain_root/f"validation_{ep}",name)
            study.draw_case(src,name,rate,y,preds,comparison=True,samples=samples)
        y = np.maximum(truth, -1)
        segment = np.cumsum(np.r_[0, y[1:] != y[:-1]])
        pairs = (np.diff(segment[samples]) == 0) & (np.arange(1,len(samples)) % 8 != 0)
        for epoch in (30,100):
            with np.load(plain_root / f"validation_{epoch}" / (name+".npz")) as z:
                np.testing.assert_array_equal(z["truth"], truth)
                b = z["prediction"]
            edges = np.r_[0, np.flatnonzero(np.diff(b)) + 1, len(b)]
            i, j = edges[1:-2], edges[2:-1]
            ok = ((j-i < .005*f) & (i >= .2*f) & (b[i-1] == b[j]) &
                  (b[i] >= 0) & (b[j] >= 0) & (segment[i-1] == segment[j]) & (y[j] == b[j]))
            hits = np.searchsorted(samples,j[ok]) > np.searchsorted(samples,i[ok])
            rows.append(dict(record=name,epoch=epoch,returns=int(ok.sum()),hit=int(hits.sum()),
                             points=len(samples),pairs=int(pairs.sum()),
                             changes=int(((np.diff(b[samples]) != 0) & pairs).sum())))
    frame = pd.DataFrame(rows)
    print(frame.groupby("epoch").sum(numeric_only=True))
    dest = plain_root / "paired_reviewed"
    dest.mkdir(exist_ok=True)
    frame.to_csv(dest / "sparse_coverage.csv", index=False)


if __name__ == "__main__":
    audit()
