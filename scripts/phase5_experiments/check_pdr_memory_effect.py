"""In-place ablation at inference only. No changes to checkpoints or gallery."""

import sys
from pathlib import Path
import numpy as np
import torch
import hashlib

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.phase5_experiments import run_pdr_memory as m


@torch.no_grad()
def main(rtds=False):
    torch.set_num_threads(2)
    ck = torch.load(m.OUT / "latest.pt", map_location="cpu", weights_only=True)
    assert (
        ck["epoch"] == 100
        and ck["base"]
        == hashlib.sha256((m.BASE / "latest_checkpoint.pt").read_bytes()).hexdigest()
    )
    net = m.load_model("cuda" if torch.cuda.is_available() else "cpu", False)
    net.load_state_dict(ck["model"])
    net.eval()
    dev = next(net.parameters()).device
    directory = m.OUT / ("rtds_100" if rtds else "validation_100")
    selected = {"Oscilogramma3.15_S2", "Oscilogramma2.11_S2", "Oscilogramma2.26_S1"}
    out = directory / "without_correction"
    out.mkdir(exist_ok=True)
    for record in m.rtds() if rtds else m.expert("validation"):
        name = record[0]
        if rtds and name not in selected:
            continue
        with np.load(directory / (name + ".npz")) as z:
            np.testing.assert_array_equal(record[5], z["truth"])
            ends = z["samples"]
            reference = z["prediction"]
        f, p = m.windows(record, ends)
        pred = np.full_like(reference, -1)
        answers = []
        for x, y in zip(f.split(512), p.split(512)):
            h, mask = net.encode(x.to(dev), y.to(dev))
            # No history present at any instant: all 64 multiplying factors equal one.
            _, hist = net.step(h, mask, h.new_zeros(len(h), 4, 195))
            answers.append(hist[:, -1, 192:194])
        probs = torch.cat(answers).cpu().numpy()
        pred[ends] = np.where(probs[:, 1] >= 0.5, (probs[:, 0] > 0.5).astype(int), -1)
        np.testing.assert_array_equal(
            pred[ends[: round(record[4].sampling_rate_hz * 0.005)]],
            reference[ends[: round(record[4].sampling_rate_hz * 0.005)]],
        )
        np.savez_compressed(out / (name + ".npz"), prediction=pred)
        print(name, (pred != reference).sum(), flush=True)


if __name__ == "__main__":
    main("--rtds" in sys.argv)
