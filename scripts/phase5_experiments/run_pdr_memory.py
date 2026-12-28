"""F5: causal expert adaptation and paired validation of phase H123-D24."""

import argparse
import shutil
import csv
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn.utils.rnn import pad_sequence

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from osc_tools.ml.dataset_registry import create_source
from osc_tools.ml.phase5_contracts import TimebaseContract
from osc_tools.pdr.signal_analysis import derive_missing_currents
from osc_tools.pdr.h123_memory import H123Memory
from osc_tools.pdr.memory_stability import lanes, stable_grid, switching_cost, sparse_switching_cost
from osc_tools.pdr.pdr_trainer import pdr_combined_loss
from osc_tools.pdr.temporal_metrics import temporal_metrics
from scripts.phase5_experiments.evaluate_pdr_expert_holdout import _config_from_json
from scripts.phase5_experiments.run_phase5_pdr_training import _build_model
from scripts.visualization.generate_pdr_article_figures import _record_spectral_cache

from scripts.phase5_experiments.progress import ProgressReporter

DATA = ROOT / "data/phase5"
BASE = ROOT / "experiments/phase5/pdr_expert_snapshot_5_stride5_h123_deep24_phase"
OUT = BASE.with_name(BASE.name + "_memory")


class PlainH123(torch.nn.Module):
    """Standard backbone and classifier. No recurrent state or adapter parameters."""
    frozen_core = False

    def __init__(self, backbone, head):
        super().__init__()
        self.base = backbone.requires_grad_(True)
        self.head = head.requires_grad_(True)

    def forward(self, f, p):
        features = self.base(f.transpose(1, 2), mode="features",
                             provenance=p.transpose(1, 2))["features"]
        return self.head(features)


def load_model(device, use_graphs=True, source=BASE, *, plain=False):
    cfg = _config_from_json(source / "config.json")
    model, head, _ = _build_model(cfg, None, source / "latest_checkpoint.pt")
    if plain:
        return PlainH123(model, head).to(device)
    net = H123Memory(model, head).to(device)
    net.use_graphs = use_graphs
    return net


def expert(split, limit=None):
    for src in ("open_ee", "french_rte"):
        root = DATA / "pdr_expert_labels_v1" / src
        source = create_source(DATA / "datasets_registry.json", src)
        with np.load(root / "expert_labels.npz") as z:
            offsets, y, mask, samples = [
                z[k] for k in ("offsets", "directions", "train_mask", "samples")
            ]
        count = 0
        with (root / "records.csv").open(encoding="utf-8-sig") as stream:
            for i, row in enumerate(csv.DictReader(stream)):
                if row["split"] != split:
                    continue
                rid = int(row["record_id"])
                meta = source.get_metadata(rid)
                tb = TimebaseContract.create(
                    float(meta.get("f_adc", meta.get("sampling_rate_hz"))),
                    float(meta.get("f_network", meta.get("network_frequency_hz"))),
                )
                sl = slice(offsets[i], offsets[i + 1])
                raw, prov = derive_missing_currents(
                    source.load_signal(rid), source.get_provenance(rid)
                )
                if not np.array_equal(samples[sl], np.arange(raw.shape[1])):
                    raise ValueError((src, rid, "expected dense expert labels"))
                if raw.shape[1] <= 10 * tb.spp + int(0.001 * tb.sampling_rate_hz):
                    continue
                yield f"{src}_{rid}", raw, prov, meta.get(
                    "voltage_basis", "phase"
                ), tb, y[sl], mask[sl]
                count += 1
                if limit and count >= limit:
                    break


def rtds():
    from scripts.phase5_experiments.run_pdr_rtds import section_signals
    from osc_tools.pdr.expert_labels import read_comtrade_1999_ascii

    for cfg in sorted((DATA / "pdr_rtds_review_phase").glob("Osc*.cfg")):
        rec = read_comtrade_1999_ascii(cfg)
        channels = list(rec.analog)
        assert len(channels) == 18 and rec.sample_rate_hz == 20000
        physical = np.stack([rec.analog[k] for k in channels])
        for section in (1, 2):
            key = f"S{section}__expert__"
            y = np.where(
                rec.digital[key + "VALID"], rec.digital[key + "FWD"].astype(int), -999
            )
            yield f"{cfg.stem}_S{section}", *section_signals(
                physical, section
            ), "phase", TimebaseContract.create(20000, 50), y, None


def windows(record, ends):
    _, raw, prov, basis, tb, y, mask = record
    f, p, ix = _record_spectral_cache(
        raw, prov, basis, tb, "snapshot_5", "B_PHASE_H123", ends, startup_policy="early"
    )
    return torch.tensor(f[ix], dtype=torch.float32), torch.tensor(
        p[ix], dtype=torch.long
    )


def sequence(record, rng=None, smoke=False, fine=False):
    name, _, _, _, tb, y, mask = record
    shift = 0 if rng is None else rng.integers(int(tb.sampling_rate_hz * 0.001) + 1)
    if fine:
        ends, valid, stable = stable_grid(
            y, mask, tb.sampling_rate_hz, tb.spp, shift, smoke
        )
        f, p = windows(record, ends)
        return (
            f,
            p,
            torch.tensor(y[ends], dtype=torch.long),
            torch.tensor(valid),
            torch.tensor(stable),
        )
    # Round absolute times, not each increment (e.g. 5.5 samples at 1100 Hz).
    ends = (
        tb.spp
        - 1
        + shift
        + np.rint(np.arange(0, len(y), tb.sampling_rate_hz * 0.005)).astype(int)
    )
    ends = ends[ends < len(y)]
    if smoke:
        ends = ends[:64]
    f, p = windows(record, ends)
    valid = mask[ends].astype(bool) & (ends >= 10 * tb.spp - 1)
    return f, p, torch.tensor(y[ends], dtype=torch.long), torch.tensor(valid)


def recurrent_step(net, h, mask, history, slot=0):
    # Only joint training needs gradients through the first 12 blocks.
    # Dense inference can still amortize the first 12 blocks over many windows.
    if not net.use_graphs or not h.is_cuda:
        if torch.is_grad_enabled() and not net.frozen_core:
            h, mask = net.encode(h, mask)
        return net.step(h, mask, history)
    training = torch.is_grad_enabled()
    if not hasattr(net, "_graphs"):
        net._graphs = {}
    key = (len(h), training, slot if training else 0)
    if training and not history.requires_grad:
        history = history.requires_grad_()
    params = tuple(p for p in net.parameters() if p.requires_grad) if training else ()
    args = (h, mask, history, *params)
    if key not in net._graphs:

        def call(x, missing, prev, *weights):
            if training and not net.frozen_core:
                x, missing = net.encode(x, missing)
            result, state = net.step(x, missing, prev)
            return result["logits"], result["applicability_logit"], state

        if training:
            net._graphs[key] = torch.cuda.make_graphed_callables(
                call,
                (
                    h.clone(),
                    mask.clone(),
                    history.detach().clone().requires_grad_(),
                    *params,
                ),
                num_warmup_iters=2,
                allow_unused_input=True,
            )
        else:
            static = tuple(t.clone() for t in args)
            stream = torch.cuda.Stream()
            stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(stream):
                for _ in range(2):
                    call(*static)
            torch.cuda.current_stream().wait_stream(stream)
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                outputs = call(*static)

            def replay(*inputs):
                for v, data in zip(static, inputs):
                    v.copy_(data)
                graph.replay()
                return outputs

            net._graphs[key] = replay
    logits, valid, state = net._graphs[key](*args)
    return dict(logits=logits.clone(), applicability_logit=valid.clone()), state.clone()


def batch_pass(net, batch, optimizer=None, verify=False, width=1):
    with torch.set_grad_enabled(optimizer is not None):
        return _batch_pass(net, batch, optimizer, verify, width)


def _batch_pass(net, batch, optimizer, verify, width):
    device = next(net.parameters()).device
    tensors = [pad_sequence(items).to(device) for items in zip(*batch)]
    f, p, y, valid = tensors[:4]
    records = y.size(1)
    previous = None
    if width > 1:
        # End padding is only for the final, possibly incomplete 5 ms tick.
        pad = (-len(y)) % width

        def pack(tensor):
            if pad:
                tensor = torch.cat((tensor, tensor.new_zeros((pad, *tensor.shape[1:]))))
            return tensor.reshape(-1, width * records, *tensor.shape[2:])

        f, p, y, valid, stable = map(pack, tensors)
    T, B = y.shape
    plain = isinstance(net, PlainH123)
    if plain or (optimizer is not None and not net.frozen_core):
        h, mask = f, p
    else:
        h, mask = zip(
            *(
                net.encode(x, z)
                for x, z in zip(f.flatten(0, 1).split(512), p.flatten(0, 1).split(512))
            )
        )
        h = torch.cat(h).view(T, B, 5, 128)
        mask = torch.cat(mask).view(T, B, 5)
    history = None if plain else f.new_zeros(B, 4, 195)
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    losses = []
    totals = f.new_zeros(6)
    n_valid = valid.sum().clamp_min(1)
    for t in range(T):
        if plain:
            # Evaluate all windows in one loss block together, preserving the
            # same time order, masks and gradient boundaries as in stable.
            if t % 5 == 0:
                block = net(f[t:t+5].flatten(0,1), p[t:t+5].flatten(0,1))
            offset = (t % 5) * B
            out = {k: block[k][offset:offset+B] for k in ("logits", "applicability_logit")}
        else:
            out, history = recurrent_step(net, h[t], mask[t], history, t % 5)
        if verify and t in (0, 4, 10):
            ref = net.head(
                net.base(
                    f[t].transpose(1, 2),
                    mode="features",
                    provenance=p[t].transpose(1, 2),
                )["features"]
            )
            for key in ("logits", "applicability_logit"):
                torch.testing.assert_close(out[key], ref[key], rtol=1e-4, atol=1e-4)
        losses.append(
            torch.cat((out["logits"], out["applicability_logit"][:, None]), 1)
        )
        if (t + 1) % 5 == 0 or t + 1 == T:
            start = t + 1 - len(losses)
            logits = torch.cat(losses)
            target = y[start : t + 1].flatten()
            active = valid[start : t + 1].flatten()
            loss = pdr_combined_loss(
                dict(logits=logits[:, :2], applicability_logit=logits[:, 2]),
                dict(
                    target_class=target.clamp_min(0),
                    target_applicable=target >= 0,
                    supervised_mask=active,
                ),
            )
            weighted = loss * active.sum()
            if width > 1:
                guard = stable[start : t + 1].reshape(-1, records)
                cost = sparse_switching_cost if plain and net.scattered else switching_cost
                variation, previous, edges = cost(
                    logits.reshape(-1, records, 3),
                    target.reshape(-1, records),
                    guard,
                    previous,
                )
                totals[3:] += torch.stack((variation.detach(), edges, guard.sum()))
                weighted = weighted + net.stability_weight * variation
            if optimizer:
                (weighted / n_valid).backward()
            if not plain:
                history = history.detach()
            losses.clear()
            pred = torch.where(logits[:, 2] >= 0, logits[:, :2].argmax(1), -999)
            totals[:3] += torch.stack(
                (
                    loss.detach() * active.sum(),
                    ((pred != target) & active).sum(),
                    active.sum(),
                )
            )
    if optimizer:
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0, error_if_nonfinite=True)
        optimizer.step()
    return totals.detach().cpu().numpy()


def sample_zones(records, rng, count, size):
    """Select independent runs of adjacent grid points. None means fixed validation."""
    candidates = []
    for record in records:
        _, _, _, _, tb, y, mask = record
        rate = tb.sampling_rate_hz
        shift = 0 if rng is None else int(rng.integers(max(1, round(rate / 1000))))
        ends, valid, stable = stable_grid(y, mask, rate, tb.spp, shift)
        starts = np.flatnonzero(np.convolve(valid.astype(int), np.ones(size, int),
                                             mode="valid") == size)
        if not len(starts):
            continue
        # Bias part of the training draw towards the vicinity of an expert edge.
        edges = np.flatnonzero(y[1:] != y[:-1]) + 1
        centers = ends[starts + size // 2]
        radius = round(rate * .050)
        near = starts[np.searchsorted(edges, centers - radius) !=
                      np.searchsorted(edges, centers + radius, side="right")]
        candidates.append((record, ends, stable, starts, near))
    if not candidates:
        raise ValueError("No supervised zones")
    if rng is not None:
        if count < len(candidates):
            raise ValueError("Increase samples_per_epoch for full record coverage")
        quota = np.full(len(candidates), count // len(candidates))
        quota[rng.permutation(len(candidates))[:count % len(candidates)]] += 1
    zones = []
    for i, (record, ends, stable, starts, near) in enumerate(candidates):
        if rng is None:
            # Fixed, non-overlapping validation zones, at most 256 points per file.
            spaced = []
            for start in starts:
                if not spaced or start >= spaced[-1] + size:
                    spaced.append(start)
            chosen = np.asarray(spaced)[np.linspace(0, len(spaced)-1,
                                      min(256 // size, len(spaced)), dtype=int)]
        else:
            n = quota[i]
            k = rng.binomial(n, .5) if len(near) else 0
            chosen = np.r_[rng.choice(near, k), rng.choice(starts, n-k)]
        idx = chosen[:, None] + np.arange(size)
        guard = stable[idx]
        guard[:, 0] = False  # Never compare different zones.
        samples = ends[idx].ravel()
        f, p = windows(record, samples)
        tensors = (f, p, torch.as_tensor(record[5][samples], dtype=torch.long),
                   torch.ones(len(samples), dtype=torch.bool), torch.from_numpy(guard.ravel()))
        zones.extend(zip(*(t.split(size) for t in tensors)))
    if rng is not None:
        rng.shuffle(zones)
    return zones


def sample_points(records, rng, count, size):
    """Random timestamps, grouped by record only for computing the loss."""
    candidates = []
    for record in records:
        _, _, _, _, tb, y, mask = record
        valid = np.flatnonzero(mask)
        valid = valid[valid >= 10 * tb.spp - 1]
        if not len(valid):
            continue
        edges = np.flatnonzero(y[1:] != y[:-1]) + 1
        radius = round(tb.sampling_rate_hz * .050)
        near = valid[np.searchsorted(edges, valid - radius) !=
                     np.searchsorted(edges, valid + radius, side="right")]
        candidates.append((record, valid, near, edges))
    if not candidates:
        raise ValueError("No supervised timestamps")
    if rng is not None:
        if count < len(candidates):
            raise ValueError("Increase samples_per_epoch for full record coverage")
        quota = np.full(len(candidates), count // len(candidates))
        quota[rng.permutation(len(candidates))[:count % len(candidates)]] += 1
    groups = []
    for i, (record, valid, near, edges) in enumerate(candidates):
        if rng is None:
            n = min(256, len(valid))
            samples = valid[np.linspace(0, len(valid)-1, n, dtype=int)]
        else:
            n = size * quota[i]
            k = min(len(near), rng.binomial(n, .5))
            focused = rng.choice(near, k, replace=False)
            pool = np.setdiff1d(valid, focused, assume_unique=True)
            rest = rng.choice(pool, min(len(pool), n-k), replace=False)
            extra = rng.choice(valid, n-k-len(rest))
            samples = np.sort(np.r_[focused, rest, extra])
        # No allowance for missed transitions elsewhere. Exclude even a brief
        # transition hidden between two equal expert labels on the sparse grid.
        segment = np.searchsorted(edges, samples, side="right")
        guard = np.r_[False, (np.diff(segment) == 0) & (np.diff(samples) > 0)]
        guard[::size] = False
        f, p = windows(record, samples)
        tensors = (f, p, torch.as_tensor(record[5][samples], dtype=torch.long),
                   torch.ones(len(samples), dtype=torch.bool), torch.from_numpy(guard))
        groups.extend(zip(*(t.split(size) for t in tensors)))
    if rng is not None:
        rng.shuffle(groups)
    return groups


def zone_epoch(net, records, optimizer, seed, smoke, verify, batch_size, label):
    size = net.zone_size
    sample = sample_points if net.scattered else sample_zones
    if optimizer is None:
        if not hasattr(net, "_validation_zones"):
            net._validation_zones = sample(records, None, 0, size)
        zones = net._validation_zones
    else:
        count = max(len(records), batch_size // size) if smoke else net.zone_points // size
        zones = sample(records, np.random.default_rng(seed), count, size)
    step = batch_size // size
    if smoke:
        zones = zones[:step]
    progress = ProgressReporter(label, (len(zones)+step-1)//step, "пак.")
    total = np.zeros(6)
    for i in range(0, len(zones), step):
        total += batch_pass(net, zones[i:i+step], optimizer, verify=verify and i==0, width=size)
        progress.update(i//step+1)
    progress.finish()
    return epoch_metrics(net, total, True)


def epoch(
    net,
    records,
    optimizer=None,
    seed=0,
    smoke=False,
    verify=False,
    *,
    batch_size,
    label,
):
    if isinstance(net, PlainH123):
        return zone_epoch(net, records, optimizer, seed, smoke, verify, batch_size, label)
    rng = np.random.default_rng(seed) if optimizer else None
    records = sorted(records, key=lambda r: len(r[5]) / r[4].sampling_rate_hz)
    fine = getattr(net, "stability_weight", None) is not None
    by_width = {}
    for record in records:
        width = lanes(record[4].sampling_rate_hz) if fine else 1
        by_width.setdefault(width, []).append(record)
    groups = [
        (width, rows[i : i + batch_size])
        for width, rows in by_width.items()
        for i in range(0, len(rows), batch_size)
    ]
    if rng:
        rng.shuffle(groups)
    progress = ProgressReporter(label, len(groups), "пак.")
    progress.update(0)
    total = np.zeros(6)
    for i, (width, group) in enumerate(groups):
        batch = [sequence(r, rng, smoke, fine) for r in group]
        total += batch_pass(
            net, batch, optimizer, verify=verify and i == 0, width=width
        )
        progress.update(i + 1)
    progress.finish()
    return epoch_metrics(net, total, fine)


def epoch_metrics(net, total, fine):
    if not total[2]:
        raise ValueError("No supervised positions")
    result = dict(
        loss=total[0] / total[2], state_error=total[1] / total[2], points=int(total[2])
    )
    if fine:
        result.update(
            classification_loss=result["loss"],
            variation=total[3] / total[2],
            stable_switches=int(total[4]),
            stable_pairs=int(total[5]),
        )
        result["loss"] += net.stability_weight * result["variation"]
    return result


@torch.no_grad()
def dense(net, record):
    # Independent offsets modulo 5 ms. Each lane has its own exact 5/20 ms history.
    tb, y = record[4:6]
    step = round(tb.sampling_rate_hz * 0.005)
    longer = round(tb.sampling_rate_hz * 0.020)
    ends = np.arange(tb.spp - 1, len(y))
    f, p = windows(record, ends)
    device = next(net.parameters()).device
    if isinstance(net, PlainH123):
        parts = []
        for x, z in zip(f.split(512), p.split(512)):
            out = net(x.to(device), z.to(device))
            parts.append(torch.stack((out["logits"].softmax(1)[:, 1],
                                      out["applicability_logit"].sigmoid()), 1))
        probs = torch.cat(parts).cpu().numpy()
        pred = np.full(len(y), -1)
        pred[ends] = np.where(probs[:, 1] >= .5, (probs[:, 0] > .5).astype(int), -1)
        return pred, probs
    cache = f.new_zeros(longer + len(ends), 195, device=device)
    offset = longer
    answers = []
    for x, z in zip(f.split(step * 8), p.split(step * 8)):
        h, m = net.encode(x.to(device), z.to(device))
        for a, b in zip(h.split(step), m.split(step)):
            n = len(a)
            hist = torch.stack(
                [
                    cache[offset - l : offset - l + n]
                    for l in (longer, step, step, step)
                ],
                1,
            )
            _, history = (
                recurrent_step(net, a, b, hist) if n == step else net.step(a, b, hist)
            )
            cache[offset : offset + n] = history[:, -1]
            offset += n
            answers.append(history[:, -1, 192:194])
    probs = torch.cat(answers).cpu().numpy()
    pred = np.full(len(y), -1)
    pred[ends] = np.where(probs[:, 1] >= 0.5, (probs[:, 0] > 0.5).astype(int), -1)
    return pred, probs


def summarize(folder, rows, base_hash, action):
    from scripts.phase5_experiments.review_pdr_analysis_results import (
        _summarize_engineering,
    )

    kind = "rtds" if action == "rtds" else "expert"
    original = (
        "nn_expert_snapshot_5_h123_deep24_phase_last"
        if kind == "rtds"
        else "nn_snapshot_5_h123_deep24_phase"
    )
    paired = []
    for path in sorted(
        (DATA / "pdr_engineering_review_phase" / kind / "full/records").glob("*.json")
    ):
        for item in json.loads(path.read_text(encoding="utf8"))["rows"]:
            if item["algorithm"] != original:
                continue
            name = (
                item["record"] + "_S" + str(item["section"])
                if kind == "rtds"
                else item["source"] + "_" + str(int(item["record"].split("_")[-1]))
            )
            if name in rows:
                paired.extend(
                    [
                        dict(item, algorithm="base"),
                        dict(item, algorithm="memory", metrics=rows[name]),
                    ]
                )
    if len(paired) != 2 * len(rows) or len(rows) != (200 if kind == "rtds" else 54):
        raise ValueError("Incomplete paired data, check pdr_engineering_review_phase")
    summary = _summarize_engineering(paired, 2000)
    summary["base_sha256"] = base_hash
    if folder.parent.name.endswith("_plain_stable"):
        summary["experiment"] = "plain_stable"
        summary["memory"] = "Plain H123-D24 with stability loss, no feedback"
    summary["stable_switches"] = {
        source: {
            key: sum(
                row["metrics"]["stability"]["stable_switches"]
                for row in paired
                if row["source"] == source and row["algorithm"] == key
            )
            for key in ("base", "memory")
        }
        for source in summary["by_source"]
    }
    (folder / "summary.json").write_text(
        json.dumps(summary, ensure_ascii=False), encoding="utf8"
    )


def gallery(folder, action, comtrade):
    from scripts.visualization.pdr_memory_gallery import build_gallery

    records = json.loads((folder / "records.json").read_text(encoding="utf8"))
    build_gallery(DATA, folder, records, action == "rtds", comtrade)


def _check_resume_config(saved, current):
    # Порог ранней остановки можно менять без изменения шага обучения.
    changed = [
        key for key in sorted(saved.keys() | current.keys())
        if key != "patience"
        and (key not in saved or key not in current or saved[key] != current[key])
    ]
    if changed:
        details = ", ".join(
            f"{key} (было {saved.get(key)!r}, сейчас {current.get(key)!r})"
            for key in changed
        )
        raise ValueError(f"Настройки запуска и контрольной точки различаются: {details}")


def run(
    action,
    *,
    resume,
    epochs,
    batch_size,
    learning_rate,
    weight_decay,
    device,
    use_graphs,
    make_gallery,
    comtrade,
    gallery_epoch,
    experiment="joint",
    checkpoint="latest",
    stability_weight=0.25,
    patience=10,
    zone_size=8,
    zone_points=20000,
    scattered=True,
):
    if experiment not in ("joint", "frozen", "stable", "control", "plain_stable"):
        raise ValueError(experiment)
    directory = (
        OUT if experiment == "joint" else OUT.with_name(OUT.name + "_" + experiment)
    )
    plain = experiment == "plain_stable"
    if plain:
        suffix = "_random_plain_stable" if scattered else "_plain_stable"
        directory = BASE.with_name(BASE.name + suffix)
    fine = experiment in ("stable", "control", "plain_stable")
    source = BASE.with_name(BASE.name.replace("expert", "weak")) if fine else BASE
    if fine:
        if experiment == "control":
            stability_weight = 0.0
        if not np.isfinite(stability_weight) or stability_weight < 0 or patience < 0:
            raise ValueError("Проверьте STABILITY_WEIGHT и PATIENCE")
    checkpoint = str(checkpoint)
    if checkpoint not in ("latest", "best") and not checkpoint.isdecimal():
        raise ValueError(checkpoint)

    if action == "train" and not resume and (directory / "memory_config.json").exists():
        raise ValueError("Каталог уже занят. Проверьте журнал перед продолжением.")
    if action not in ("train", "smoke", "validation", "rtds", "gallery"):
        raise ValueError(f"Неизвестный ACTION: {action}")
    if action == "gallery":
        found = False
        for kind in ("validation", "rtds"):
            folder = directory / f"{kind}_{gallery_epoch}"
            if (folder / "summary.json").exists():
                gallery(folder, kind, comtrade)
                found = True
            else:
                print(f"Нет готовой статистики в {folder}")
        if not found:
            raise FileNotFoundError(
                "Проверьте GALLERY_EPOCH и запустите validation или rtds"
            )
        return
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if batch_size < 1 or epochs < 1:
        raise ValueError("Проверьте BATCH_SIZE и EPOCHS")

    torch.manual_seed(42)
    torch.set_num_threads(2)
    variant = "без памяти" if plain else "с памятью"
    print(f"РНМ H123-D24 {variant} | {action} | {device} | {directory}", flush=True)
    net = load_model(device, use_graphs, source, plain=plain)
    if experiment == "frozen":
        net.freeze_core()
    if fine:
        net.stability_weight = stability_weight
        if (
            torch.load(
                source / "latest_checkpoint.pt", map_location="cpu", weights_only=False
            )["epoch"]
            != 300
        ):
            raise ValueError("Ожидались веса 300-й эпохи обучения с учителем")
    params = [p for p in net.parameters() if p.requires_grad]
    print(f"Обучаемых параметров {sum(p.numel() for p in params):,}", flush=True)
    best = float("inf")
    config = dict(
        experiment=experiment,
        batch_size=batch_size,
        learning_rate=learning_rate,
        weight_decay=weight_decay,
        source=source.name,
    )
    if plain:
        if not (2 <= zone_size <= 256 and batch_size % zone_size == 0
                and zone_points > 0 and zone_points % batch_size == 0):
            raise ValueError("Check ZONE_SIZE, BATCH_SIZE and SAMPLES_PER_EPOCH")
        net.scattered = scattered
        net.zone_points, net.zone_size = zone_points, zone_size
        config.update(scattered=scattered, zone_size=zone_size, zone_points=zone_points,
                      cosine_epochs=epochs, eta_min=1e-6)
    stale = 0
    if fine:
        config.update(
            stability_weight=stability_weight, guard_ms=5, step_ms=None if plain and scattered else 1, patience=patience
        )
    base_hash = hashlib.sha256(
        (source / "latest_checkpoint.pt").read_bytes()
    ).hexdigest()
    opt = torch.optim.AdamW(params, lr=learning_rate, weight_decay=weight_decay)
    if plain:
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs, eta_min=1e-6)
    path = directory / "latest.pt"
    if action in ("validation", "rtds"):
        path = directory / (
            f"epoch_{int(checkpoint):03}.pt"
            if checkpoint.isdecimal()
            else checkpoint + ".pt"
        )
    start = 1
    if action in ("validation", "rtds") or (resume and action == "train"):
        ck = torch.load(path, map_location=device, weights_only=True)
        if ck["base"] != base_hash:
            raise ValueError("Base weights changed")
        if "model" not in ck:
            raise ValueError(
                "Expected full-model checkpoint, found adapter-only weights"
            )
        net.load_state_dict(ck["model"])
        if action == "train":
            _check_resume_config(ck.get("run_config", config), config)
            opt.load_state_dict(ck["optimizer"])
            if plain:
                scheduler.load_state_dict(ck["scheduler"])
            best = ck.get("best_loss", best)
            stale = ck.get("stale", 0)
        start = ck["epoch"] + 1
    if action in ("validation", "rtds"):
        net.eval()
        folder = directory / f"{action}_{start-1}"
        folder.mkdir(parents=True, exist_ok=True)
        rows = {}
        progress = ProgressReporter(
            f"РНМ {action}, эпоха {start-1}",
            54 if action == "validation" else 200,
            "зап.",
        )
        progress.update(0)
        for rec in expert("validation") if action == "validation" else rtds():
            name, _, _, _, tb, y, _ = rec
            pred, probs = dense(net, rec)
            np.savez_compressed(
                folder / (name + ".npz"),
                prediction=pred,
                probabilities=probs,
                samples=np.arange(tb.spp - 1, len(y)),
                truth=y,
            )
            rows[name] = temporal_metrics(
                np.maximum(y, -1), pred, tb.sampling_rate_hz, startup_samples=tb.spp - 1
            )
            progress.update(len(rows))
        progress.finish()
        (folder / "records.json").write_text(
            json.dumps(rows, ensure_ascii=False), encoding="utf8"
        )
        # The paired baseline in the gallery is the expert model even when
        # training started from the 300th weak epoch.
        baseline_hash = hashlib.sha256(
            (BASE / "latest_checkpoint.pt").read_bytes()
        ).hexdigest()
        summarize(folder, rows, baseline_hash, action)
        (folder / "evaluated.json").write_text(
            json.dumps(
                dict(
                    experiment=experiment,
                    epoch=start - 1,
                    initial_sha256=base_hash,
                    checkpoint_sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
                ),
                indent=2,
            ),
            encoding="utf8",
        )
        print(folder / "summary.json", flush=True)
        if make_gallery:
            gallery(folder, action, comtrade)
        return
    smoke = action == "smoke"
    if not smoke:
        if action != "train" or (path.exists() and not resume):
            raise ValueError("Check action / resume")
        directory.mkdir(exist_ok=True)
        (directory / "memory_config.json").write_text(
            json.dumps(dict(**config, epochs=epochs, base_sha256=base_hash), indent=2),
            encoding="utf8",
        )
    if not smoke and start > epochs:
        print(f"Уже завершено {start-1} эпох. Цель — {epochs}.")
        return
    print(
        f"Загрузка экспертных записей | пакет {batch_size} | lr {opt.param_groups[0]['lr']:.2g}",
        flush=True,
    )
    train = list(expert("train", (batch_size + 1) // 2 if smoke else None))
    if smoke:
        train = train[:batch_size]
    val = list(expert("validation", 1 if smoke else None))
    print(f"Обучение — {len(train)} записей, проверка — {len(val)}", flush=True)
    if smoke and net.frozen_core:
        frozen = {
            k: v.detach().clone()
            for k, v in net.state_dict().items()
            if not k.startswith("adapter.")
        }
    if smoke:
        net.eval()
        with torch.no_grad():
            epoch(
                net,
                val,
                smoke=True,
                verify=True,
                batch_size=batch_size,
                label="Проверка исходных выходов",
            )
    target = 1 if smoke else epochs
    for n in range(start, target + 1):
        t = time.monotonic()
        # Independent dropout masks create artificial changes between lanes.
        # Evaluation mode keeps gradients enabled for all weights in fine mode.
        net.train(not fine)
        metrics = epoch(
            net,
            train,
            opt,
            42 + n,
            smoke,
            batch_size=batch_size,
            label=f"РНМ {n}/{target} обучение",
        )
        net.eval()
        with torch.no_grad():
            check = epoch(
                net,
                val,
                smoke=smoke,
                batch_size=batch_size,
                label=f"РНМ {n}/{target} проверка",
            )
        # Same selection criterion for the fine-grid control and penalty runs.
        selection = check.get("classification_loss", check["loss"])
        row = dict(
            epoch=n, train=metrics, validation=check, seconds=time.monotonic() - t
        )
        if plain:
            row["learning_rate"] = opt.param_groups[0]["lr"]
            print(f"Шаг AdamW {row['learning_rate']:.6g} | точек {metrics['points']}")
            scheduler.step()
        if fine:
            row["selection_loss"] = selection

        print(
            f"Эпоха {n}/{target} | обучение / проверка | loss {metrics['loss']:.5f} / {check['loss']:.5f} | "
            f"ошибка {metrics['state_error']:.2%} / {check['state_error']:.2%} | {row['seconds']:.1f} с",
            flush=True,
        )
        if fine:
            print(
                f"Проверка | основная потеря {check['classification_loss']:.6f} | вариация {check['variation']:.6f} | смены {check['stable_switches']}/{check['stable_pairs']}",
                flush=True,
            )
        if smoke:
            if net.frozen_core:
                assert not net.base.training and not net.head.training
                for k, v in frozen.items():
                    torch.testing.assert_close(net.state_dict()[k], v, rtol=0, atol=0)
            for part in (
                (net.adapter[-1],)
                if net.frozen_core
                else (
                    net.base.encoder_blocks[0],
                    net.base.encoder_blocks[-1],
                    net.head.class_head,
                    net.head.applicability_head,
                    *((net.adapter[-1],) if not plain else ()),
                )
            ):
                assert any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in part.parameters()
                )
            if not plain:
                assert net.adapter[-1].weight.abs().sum() > 0
        else:
            improved = selection < best
            best = min(selection, best)
            stale = 0 if improved else stale + 1
            tmp = directory / "latest.tmp"
            torch.save(
                dict(
                    base=base_hash,
                    best_loss=float(best),
                    stale=stale,
                    run_config=config,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    **({"scheduler": scheduler.state_dict()} if plain else {}),
                    epoch=n,
                ),
                tmp,
            )
            tmp.replace(path)
            for filename in (["best.pt"] if improved else []) + (
                [f"epoch_{n:03}.pt"] if n % 10 == 0 else []
            ):
                shutil.copyfile(path, tmp)
                tmp.replace(directory / filename)
            with (directory / "history.jsonl").open("a") as log:
                print(json.dumps(row), file=log)
            if fine and patience and stale >= patience:
                print(f"Ранняя остановка, {stale} эпох без улучшения", flush=True)
                break

    print(
        "Проверка пройдена, веса не сохранялись." if smoke else f"Сохранено: {path}",
        flush=True,
    )


def run_manual():
    """Настройки ручного запуска через F5."""
    # Режимы: smoke — короткая проверка, train — обучение выбранного варианта.
    # validation — экспертные записи, rtds — обе секции, gallery — повторный экспорт.
    ACTION = "train"
    # stable — обучение со штрафом за переключения, control — без штрафа.
    EXPERIMENT = "plain_stable"  # frozen — этап 3, joint — прежнее совместное обучение
    CHECKPOINT = "latest"  # Только для validation/rtds после обучения.
    RESUME = False  # True — продолжить с latest.pt после прерывания.
    EPOCHS = 100  # Целевая эпоха с учётом уже пройденных.
    BATCH_SIZE = 32  # Четыре группы по восемь точек.
    SCATTERED = True  # Случайные точки по всей записи. False — соседние точки.
    ZONE_SIZE = 8
    SAMPLES_PER_EPOCH = 20_000
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    DEVICE = "cuda"  # auto | cuda | cpu
    USE_GRAPHS = True  # Ускорение CUDA. При несовместимости выбрать False.

    # После validation и rtds. Исходная разметка остаётся в своих каталогах.
    MAKE_GALLERY = True  # PNG, index.html и index.csv
    EXPORT_COMTRADE = True  # Дополнительно копии CFG/DAT с ответами РНМ.
    GALLERY_EPOCH = EPOCHS  # Только для gallery, без повторного расчёта сети.

    # plain_stable — обычная H123-D24 без памяти со штрафом.
    # Для plain_stable, stable и control. Обе серии начинают с 300-й эпохи учителя.
    FINE_BATCH_SIZE = 8  # пять временных позиций каждой записи считаются параллельно
    FINE_LEARNING_RATE = 2e-5
    STABILITY_WEIGHT = 0.25  # control автоматически использует ноль
    PATIENCE = 0  # ранняя остановка, 0 отключает её
    parser = argparse.ArgumentParser()
    parser.add_argument("--experiment", default=EXPERIMENT)
    parser.add_argument("--action", default=ACTION)
    parser.add_argument("--checkpoint", default=CHECKPOINT)
    parser.add_argument("--resume", action="store_true", default=RESUME)
    parser.add_argument("--device", default=DEVICE)
    args = parser.parse_args()
    fine = args.experiment in ("stable", "control")
    run(
        action=args.action,
        experiment=args.experiment,
        checkpoint=args.checkpoint,
        resume=args.resume,
        epochs=EPOCHS,
        zone_size=ZONE_SIZE,
        zone_points=SAMPLES_PER_EPOCH,
        scattered=SCATTERED,
        batch_size=FINE_BATCH_SIZE if fine else BATCH_SIZE,
        learning_rate=FINE_LEARNING_RATE if fine else LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        device=args.device,
        patience=PATIENCE,
        stability_weight=STABILITY_WEIGHT,
        use_graphs=USE_GRAPHS,
        make_gallery=MAKE_GALLERY,
        comtrade=EXPORT_COMTRADE,
        gallery_epoch=GALLERY_EPOCH,
    )


if __name__ == "__main__":
    run_manual()
