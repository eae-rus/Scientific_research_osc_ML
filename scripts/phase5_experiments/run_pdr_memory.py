"""F5: causal expert adaptation and paired validation of phase H123-D24."""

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
from osc_tools.pdr.pdr_trainer import pdr_combined_loss
from osc_tools.pdr.temporal_metrics import temporal_metrics
from scripts.phase5_experiments.evaluate_pdr_expert_holdout import _config_from_json
from scripts.phase5_experiments.run_phase5_pdr_training import _build_model
from scripts.visualization.generate_pdr_article_figures import _record_spectral_cache

from scripts.phase5_experiments.progress import ProgressReporter

DATA = ROOT / "data/phase5"
BASE = ROOT / "experiments/phase5/pdr_expert_snapshot_5_stride5_h123_deep24_phase"
OUT = BASE.with_name(BASE.name + "_memory")


def load_model(device, use_graphs=True):
    cfg = _config_from_json(BASE / "config.json")
    model, head, _ = _build_model(cfg, None, BASE / "latest_checkpoint.pt")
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


def sequence(record, rng=None, smoke=False):
    name, _, _, _, tb, y, mask = record
    shift = 0 if rng is None else rng.integers(int(tb.sampling_rate_hz * 0.001) + 1)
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
    # Training receives raw windows so each graph includes all 24 blocks.
    # Dense inference can still amortize the first 12 blocks over many windows.
    if not net.use_graphs or not h.is_cuda:
        if torch.is_grad_enabled():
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
            if training:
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


def batch_pass(net, batch, optimizer=None, verify=False):
    with torch.set_grad_enabled(optimizer is not None):
        return _batch_pass(net, batch, optimizer, verify)


def _batch_pass(net, batch, optimizer, verify):
    device = next(net.parameters()).device
    f, p, y, valid = [pad_sequence(items).to(device) for items in zip(*batch)]
    T, B = y.shape
    if optimizer is not None:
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
    history = f.new_zeros(B, 4, 195)
    if optimizer:
        optimizer.zero_grad(set_to_none=True)
    losses = []
    for t in range(T):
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
            if optimizer:
                (loss * active.sum() / valid.sum().clamp_min(1)).backward()
            history = history.detach()
            losses.clear()
            if start == 0:
                totals = logits.new_zeros(3)
            pred = torch.where(logits[:, 2] >= 0, logits[:, :2].argmax(1), -999)
            totals += torch.stack(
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
    rng = np.random.default_rng(seed) if optimizer else None
    records = sorted(records, key=lambda r: len(r[5]) / r[4].sampling_rate_hz)
    groups = [records[i : i + batch_size] for i in range(0, len(records), batch_size)]
    if rng:
        rng.shuffle(groups)
    progress = ProgressReporter(label, len(groups), "пак.")
    progress.update(0)
    total = np.zeros(3)
    for i, group in enumerate(groups):
        batch = [sequence(r, rng, smoke) for r in group]
        total += batch_pass(net, batch, optimizer, verify=verify and i == 0)
        progress.update(i + 1)
    progress.finish()
    if not total[2]:
        raise ValueError("No supervised positions")
    return dict(
        loss=total[0] / total[2], state_error=total[1] / total[2], points=int(total[2])
    )


@torch.no_grad()
def dense(net, record):
    # Independent offsets modulo 5 ms. Each lane has its own exact 5/20 ms history.
    tb, y = record[4:6]
    step = round(tb.sampling_rate_hz * 0.005)
    longer = round(tb.sampling_rate_hz * 0.020)
    ends = np.arange(tb.spp - 1, len(y))
    f, p = windows(record, ends)
    device = next(net.parameters()).device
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
):
    if action not in ("train", "smoke", "validation", "rtds", "gallery"):
        raise ValueError(f"Неизвестный ACTION: {action}")
    if action == "gallery":
        found = False
        for kind in ("validation", "rtds"):
            folder = OUT / f"{kind}_{gallery_epoch}"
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
    print(f"РНМ H123-D24 с памятью | {action} | {device} | {OUT}", flush=True)
    net = load_model(device, use_graphs)
    base_hash = hashlib.sha256((BASE / "latest_checkpoint.pt").read_bytes()).hexdigest()
    opt = torch.optim.AdamW(
        net.parameters(), lr=learning_rate, weight_decay=weight_decay
    )
    path = OUT / "latest.pt"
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
        opt.load_state_dict(ck["optimizer"])
        start = ck["epoch"] + 1
    if action in ("validation", "rtds"):
        net.eval()
        folder = OUT / f"{action}_{start-1}"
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
        summarize(folder, rows, base_hash, action)
        print(folder / "summary.json", flush=True)
        if make_gallery:
            gallery(folder, action, comtrade)
        return
    smoke = action == "smoke"
    if not smoke:
        if action != "train" or (path.exists() and not resume):
            raise ValueError("Check action / resume")
        OUT.mkdir(exist_ok=True)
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
        net.train()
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
        row = dict(
            epoch=n, train=metrics, validation=check, seconds=time.monotonic() - t
        )
        print(
            f"Эпоха {n}/{target} | обучение / проверка | loss {metrics['loss']:.5f} / {check['loss']:.5f} | "
            f"ошибка {metrics['state_error']:.2%} / {check['state_error']:.2%} | {row['seconds']:.1f} с",
            flush=True,
        )
        if smoke:
            for part in (
                net.base.encoder_blocks[0],
                net.base.encoder_blocks[-1],
                net.head.class_head,
                net.head.applicability_head,
                net.adapter[-1],
            ):
                assert any(
                    p.grad is not None and p.grad.abs().sum() > 0
                    for p in part.parameters()
                )
            assert net.adapter[-1].weight.abs().sum() > 0
        else:
            tmp = OUT / "latest.tmp"
            torch.save(
                dict(
                    base=base_hash,
                    model=net.state_dict(),
                    optimizer=opt.state_dict(),
                    epoch=n,
                ),
                tmp,
            )
            tmp.replace(path)
            with (OUT / "history.jsonl").open("a") as log:
                print(json.dumps(row), file=log)

    print(
        "Проверка пройдена, веса не сохранялись." if smoke else f"Сохранено: {path}",
        flush=True,
    )


def run_manual():
    """Настройки ручного запуска через F5."""
    # Режимы: smoke — короткая проверка, train — совместное дообучение.
    # validation — экспертные записи, rtds — обе секции, gallery — повторный экспорт.
    ACTION = "gallery"
    RESUME = False  # True — продолжить с latest.pt после прерывания.
    EPOCHS = 100  # Целевая эпоха с учётом уже пройденных.
    BATCH_SIZE = 32  # Число осциллограмм в пакете.
    LEARNING_RATE = 1e-4
    WEIGHT_DECAY = 1e-4
    DEVICE = "auto"  # auto | cuda | cpu
    USE_GRAPHS = True  # Ускорение CUDA. При несовместимости выбрать False.

    # После validation и rtds. Исходная разметка остаётся в своих каталогах.
    MAKE_GALLERY = True  # PNG, index.html и index.csv
    EXPORT_COMTRADE = True  # Дополнительно копии CFG/DAT с ответами РНМ.
    GALLERY_EPOCH = EPOCHS  # Только для gallery, без повторного расчёта сети.

    run(
        action=ACTION,
        resume=RESUME,
        epochs=EPOCHS,
        batch_size=BATCH_SIZE,
        learning_rate=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
        device=DEVICE,
        use_graphs=USE_GRAPHS,
        make_gallery=MAKE_GALLERY,
        comtrade=EXPORT_COMTRADE,
        gallery_epoch=GALLERY_EPOCH,
    )


if __name__ == "__main__":
    run_manual()
