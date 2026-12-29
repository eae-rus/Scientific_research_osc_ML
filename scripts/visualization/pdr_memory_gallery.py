"""Галерея по сохранённым решениям РНМ. Повторный расчёт сети не требуется."""

import csv
import html
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_agg import FigureCanvasAgg

from osc_tools.pdr.expert_labels import read_comtrade_1999_ascii, _read_text
from scripts.phase5_experiments.analyze_pdr_returns import measure
from scripts.phase5_experiments.progress import ProgressReporter


def export_copy(cfg, target, states):
    """Сохранить все исходные поля ASCII, дописать пары FWD/VALID."""
    if target.resolve() == cfg.resolve():
        raise ValueError("Нельзя менять исходную разметку")
    lines = cfg.read_bytes().splitlines()
    _, a, d = lines[1].split(b",")
    na, nd = int(a.strip()[:-1]), int(d.strip()[:-1])
    if lines[-2].strip().upper() != b"ASCII":
        raise ValueError(cfg)
    headers = []
    columns = []
    for key, state in states.items():
        for suffix, values in (("FWD", state == 1), ("VALID", state >= 0)):
            columns.append(values)
            headers.append(f"{nd+len(columns)},{key}__{suffix},,,0".encode())
    lines[2 + na + nd : 2 + na + nd] = headers
    nd += len(headers)
    lines[1] = f"{na+nd},{na}A,{nd}D".encode()
    dat = target.with_suffix(".dat")
    with cfg.with_suffix(".dat").open("rb") as src, dat.open("wb") as dst:
        for line, values in zip(src, np.stack(columns, axis=1), strict=True):
            dst.write(
                line.rstrip()
                + b","
                + b",".join(b"1" if v else b"0" for v in values)
                + b"\r\n"
            )
    target.write_bytes(b"\r\n".join(lines) + b"\r\n")


def plot(path, cfg, rec, section, y, base, pred, first, label="С памятью"):
    t = np.arange(len(y)) / rec.sample_rate_hz
    fig = Figure(figsize=(15, 7), layout="constrained")
    FigureCanvasAgg(fig)
    axes = fig.subplots(
        5, 1, sharex=True, gridspec_kw={"height_ratios": [2, 2, 1, 1, 1]}
    )
    fig.suptitle(
        f"{path.stem}     Н — неприменимо, О — обратное, П — прямое направление.   Красным выделены расхождения с экспертом"
    )
    rows = list(csv.reader(_read_text(cfg).splitlines()))[2 : 2 + len(rec.analog)]
    if section:
        start = 9 * (section - 1)
        groups = (rows[start : start + 3], rows[start + 6 : start + 9])
    else:
        groups = [
            [r for r in rows if r[1].strip() in names]
            for names in (("IA", "IB", "IC"), ("UA", "UB", "UC", "UAB", "UBC", "UCA"))
        ]
    for ax, group, label in zip(axes[:2], groups, ("Ток", "Напряжение")):
        for i, r in enumerate(group):
            name = r[1].strip()
            ax.plot(
                t,
                rec.analog[name] * float(r[5]) + float(r[6]),
                lw=0.65,
                label="ABC"[i] if section else name,
            )
        if group:
            ax.legend(loc="upper right", ncol=3, fontsize=8)
            ax.set_ylabel(label + ", " + group[0][4].strip())
    for ax, z, label in zip(
        axes[2:], (y, base, pred), ("Эксперт", "H123-D24", label)
    ):
        k = 0 if label == "Эксперт" else first
        ax.step(t[k:], z[k:], where="post", lw=1.1, color="#124869")
        if k:
            ax.axvspan(0, t[k], color="#e0e5ea")
            # Интервал в один отсчёт также должен иметь ненулевую ширину.
            edges = np.flatnonzero(np.diff(np.r_[0, z[k:] != y[k:], 0])) + k
            spans = np.column_stack((edges[::2], edges[1::2] - edges[::2]))
            ax.broken_barh(
                spans / rec.sample_rate_hz,
                (-1.3, 2.6),
                facecolors="#eb674c",
                alpha=0.35,
            )
        ax.set(yticks=[-1, 0, 1], yticklabels=["Н", "О", "П"], ylim=(-1.3, 1.3))
        ax.set_ylabel(label, rotation=0, ha="right", va="center", labelpad=12)
    for ax in axes:
        ax.grid(alpha=0.23)
        ax.set_xlim(0, len(y) / rec.sample_rate_hz)
    axes[-1].set_xlabel("Время, с")
    fig.savefig(path, dpi=125)
    fig.clear()


def build_gallery(data, folder, records, rtds, comtrade):
    plain = folder.parent.name.endswith("_plain_stable")
    label = "Без памяти, штраф" if plain else "С памятью"
    tag = "plain_stable" if plain else "memory"
    out = folder / "gallery"
    out.mkdir(parents=True, exist_ok=True)
    progress = ProgressReporter(f"Галерея {folder.name}", len(records), "зап.")
    rows = []
    for name in sorted(records):
        if rtds:
            stem, number = name.rsplit("_S", 1)
            section = int(number)
            cfg = data / "pdr_rtds_review_phase" / (stem + ".cfg")
            prefix = f"S{section}__"
        else:
            source, rid = name.rsplit("_", 1)
            stem = f"{source}__record_{int(rid):05d}"
            (cfg,) = (data / "pdr_manual_labels").rglob(stem + ".cfg")
            section, prefix = None, ""
        rec = read_comtrade_1999_ascii(cfg)
        with np.load(folder / (name + ".npz")) as z:
            y, pred, samples = (
                np.maximum(z["truth"].astype(int), -1),
                z["prediction"],
                z["samples"],
            )
        first = int(samples[0])
        np.testing.assert_array_equal(samples, np.arange(first, rec.n_samples))

        def state(key):
            return np.where(
                rec.digital[key + "__VALID"], rec.digital[key + "__FWD"].astype(int), -1
            )

        np.testing.assert_array_equal(y, state(prefix + "expert"))
        if rtds:
            base = state(prefix + "nn_expert_snapshot_5_h123_deep24_phase_last")
        else:
            with np.load(
                data
                / "pdr_expert_gallery_phase"
                / "validation"
                / source
                / (stem + ".npz")
            ) as old:
                key = "snapshot_5_h123_deep24_phase__"
                np.testing.assert_array_equal(old[key + "samples"], samples)
                base = np.full(len(y), -1)
                base[samples] = np.where(
                    old[key + "probability_valid"] >= 0.5,
                    old[key + "direction"].astype(int),
                    -1,
                )
        plot(out / (name + ".png"), cfg, rec, section, y, base, pred, first, label)
        if comtrade and section != 1:
            if rtds:
                with np.load(folder / (stem + "_S1.npz")) as z:
                    tracks = {
                        f"S1__H123_{tag}": z["prediction"],
                        f"S2__H123_{tag}": pred,
                    }
            else:
                tracks = {"H123_base": base, f"H123_{tag}": pred}
            export_copy(cfg, out / (stem + ".cfg"), tracks)
        errors = [
            1000 * np.count_nonzero(z[first:] != y[first:]) / rec.sample_rate_hz
            for z in (base, pred)
        ]
        returns = [measure(y, z, rec.sample_rate_hz)[2] for z in (base, pred)]
        rows.append((name, stem, *errors, *returns))
        progress.update(len(rows))
    progress.finish()
    rows.sort(key=lambda r: -abs(r[3] - r[2]))
    with (out / "index.csv").open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(
            ["record", "stem", "base_ms", f"{tag}_ms", "base_returns", f"{tag}_returns"]
        )
        writer.writerows(rows)
    links = []
    for name, stem, a, b, c, d in rows:
        link = f'<a href="{html.escape(stem)}.cfg">CFG</a>' if comtrade else ""
        links.append(
            f'<tr><td><a href="{html.escape(name)}.png">{html.escape(name)}</a> {link}</td><td>{a:.2f}</td><td>{b:.2f}</td><td>{b-a:+.2f}</td><td>{c}</td><td>{d}</td></tr>'
        )
    (out / "index.html").write_text(
        '<!doctype html><meta charset="utf-8"><style>body{font:16px system-ui;margin:3%}td,th{padding:5px 14px;text-align:right}tr:nth-child(even){background:#eef4fa}</style>'
        f"<title>РНМ {folder.name}</title><h1>РНМ · {folder.name}</h1>"
        "<p>Расхождения с экспертом после первого периода. Отрицательная разность означает сокращение времени ошибки. Возвраты короче 5 мс учитываются с 200 мс.</p>"
        f"<table><tr><th>Осциллограмма</th><th>Исходная, мс</th><th>{label}, мс</th><th>Разность, мс</th><th>Возвраты исходной</th><th>{label}</th></tr>"
        + "".join(links)
        + "</table>",
        encoding="utf8",
    )
    print(out / "index.html", flush=True)
