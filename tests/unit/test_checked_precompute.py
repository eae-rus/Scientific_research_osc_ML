"""Synthetic copies only. Never load or create release splits."""

from collections import Counter
from dataclasses import replace
from pathlib import Path

import numpy as np
import polars as pl
import pytest

from osc_tools.data_management.checked_precompute import (
    CheckedPrecompute,
    GroupPlan,
    Signal,
)
from osc_tools.data_management.source_splits import (
    identity,
    plan_folds,
    plan_splits,
    source_overlaps,
)


def example(root: Path, kinds: tuple[str, ...] = ("BB", "CL")) -> CheckedPrecompute:
    groups = {}
    rows = []
    norm = [
        "name,norm,12Ip_PS,12Ip_base,12Iz_PS,12Iz_base,12Ub_PS,12Ub_base,12Uc_PS,12Uc_base"
    ]
    for i, kind in enumerate(kinds):
        name = f"H{i}_Bus 12 _event N0"
        signals = {
            c: Signal(c, p, "S")
            for p, c in enumerate(
                [
                    "IA",
                    "IB",
                    "IC",
                    "IN",
                    *(f"U{phase} {k}" for k in ("BB", "CL") for phase in "ABCN"),
                ],
                1,
            )
        }
        groups[name] = GroupPlan(f"v{i}", signals)
        norm.append(f"h{i},YES,s,1,s,1,s,100,s,50")
        for j in range(40):
            row = {
                "file_name": name,
                "sample": j,
                "IA": 20.0,
                "IB": 40.0,
                "IC": 60.0,
                "IN": 0.0,
                "IA_2": 80.0,
                "ML_1_1": j % 2,
                "TRIP": 1,
            }
            for k in ("BB", "CL"):
                for phase in "ABCN":
                    row[f"U{phase} {k}"] = 300.0 if k in kind else None
            rows.append(row)
    source = root / "input.csv"
    pl.DataFrame(rows).sort("sample", maintain_order=True).write_csv(source)
    nominal = root / "norm.csv"
    nominal.write_text("\n".join(norm) + "\n", encoding="utf8")
    return CheckedPrecompute(
        source=source,
        nominals=nominal,
        split="test",
        groups=groups,
        allowed=("YES",),
        num_harmonics=1,
    )


def test_cache_inputs_and_artifact(tmp_path: Path) -> None:
    run = example(tmp_path)
    folder = tmp_path / "new"
    stale = tmp_path / "test_precomputed.csv"
    stale.write_text("sample,file_name\n0,other\n", encoding="utf8")
    with pytest.raises(ValueError, match="directory"):
        run.build(stale)
    with pytest.raises(FileNotFoundError):
        run.load(folder)
    expected = run.build(folder)
    assert run.load(folder).equals(expected)
    assert run.build(folder).equals(expected)
    for changed in [
        replace(run, split="train"),
        replace(run, num_harmonics=2),
        replace(run, phase_polar_h1_angle_only=True),
        replace(run, allowed=("YES_raw",)),
        replace(run, groups={}),
    ]:
        with pytest.raises(ValueError, match="incompatible"):
            changed.build(folder)
    for path, old, new in [
        (run.source, b"H0_", b"Z0_"),
        (run.source, b"20.0", b"30.0"),
        (run.nominals, b"s,100", b"s,120"),
    ]:
        raw = path.read_bytes()
        assert old in raw
        path.write_bytes(raw.replace(old, new, 1))
        with pytest.raises(ValueError, match="incompatible"):
            run.load(folder)
        path.write_bytes(raw)
    (folder / "features.parquet").write_bytes(b"broken")
    with pytest.raises(ValueError, match="damaged"):
        run.build(folder)
    assert (folder / "features.parquet").read_bytes() == b"broken"
    assert (tmp_path / "test.csv").exists() is False


def test_groups_repeats_and_zeros(tmp_path: Path) -> None:
    run = example(tmp_path)
    before = pl.read_csv(run.source)
    result = run.build(tmp_path / "first")
    assert result.equals(run.build(tmp_path / "second"))
    assert result.select("file_name", "sample").equals(
        before.select("file_name", "sample")
    )
    assert result["voltage_source"].to_list() == ["BB", "CL"] * 40
    assert result["UA"].to_list() == [1.0, 2.0] * 40
    assert result["source__UA BB"].null_count() == 40
    assert result["source__IA_2"].to_list() == [80.0] * 80
    assert result["IN"].to_list() == [0.0] * 80
    assert result["fft_ready"].to_list() == [False] * 62 + [True] * 18
    assert result["IN_re"].null_count() == 62
    assert result["IN_re"].drop_nulls().to_list() == [0.0] * 18
    assert result["I_alpha"].null_count() == 0
    assert result["source__TRIP"].to_list() == [1] * 80
    assert result["Target_ML_1"].to_list() == before["ML_1_1"].to_list()
    name = next(iter(run.groups))
    plan = run.groups[name]
    plan.signals["IA"] = Signal("IA_2", 17, "s")
    other = run.build(tmp_path / "repeat")
    assert other["IA"].to_list() == [4.0, 1.0] * 40
    assert other["source__IA"].to_list() == [20.0] * 80
    with pytest.raises(ValueError, match="incompatible"):
        run.load(tmp_path / "first")


def test_simultaneous_requires_choice(tmp_path: Path) -> None:
    run = example(tmp_path, ("BBCL",))
    folder = tmp_path / "selected"
    with pytest.raises(ValueError, match="both"):
        run.build(folder)
    name = next(iter(run.groups))
    for kind, expected in [("BB", 1.0), ("CL", 2.0)]:
        run.groups[name] = replace(run.groups[name], voltage=kind)
        result = run.build(tmp_path / kind)
        assert result["UN"][0] == expected
    assert not folder.exists()


@pytest.mark.parametrize(
    "defect,reason",
    [
        ("null", "null sample"),
        ("nan", "NaN sample"),
        ("lost", "missing required"),
        ("reuse", "reused"),
        ("denied", "denied"),
        ("ps", "scale"),
        ("none", "no measured"),
        ("base", "base"),
    ],
)
def test_refuse_incomplete_features(tmp_path: Path, defect: str, reason: str) -> None:
    run = example(tmp_path, ("none" if defect == "none" else "BB",))
    signals = next(iter(run.groups.values())).signals
    if defect in ("null", "nan"):
        frame = pl.read_csv(run.source)
        frame.with_columns(
            pl.when(pl.col("sample") == 1)
            .then(None if defect == "null" else float("nan"))
            .otherwise(pl.col("IA"))
            .alias("IA")
        ).write_csv(run.source)
    elif defect == "lost":
        pl.read_csv(run.source).drop("IA").write_csv(run.source)
    elif defect == "reuse":
        signals["IA"] = signals["IB"]
    elif defect == "denied":
        run = replace(run, allowed=("YES_A3",))
    elif defect == "ps":
        signals["IA"] = Signal("IA", 1, "P")
    elif defect == "base":
        run.nominals.write_bytes(run.nominals.read_bytes().replace(b"s,100", b"s,"))
    with pytest.raises(ValueError, match=reason):
        run.build(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_source_identity_and_splits() -> None:
    names = [
        f"H{i}_{suffix}"
        for i in range(30)
        for suffix in ("Bus 0", "Bus 1 _event N1", "Bus 12 _event N0", "Diff current")
    ]
    names += ["h2_Bus 2", "H2_Diff current"]
    assert identity("H2_Diff current") == ("h2", None)
    assert source_overlaps(
        {"train": ["H2_Diff current"], "test": ["h2_Bus 0 _event N1"]}
    ) == {"h2": ["test", "train"]}
    with pytest.raises(ValueError):
        identity("H2_Bus 12_other")
    plan = plan_splits(names)
    folds = plan_folds(names, folds=5)
    assert plan == plan_splits(reversed(names))
    assert folds == plan_folds(reversed(names), folds=5)
    for parts in (plan, *folds):
        assert not source_overlaps(parts)
        assert Counter(
            n for names_in_part in parts.values() for n in names_in_part
        ) == Counter(names)
    assert Counter(n for part in folds for n in part["test"]) == Counter(names)


def test_ledger_projection_and_missing_inputs(tmp_path: Path) -> None:
    run = example(tmp_path, ("CL",))
    name, plan = next(iter(run.groups.items()))
    cols = ["IA_2", "IB", "IC", "IN", "UA CL", "UB CL", "UC CL", "UN CL"]
    rows = [
        {
            "version": "v0",
            "kind": "A",
            "source_position": i + 1,
            "position": i if i else None,
            "included": bool(i),
            "ps": "S",
        }
        for i in range(9)
    ]
    roles = ["IA", *cols[1:]]
    mapping = {
        key: (j + 2, c) for j, (key, c) in enumerate(zip(roles, cols, strict=True))
    }
    run.groups[name] = GroupPlan.from_ledger(plan.version, rows, mapping)
    assert run.groups[name].signals["IA"].source_position == 2
    frame = pl.read_csv(run.source).drop(*[f"U{x} BB" for x in "ABCN"])
    frame.write_csv(run.source)
    result = run.build(tmp_path / "cl")
    assert result["IA"][0] == 4 and result["UA"][0] == 2
    with pytest.raises(ValueError, match="unavailable"):
        GroupPlan.from_ledger("v0", rows, dict(mapping, IA=(1, "IA")))
    rows[1]["issues"] = ["phase"]
    with pytest.raises(ValueError, match="unavailable"):
        GroupPlan.from_ledger("v0", rows, mapping)


def test_empty_nan_and_measured_zero_are_distinct(tmp_path: Path) -> None:
    run = example(tmp_path, ("BB",))
    frame = pl.read_csv(run.source).with_columns(
        pl.lit(float("nan")).alias("UA CL"),
        *(pl.lit(0.0).alias(f"U{x} BB") for x in "ABCN"),
    )
    frame.write_csv(run.source)
    result = run.build(tmp_path / "zero")
    assert result["voltage_source"].unique().to_list() == ["BB"]
    assert result["source__UA CL"].is_nan().all()
    assert result["source__UB CL"].null_count() == 40
    assert result["UA"].to_list() == [0.0] * 40
    assert result["UA_re"].drop_nulls().to_list() == [0.0] * 9


def test_duplicate_header_or_changed_source_aborts(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    run = example(tmp_path)
    raw = run.source.read_bytes()
    run.source.write_bytes(raw.replace(b"IA_2", b"IA", 1))
    with pytest.raises(ValueError, match="duplicate CSV"):
        run.build(tmp_path / "duplicate")
    run.source.write_bytes(raw)
    original = CheckedPrecompute._calculate

    def changed(self: CheckedPrecompute) -> pl.DataFrame:
        result = original(self)
        self.source.write_bytes(raw + b"\n")
        return result

    monkeypatch.setattr(CheckedPrecompute, "_calculate", changed)
    with pytest.raises(ValueError, match="changed during"):
        run.build(tmp_path / "changed")
    assert not (tmp_path / "changed").exists()


@pytest.mark.parametrize("bus", [0, 1, 2, 12])
def test_first_complete_fft_window_and_bus(tmp_path: Path, bus: int) -> None:
    run = example(tmp_path, ("BB",))
    _, plan = next(iter(run.groups.items()))
    name = f"H0_Bus {bus}"
    path = run.source
    phase = 2 * np.pi * np.arange(40) / 32
    signal = np.cos(phase)
    pl.read_csv(path).with_columns(
        pl.lit(name).alias("file_name"), pl.Series("IA", 20 * signal)
    ).write_csv(path)
    run.nominals.write_text(
        run.nominals.read_text(encoding="utf8").replace("12", str(bus)), encoding="utf8"
    )
    run = replace(
        run, groups={name: plan}, num_harmonics=3, phase_polar_h1_angle_only=True
    )
    frame = run.build(tmp_path / "harmonics")
    assert frame["IA_re"].head(31).null_count() == 31
    # Direct DFT of the 32 samples, allowing Float32 rounding in the reader and phasor.
    expected = 2 / 32 * np.sum(signal[:32] * np.hanning(32) * np.exp(-1j * phase[:32]))
    assert complex(frame["IA_re"][31], frame["IA_im"][31]) == pytest.approx(
        expected, abs=2e-7
    )
    assert "IA_h3_mag" in frame.columns and "IA_h3_angle" not in frame.columns
    assert frame.equals(run.load(tmp_path / "harmonics"))
