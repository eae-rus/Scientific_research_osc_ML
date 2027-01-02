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
    pl.DataFrame(rows, infer_schema_length=None).sort(
        "sample", maintain_order=True
    ).write_csv(source)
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
    assert result["Q_IA"].drop_nulls().eq(0).all()  # UA и IA синфазны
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


@pytest.mark.parametrize(
    "column", ["sample", "__order", "D__1", "ML_1_1", "Target_ML_1", "Target_Normal"]
)
def test_labels_and_keys_cannot_be_signals(tmp_path: Path, column: str) -> None:
    run = example(tmp_path, ("BB",))
    next(iter(run.groups.values())).signals["IA"] = Signal(column, 1, "S")
    with pytest.raises(ValueError, match="reserved"):
        run.build(tmp_path / "out")
    assert not (tmp_path / "out").exists()


@pytest.mark.parametrize("sample", [17, 18, 20, 21])
def test_fft_rejects_disordered_or_missing_samples(tmp_path: Path, sample: int) -> None:
    run = example(tmp_path, ("BB",))
    frame = pl.read_csv(run.source)
    frame.with_columns(
        pl.when(pl.col("sample") == 19)
        .then(sample)
        .otherwise(pl.col("sample"))
        .alias("sample")
    ).write_csv(run.source)
    with pytest.raises(ValueError, match="nonconsecutive"):
        run.build(tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_boolean_position_cannot_reuse_cached_integer_position(tmp_path: Path) -> None:
    run = example(tmp_path, ("BB",))
    run.build(tmp_path / "cache")
    next(iter(run.groups.values())).signals["IA"] = Signal("IA", True, "S")
    with pytest.raises(ValueError, match="position"):
        run.load(tmp_path / "cache")


def test_inspect_all_groups_without_fft_or_writes(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    import osc_tools.data_management.checked_precompute as module

    run = example(tmp_path, ("BB", "CL", "BBCL", "none", "BB", "CL"))
    names = list(run.groups)
    df = pl.read_csv(run.source)
    df.with_columns(
        pl.when(pl.col("file_name") == names[4])
        .then(float("nan"))
        .otherwise(pl.col("UA BB"))
        .alias("UA BB"),
        pl.when(pl.col("file_name") == names[1])
        .then(0.0)
        .otherwise(pl.col("UN CL"))
        .alias("UN CL"),
    ).write_csv(run.source)
    run.groups["extra_Bus 12"] = run.groups.pop(names[-1])

    def forbidden(*args: object, **kwargs: object) -> None:
        pytest.fail("no features in read-only inspection")

    monkeypatch.setattr(module, "feature_frame", forbidden)
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = run.inspect()
    assert [r.file_name for r in report] == names + ["extra_Bus 12"]
    assert all(r.error is None for r in report[:2])
    assert report[1].coverage["BB"].nulls == 160
    assert report[1].coverage["CL"].nonzero == 120
    assert report[1].coverage["CL"].zeros == 40
    assert report[2].error == "both BB and CL present, select one explicitly"
    assert report[3].error == "no measured BB or CL"
    assert report[4].coverage["BB"].nan == 40
    assert report[4].error == "UA BB: NaN sample"
    assert report[5].error == "missing group plan"
    assert report[6].samples == 0 and report[6].error == "group absent from CSV"
    assert {p: p.read_bytes() for p in tmp_path.iterdir()} == before


def test_inspect_discontinuity_and_unavailable_diff(tmp_path: Path) -> None:
    run = example(tmp_path, ("BB", "CL", "BB"))
    first, second, third = run.groups
    diff = "H1_Diff current"
    run.groups[diff] = run.groups.pop(second)
    df = pl.read_csv(run.source)
    df.with_columns(
        pl.col("file_name").replace({second: diff}),
        pl.when((pl.col("file_name") == first) & (pl.col("sample") >= 17))
        .then(pl.col("sample") + 1)
        .otherwise(pl.col("sample"))
        .alias("sample"),
    ).write_csv(run.source)
    early, unsupported, late = run.inspect()
    assert early.error == "nonconsecutive samples 16 -> 18"
    assert "Diff current" in unsupported.error
    assert late.file_name == third and late.error is None


def test_inspect_three_voltage_phases_incomplete(tmp_path: Path) -> None:
    run = example(tmp_path, ("BB",))
    pl.read_csv(run.source).drop("UN BB").write_csv(run.source)
    (report,) = run.inspect()
    assert report.coverage["BB"].missing_columns == ("UN BB",)
    assert report.coverage["BB"].nonzero == 120
    assert report.error == "missing required channel UN BB"


def test_vectorized_matches_scalar_positions(tmp_path: Path) -> None:
    from osc_tools.features.legacy_nominals import LegacyNominals

    run = example(tmp_path, ("CL",))
    name, plan = next(iter(run.groups.items()))
    group = pl.read_csv(run.source).with_columns(
        pl.Series("IA", np.sin(np.arange(40) * 0.37) * 1.67),
        pl.Series("UN CL", np.linspace(-333.0, 100.0, 40)),
    )
    table = LegacyNominals(run.nominals)
    raw = run._normalize(group, name, table, "CL", "h0", 12)
    roles = ["IA", "IB", "IC", "IN", "UA CL", "UB CL", "UC CL", "UN CL"]
    quantities = ["Ip"] * 3 + ["Iz"] + ["Uc"] * 4
    for i, (role, quantity) in enumerate(zip(roles, quantities, strict=True)):
        signal = plan.signals[role]
        assignments = {(plan.version, signal.source_position): (12, quantity)}
        index = table.index_for("H0", plan.version, assignments, allowed="YES")
        channel = {
            "version": plan.version,
            "source_position": signal.source_position,
            "kind": "A",
            "ps": "S",
        }
        status, values = index.normalize(
            channel, group[role], bus=12, quantity=quantity
        )
        assert status == "ok"
        np.testing.assert_array_equal(raw[:, i], np.asarray(values, dtype=np.float32))


@pytest.mark.parametrize("value", [float("inf"), 1e100])
def test_float32_overflow_is_not_a_physical_zero(tmp_path: Path, value: float) -> None:
    run = example(tmp_path, ("BB",))
    pl.read_csv(run.source).with_columns(pl.lit(value).alias("IA")).write_csv(
        run.source
    )
    (report,) = run.inspect()
    assert "nonfinite normalized input" in report.error
    with pytest.raises(ValueError, match="nonfinite"):
        run.build(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()


def test_late_cl_and_full_inventory(tmp_path: Path) -> None:
    """Synthetic distribution only. The late CL columns are empty in the first 157 groups."""
    kinds = ("BB",) * 157 + ("BBCL",) * 33 + ("CL",) * 2 + ("none",) * 6
    run = example(tmp_path, kinds)
    name = list(run.groups)[-1]
    diff = "H197_Diff current"
    run.groups[diff] = run.groups.pop(name)
    pl.read_csv(run.source).with_columns(
        pl.col("file_name").replace({name: diff})
    ).write_csv(run.source)
    report = run.inspect()
    assert len(report) == 198 and sum(r.samples for r in report) == 7920
    assert Counter(
        (r.coverage["BB"].measured, r.coverage["CL"].measured) for r in report
    ) == {(True, False): 157, (True, True): 33, (False, True): 2, (False, False): 6}
    assert Counter(r.selected for r in report if r.error is None) == {
        "BB": 157,
        "CL": 2,
    }
    assert "Diff current" in report[-1].error
    assert len(list(tmp_path.iterdir())) == 2


def test_strict_labels_separate_missing_invalid_and_zero(tmp_path: Path) -> None:
    run = example(tmp_path)
    data = pl.read_csv(run.source)
    fields = ("ML_1_1", "ML_3")
    strict = replace(run, required_labels=fields)
    values = [None, "null", "NaN", "bad", "0", "0.5", "1", "2", " 1.0 ", "NA"]
    data.with_columns(
        pl.Series("ML_3", values + ["0"] * (data.height - len(values)))
    ).write_csv(run.source)
    for source in (run, strict):
        a, b = source.inspect()
        assert a.missing_labels == {"ML_1_1": 0, "ML_3": 2}
        assert b.missing_labels == {"ML_1_1": 0, "ML_3": 2}
        assert a.invalid_labels["ML_3"] == 0 and b.invalid_labels["ML_3"] == 3
        if source is strict:
            assert a.error == b.error == "missing or invalid ML values"
        else:
            assert a.error is b.error is None
    folder = tmp_path / "strict"
    with pytest.raises(ValueError, match="invalid ML"):
        strict.build(folder)
    assert not folder.exists()
    data.with_columns(pl.Series("ML_3", ["0", " 1.0 "] * 40)).write_csv(run.source)
    result = strict.build(folder)
    assert result["source__ML_3"][1] == " 1.0 "
    assert result["ML_3"].to_list() == [0, 1] * 40
    assert result["Target_Normal"][:4].to_list() == [1, 0, 0, 0]
    assert replace(strict, required_labels=fields[::-1]).load(folder).equals(result)
    with pytest.raises(ValueError, match="incompatible"):
        run.load(folder)


def test_strict_label_header_and_cache(tmp_path: Path) -> None:
    run = example(tmp_path)
    strict = replace(run, required_labels=("ML_1_1",))
    folder = tmp_path / "legacy"
    run.build(folder)
    with pytest.raises(ValueError, match="incompatible"):
        strict.build(folder)
    for bad in [(), ("ML_1", "ML_1"), ("TRIP",), "ML_1"]:
        with pytest.raises(ValueError, match="unique ML_"):
            replace(run, required_labels=bad).inspect()
    data = pl.read_csv(run.source).drop("ML_1_1")
    data.write_csv(run.source)
    with pytest.raises(ValueError, match="missing=.*ML_1_1"):
        strict.inspect()
    data.with_columns(pl.lit(0).alias("ML_2")).write_csv(run.source)
    with pytest.raises(ValueError, match="extra=.*ML_2"):
        strict.build(tmp_path / "new")


@pytest.mark.parametrize("ua_zero", [True, False])
def test_past_windows_independent_of_future(tmp_path: Path, ua_zero: bool) -> None:
    run = replace(
        example(tmp_path, ("BB",)), required_labels=("ML_1_1",), num_harmonics=3
    )
    x = np.sin(2 * np.pi * np.arange(40) / 32)
    data = pl.read_csv(run.source).with_columns(
        pl.Series("IA", 20 * x),
        pl.Series("UA BB", 300 * x * (not ua_zero)),
        pl.col("IB", "IC", "IN", "UB BB", "UC BB", "UN BB") * 0.0,
    )
    data.write_csv(run.source)
    before = run.build(tmp_path / "before")
    future = data.with_columns(
        pl.when(pl.col("sample") == 39).then(20.0).otherwise(0.0).alias("IN"),
        pl.when(pl.col("sample") == 39).then(300.0).otherwise(0.0).alias("UN BB"),
    )
    if ua_zero:
        future = future.with_columns(
            pl.when(pl.col("sample") >= 35).then(300.0).otherwise(0.0).alias("UA BB")
        )
    future.write_csv(run.source)
    after = run.build(tmp_path / "after")
    stop = 35 if ua_zero else 39
    assert before["I0_mag"][31] == after["I0_mag"][31] == 0
    assert before["U0_mag"][31] == after["U0_mag"][31] == 0
    assert before["IA_angle"][31] == after["IA_angle"][31] == 0
    from polars.testing import assert_frame_equal

    assert_frame_equal(
        before.head(stop), after.head(stop), check_exact=False, abs_tol=1e-7
    )
    future.head(32).write_csv(run.source)
    assert_frame_equal(
        before.head(32), run.build(tmp_path / "prefix"), check_exact=False, abs_tol=1e-7
    )


def test_sample_text_cannot_collapse(tmp_path: Path) -> None:
    run = example(tmp_path, ("BB",))
    raw = pl.read_csv(run.source)
    raw.with_columns(pl.col("sample").cast(pl.String).str.pad_start(2, "0")).write_csv(
        run.source
    )
    with pytest.raises(ValueError, match="noncanonical sample"):
        run.build(tmp_path / "bad")
    assert not (tmp_path / "bad").exists()
    raw.write_csv(run.source)
    run.build(tmp_path / "ok")
    assert run.load(tmp_path / "ok")["sample"].to_list() == list(range(40))


def test_formula_revision_invalidates_position_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from osc_tools.features import feature_frame as features

    run = example(tmp_path, ("BB",))
    cache = tmp_path / "cached"
    run.build(cache)
    original = (cache / "features.parquet").read_bytes()
    monkeypatch.setattr(features, "FORMULA", "next-formula")
    with pytest.raises(ValueError, match="incompatible"):
        run.load(cache)
    assert (cache / "features.parquet").read_bytes() == original


def test_diff_current_with_only_keys(tmp_path: Path) -> None:
    run = example(tmp_path, ("BB",))
    name = "H0_Diff current"
    run = replace(
        run, groups={name: next(iter(run.groups.values()))}, required_labels=("ML_1_1",)
    )
    data = pl.read_csv(run.source)
    pl.DataFrame(
        {
            "file_name": [name] * 641,
            "sample": range(641),
            **{
                key: [None] * 641
                for key in data.columns
                if key not in ("sample", "file_name")
            },
        }
    ).write_csv(run.source)
    (report,) = run.inspect()
    assert report.samples == 641 and report.missing_labels == {"ML_1_1": 641}
    assert "Diff current" in report.error
    with pytest.raises(ValueError, match="Diff current"):
        run.build(tmp_path / "empty")
    assert not (tmp_path / "empty").exists()


@pytest.mark.parametrize("length", [32, 40])
def test_weak_ua_before_strong_continuation(tmp_path: Path, length: int) -> None:
    run = example(tmp_path, ("CL",))
    data = pl.read_csv(run.source)
    n = np.arange(160)
    wave = np.sin(n * np.pi / 16)
    full = pl.concat([data] * 4).with_columns(
        pl.Series("sample", n),
        pl.Series("UA CL", 150 * wave * np.where(n < 40, 1e-5, 1.0)),
        pl.Series("IA", 20 * np.cos(n * np.pi / 16)),
        pl.Series("IN", 5 * wave),
        pl.Series("UN CL", 150 * wave),
    )
    full.head(length).write_csv(run.source)
    prefix = run.build(tmp_path / "prefix")
    full.write_csv(run.source)
    complete = run.build(tmp_path / "complete")
    assert prefix["UA_mag"][31] < 1e-4 < complete["UA_mag"][-1]
    assert prefix["IN_mag"][31] > 0 and prefix["UN_mag"][31] > 0
    assert prefix["IA_angle"][31] == 0
    from polars.testing import assert_frame_equal

    # Same Float32 tolerance as the comparison on the five normalized CL windows.
    assert_frame_equal(
        prefix, complete.head(length), check_exact=False, rel_tol=3e-6, abs_tol=1e-6
    )


@pytest.mark.parametrize("harmonics", [1, 3, 9])
def test_repeated_q_against_first_harmonic(tmp_path: Path, harmonics: int) -> None:
    run = replace(example(tmp_path, ("BB",)), num_harmonics=harmonics)
    n = np.arange(40)
    phi = n * 2 * np.pi / 32
    # IA and UA after normalization, with voltage leading current by pi/3.
    pl.read_csv(run.source).with_columns(
        pl.Series("IA", 20 * np.cos(phi)),
        pl.Series("UA BB", 300 * np.cos(phi + np.pi / 3)),
    ).write_csv(run.source)

    def q(folder: str) -> np.ndarray:
        result = run.build(tmp_path / folder)
        return result.filter(pl.col("fft_ready"))["Q_IA"].to_numpy()

    first = q("first")
    assert len(first) == 9
    kernel = 2 / 32 * np.hanning(32) * np.exp(-1j * phi[:32])
    expected = []
    for start in range(9):
        window = phi[start : start + 32]
        current = kernel @ np.cos(window)
        voltage = kernel @ np.cos(window + np.pi / 3)
        expected.append((voltage * current.conjugate()).imag)
    # Unit amplitude. Allow Float32 rounding of the inputs, phasors and complex product.
    for values in (first, q("second")):
        np.testing.assert_allclose(
            values, expected, atol=4 * np.finfo(np.float32).eps, rtol=0
        )


def test_pair_representation_controls_analog_transfer(tmp_path: Path) -> None:
    import struct

    from osc_tools.io.position_csv import pair_record

    job = example(tmp_path, ("BB",))
    source = pl.read_csv(job.source)
    source.with_columns(
        pl.when(pl.col("sample") == 13).then(21).otherwise(pl.col("IA")).alias("IA")
    ).write_csv(job.source)

    def pair(kind: str, version: str) -> dict:
        path = tmp_path / f"{kind}.cfg"
        path.write_text(
            "s,d,1999\n8,8A,0D\n"
            + "".join(f"{i},A{i},A,,A,1,0,0,-1000,1000,1,1,S\n" for i in range(1, 9))
            + "50\n1\n1600,40\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001250\n"
            + kind
            + "\n1\n",
            encoding="utf8",
        )
        fmt = "<II8h" if kind == "BINARY" else "<II8f"
        path.with_suffix(".dat").write_bytes(
            b"".join(
                struct.pack(
                    fmt,
                    i + 1,
                    i * 625,
                    20 + int(i == 13 and kind == "BINARY"),
                    40,
                    60,
                    0,
                    300,
                    300,
                    300,
                    300,
                )
                for i in range(40)
            )
        )
        return pair_record(path, version)

    original = pair("FLOAT32", "v0")
    labeled = pair("BINARY", "v1")
    folder = tmp_path / "cache"
    window = (
        pl.read_csv(job.source).slice(10, 8).select("sample", "file_name", "IA", "IB")
    )
    plan = next(iter(job.groups.values()))
    report = plan.compare_analogs(window, original, roles=["IA", "IB"])
    assert report["IA"] == {"position": 1, "compared": 8, "different": 1, "first": 13}
    assert report["IB"]["different"] == 0
    assert (
        replace(plan, version="v1").compare_analogs(window, labeled, roles=["IA"])[
            "IA"
        ]["different"]
        == 0
    )
    wrong = replace(job, analog_pairs={"v0": original})
    with pytest.raises(
        ValueError, match="v0 IA A1: 1 analog differences, first sample 13"
    ):
        wrong.build(folder)
    assert not folder.exists()
    with pytest.raises(ValueError, match="declared version"):
        replace(job, analog_pairs={"v0": labeled}).build(folder)
    correct = replace(
        job,
        analog_pairs={"v1": labeled},
        groups={k: replace(plan, version="v1") for k, plan in job.groups.items()},
    )
    assert correct.build(folder).height == 40
    with pytest.raises(ValueError, match="incompatible"):
        job.load(folder)
    (tmp_path / "BINARY.dat").write_bytes((tmp_path / "FLOAT32.dat").read_bytes())
    with pytest.raises(ValueError, match="named pair changed"):
        correct.load(folder)

@pytest.mark.parametrize("case", ["BB", "CL", "denied", "base", "label", "missing", "zero"])
def test_evaluation_matches_checked_inputs(tmp_path: Path, case: str) -> None:
    from osc_tools.data_management.dataset_manager import DatasetManager
    from scripts.evaluation.evaluation_data import _get_test_data_cached

    kind = "CL" if case == "CL" else "BB"
    run = replace(example(tmp_path, (kind,)), required_labels=("ML_1_1",), num_harmonics=9)
    frame = pl.read_csv(run.source)
    if case in ("missing", "zero"):
        frame = frame.with_columns(pl.lit(None if case == "missing" else 0).alias("UA BB"))
    elif case == "label":
        frame = frame.with_columns(pl.lit(0.5).alias("ML_1_1"))
    elif case in ("denied", "base"):
        old, new = ("YES", "NOT_YES") if case == "denied" else ("s,100", "s,")
        run.nominals.write_text(run.nominals.read_text(encoding="utf8").replace(old, new), encoding="utf8")
    run = replace(run, source=tmp_path / DatasetManager.TEST_CSV)
    frame.write_csv(run.source)

    def evaluate() -> pl.DataFrame:
        data, windows, _ = _get_test_data_cached(
            str(tmp_path), window_size=32, norm_coef_path=str(run.nominals)
        )
        assert windows == list(range(9))
        return data

    if case in ("denied", "base", "label"):
        error = "invalid ML" if case == "label" else case
        with pytest.raises(ValueError, match=error):
            run.build(tmp_path / "checked")
        with pytest.raises(ValueError, match=error):
            evaluate()
        assert not list(tmp_path.glob("*precomputed*"))
    elif case == "missing":
        with pytest.raises(ValueError, match="null sample"):
            run.build(tmp_path / "checked")
        result = evaluate()
        assert result["UA"].is_nan().all() and result["UB"][0] == 1
        assert result["U1_mag"].is_nan().all() and result["U0_mag"][31] > 0
    else:
        checked = run.build(tmp_path / "checked")
        result = evaluate()
        assert result["UA"][0] == {"BB": 1, "CL": 2, "zero": 0}[case]
        columns = [c for c in result.columns if c in checked.columns]
        assert checked.select(columns).slice(31).equals(result.select(columns).slice(31))
