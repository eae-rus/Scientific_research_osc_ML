"""Synthetic release and instrument labels. No actual event is inferred from an absent field."""

from pathlib import Path

import polars as pl
import pytest

from osc_tools.core.comtrade_custom import Comtrade
from osc_tools.io.comtrade_parser import ComtradeParser
from osc_tools.io.label_projection import LabelProfile, compare_contacts
from osc_tools.io.position_csv import read_signals
from osc_tools.ml.labels import add_base_labels, get_label_hierarchy


def pair(
    root: Path, names: list[str], rows: list[list[int]], states: str = ""
) -> Comtrade:
    states = states or "0" * len(names)
    cfg = (
        f"s,d,1999\n{len(names) + 2},2A,{len(names)}D\n"
        + "".join(
            f"{i},I | Bus-{bus} | phase: A,A,,A,1,0,0,-100,100,1,1,S\n"
            for i, bus in enumerate([2, 4], 1)
        )
        + "".join(f"{i},{name},,,{states[i - 1]}\n" for i, name in enumerate(names, 1))
        + f"50\n1\n1600,{len(rows)}\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001250\nASCII\n1\n"
    ).encode()
    dat = "".join(
        f"{i + 1},{625 * i},20,40," + ",".join(map(str, row)) + "\n"
        for i, row in enumerate(rows)
    ).encode()
    (root / "001.cfg").write_bytes(cfg)
    (root / "001.dat").write_bytes(dat)
    return read_signals(cfg, dat, "utf8")


def parser(root: Path) -> ComtradeParser:
    return ComtradeParser(
        root,
        root,
        analog_names={f"Bus {b}": {"I": [f"I | Bus-{b} | phase: A"]} for b in (2, 4)},
        discrete_names={},
    )


def fields() -> tuple[str, ...]:
    tree = get_label_hierarchy()
    return tuple(sorted(set(tree).union(*tree.values())))


def test_additional_fields_checked_before_windows(tmp_path: Path) -> None:
    p = parser(tmp_path)
    legacy = LabelProfile(tuple(p.ml_all))
    release = LabelProfile(fields())
    dictionary = LabelProfile((*fields(), "ML_2_5", "ML_2_6_1", "ML_2_7", "ML_3_3_1"))
    assert [len(x.fields) for x in (legacy, release, dictionary)] == [19, 31, 35]
    assert set(legacy.fields) <= set(release.fields)
    series = pl.DataFrame(
        {"file_name": ["001_Bus 2"] * 5, **{k: [0] * 5 for k in fields()}}
    ).with_columns(
        pl.Series("ML_2_5_1", [0, 1, 0, 0, 0]), pl.Series("ML_3_4", [0, 0, 0, 0, 1])
    )
    with pytest.raises(ValueError, match="outside profile"):
        p.cut_out_area(series, 0, 0, label_profile=legacy)
    cut = p.cut_out_area(series, 0, 0, label_profile=release)
    assert cut.select("ML_2_5_1", "ML_3_4").rows() == [(1, 0), (0, 1)]
    assert cut.columns == series.columns
    rec = pair(tmp_path, ["MLsignal_2_2_5_1", "MLsignal_2_3_4"], [[1, 0], [0, 1]])
    with pytest.raises(ValueError, match="outside profile"):
        p.create_csv("no.csv", True, label_profile=legacy)
    assert not (tmp_path / "no.csv").exists()
    out = p.create_csv("checked.csv", label_profile=release)
    assert out.select("ML_2_5_1", "ML_3_4").rows() == [(1, 0), (0, 1)]
    assert "ML_1" not in out.columns
    assert "ML_3_4" not in p.split_buses(rec.to_dataframe(), "001.cfg", rec).columns


@pytest.mark.parametrize("label", ["1_2", "2_1"])
def test_no_implicit_choice_of_d2_or_d4(tmp_path: Path, label: str) -> None:
    name = "MLsignal_2_" + label
    rows = [[0, int(i < 7), int(i < 7), int(7 <= i < 171)] for i in range(2113)]
    rec = pair(tmp_path, ["a", name, "MLsignal_2_3", name], rows)
    profile = LabelProfile(fields())
    report = profile.inspect(rec, "001_Bus 2")
    key = "ML_" + label
    assert report.candidates[key] == [2, 4]
    assert report.physical.sum().row(0) == (7, 7, 164)
    assert (report.physical["D__2"] != report.physical["D__4"]).sum() == 171
    p = parser(tmp_path)
    with pytest.raises(ValueError, match=r"ambiguous.*2, 4"):
        p.create_csv("bad.csv", label_profile=profile)
    assert not (tmp_path / "bad.csv").exists()
    targets = []
    for pos in [2, 4]:
        chosen = LabelProfile(fields(), {("001_Bus 2", key): pos})
        frame = p.split_buses(rec.to_dataframe(), "001.cfg", rec, label_profile=chosen)
        assert frame[key].to_list() == report.physical[f"D__{pos}"].to_list()
        targets.append(add_base_labels(frame))
    first, last = targets
    category = "Target_ML_" + label[0]
    assert (first[category] != last[category]).sum() == 171
    assert (first["Target_Normal"] != last["Target_Normal"]).sum() == 164
    # Counterexample only. OR conceals disagreement at the level of Target_Normal.
    merged = add_base_labels(last.with_columns((first[key] | last[key]).alias(key)))
    assert merged["Target_Normal"].equals(last["Target_Normal"])
    assert (merged[category] != last[category]).sum() == 7
    with pytest.raises(ValueError, match="D3"):
        LabelProfile(fields(), {("001_Bus 2", key): 3}).inspect(rec, "001_Bus 2")


def test_spef_rejected_before_writing(tmp_path: Path) -> None:
    pair(tmp_path, ["MLsignal_4_2_1"], [[0], [1]])
    check = tmp_path / "checks.csv"
    check.write_text("filename,file_name_bus\n001,001_Bus 4\n", encoding="utf8")
    p = parser(tmp_path)
    norm = tmp_path / "norm.csv"
    norm.write_text("name,norm,2Ip_base,4Ip_base\n001,YES,1,1\n", encoding="utf8")
    with pytest.raises(ValueError, match="outside uses_buses"):
        p.create_csv_for_SPEF(
            "bad.csv", check, norm, label_profile=LabelProfile(fields())
        )
    assert not (tmp_path / "bad.csv").exists()
    p.uses_buses = ["2", "4"]
    out = p.create_csv_for_SPEF(
        "good.csv", check, norm, label_profile=LabelProfile(fields())
    )
    assert out["ML_2_1"].to_list() == [0, 1]


def test_ps_has_priority(tmp_path: Path) -> None:
    frame = pl.DataFrame(
        {
            "file_name": ["001_Bus 2"] * 2,
            "rPDR PS": [0, 1],
            **{f"rPDR {x}": [1, 0] for x in "ABC"},
        }
    )
    (group,) = parser(tmp_path)._pdr_groups(frame)
    assert group["rPDR PS"].to_list() == [False, True]


def test_digital_occurrences_not_inferred_from_equality(tmp_path: Path) -> None:
    before = pair(tmp_path, ["X", "X", "Y", "Y"], [[0, 0, 0, 1], [1, 1, 1, 0]])
    after = pair(tmp_path, ["X", "Y", "Y"], [[0, 1, 0], [1, 0, 1]])
    report = compare_contacts(before, after)
    assert report["counts"][0]["deficit"] == report["unmatched_signals"] == 1
    assert [r["equal_positions"] for r in report["channels"]] == [[1], [1], [3], [2]]
    assert all(r["mapped"] is None for r in report["channels"])
    mapped = compare_contacts(before, after, positions={2: 1, 3: 2, 4: 3})
    assert [r["mapped_equal"] for r in mapped["channels"]] == [None, True, False, False]
    with pytest.raises(ValueError, match="position map"):
        compare_contacts(before, after, positions={1: 1, 2: 1})
    changed = pair(tmp_path, ["X"], [[0], [1]], "1")
    assert compare_contacts(before, changed)["channels"][0]["equal_positions"] == []


def test_checked_projection_rejects_displaced_time_and_empty_windows(
    tmp_path: Path,
) -> None:
    p = parser(tmp_path)
    rec = pair(tmp_path, ["MLsignal_2_2_1"], [[0], [1]])
    profile = LabelProfile(fields())
    with pytest.raises(ValueError, match="aligned"):
        p.split_buses(
            rec.to_dataframe().reverse(), "001.cfg", rec, label_profile=profile
        )
    empty = pl.DataFrame({"file_name": ["001_Bus 2"] * 2, "ML_1": [None, None]})
    with pytest.raises(ValueError, match="no observed ML"):
        p.cut_out_area(empty, 1, 1, label_profile=profile)


def test_checked_csv_keeps_original_indices(tmp_path: Path) -> None:
    p = parser(tmp_path)
    p.number_periods = 0
    rows = [[int(i in (2, 3, 8))] for i in range(10)]
    rec = pair(tmp_path, ["MLsignal_2_2_1"], rows)
    profile = LabelProfile(("ML_2_1",))
    frame = p.create_csv("events.csv", True, label_profile=profile)
    assert frame["sample"].to_list() == [2, 3, 8]
    stored = pl.read_csv(tmp_path / "events.csv", infer_schema=False)
    selected = profile.inspect(rec, "001_Bus 2")
    for window in stored.partition_by("file_name", maintain_order=True):
        report = selected.compare_window(window)
        assert report["positions"][1]["different"] == 0
        assert report["positions"][1]["compared"] == window.height
    assert "sample" not in p.create_csv("old.csv").columns


def test_window_compares_all_candidates_without_assigning(tmp_path: Path) -> None:
    rec = pair(
        tmp_path,
        ["MLsignal_2_1", "other", "MLsignal_2_1"],
        [[0, 0, 1], [1, 0, 0], [1, 0, 0], [0, 0, 1], [0, 0, 1], [1, 0, 1]],
    )
    selection = LabelProfile(("ML_1", "ML_2", "ML_3")).inspect(rec, "001_Bus 2")
    frame = pl.DataFrame(
        {
            "file_name": ["001_Bus 2 _event N7"] * 5,
            "sample": range(1, 6),
            "ML_1": ["0", "0", "1", None, "bad"],
            "ML_2": [1, 0, 0, 0, 0],
        }
    )
    report = selection.compare_window(frame)
    assert report["absent_fields"] == ["ML_3"]
    assert report["fields"]["ML_2"]["positions"] == []
    assert report["fields"]["ML_1"] == {
        "positions": [1, 3],
        "missing": 1,
        "invalid": 1,
        "ones": 1,
    }
    first, second = report["positions"].values()
    assert first["compared"] == second["compared"] == 3
    assert first["different"] == 3 and second["different"] == 0
    assert first["dat_only"] == [(1, 2)] and first["csv_only"] == [(3, 3)]
    assert not first["selected"] and not second["selected"]
    assert (
        selection.compare_window(frame.drop("ML_1"))["positions"][1]["different"]
        is None
    )
    assert (
        selection.compare_window(frame.with_columns(pl.lit(None).alias("ML_1")))[
            "positions"
        ][1]["different"]
        is None
    )
    with pytest.raises(ValueError, match="ambiguous"):
        selection.project()


@pytest.mark.parametrize(
    "keys", [["01", "2"], [1, 1], [1, 3], [2, 1], [-1, 0], [2, 3], [0.0, 1.0]]
)
def test_bad_window_keys(tmp_path: Path, keys: list) -> None:
    rec = pair(tmp_path, ["MLsignal_2_1"], [[0], [1], [0]])
    selection = LabelProfile(("ML_1",)).inspect(rec, "001_Bus 2")
    frame = pl.DataFrame(
        {"sample": keys, "file_name": ["001_Bus 2"] * 2, "ML_1": [0, 1]}
    )
    with pytest.raises(ValueError):
        selection.compare_window(frame)


def test_exact_bus_and_no_d(tmp_path: Path) -> None:
    rec = pair(tmp_path, ["MLsignal_12_1"], [[0], [1]])
    selection = LabelProfile(("ML_1",)).inspect(rec, "001_Bus 2")
    frame = pl.DataFrame(
        {"sample": [0, 1], "file_name": ["001_Bus 2"] * 2, "ML_1": [0, 1]}
    )
    assert selection.compare_window(frame)["positions"] == {}
    with pytest.raises(ValueError, match="one window"):
        selection.compare_window(
            frame.with_columns(pl.lit("001_Bus 12").alias("file_name"))
        )
    with pytest.raises(ValueError, match="invalid ML"):
        parser(tmp_path).cut_out_area(
            frame.with_columns(pl.lit(2).alias("ML_1")),
            1,
            1,
            label_profile=selection.profile,
        )


def test_incomplete_spef_selection_cannot_publish(tmp_path: Path) -> None:
    pair(tmp_path, ["MLsignal_2_2_1"], [[1], [0]])
    check = tmp_path / "checks.csv"
    check.write_text(
        "filename,file_name_bus\n001,001_Bus 2\n002,002_Bus 2\n", encoding="utf8"
    )
    norm = tmp_path / "norm.csv"
    norm.write_text("name,norm,2Ip_base\n001,YES,1\n", encoding="utf8")
    with pytest.raises(ValueError, match="002_Bus 2"):
        parser(tmp_path).create_csv_for_SPEF(
            "bad.csv", check, norm, label_profile=LabelProfile(fields())
        )
    assert not (tmp_path / "bad.csv").exists()
