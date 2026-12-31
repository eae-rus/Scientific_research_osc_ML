"""Synthetic controls for legacy loading, selection, and strict DAT shape."""

import struct
from pathlib import Path

import polars as pl
import pytest

from osc_tools.io.comtrade_parser import ComtradeParser
from osc_tools.io.oscillogram import load_oscillogram


def pair(folder, name="001", kind="ASCII"):
    cfg = folder / f"{name}.CFG"
    cfg.write_text(
        "x,y,1999\n4,1A,3D\n1,I | Bus-1 | phase: A,A,,A,1,0,0,-100,100,10,1,S\n"
        + "".join(
            f"{i},PDR | Bus-1 | phase: {phase},{phase},,0\n"
            for i, phase in enumerate("ABC", 1)
        )
        + f"50\n1\n1000,2\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\n{kind}\n1\n",
        encoding="utf8",
    )
    if kind == "ASCII":
        rows = [b"1,0,20,0,0,0\n", b"2,1000,40,1,1,1\n"]
    else:
        fmt = {"BINARY": "h", "BINARY32": "i", "FLOAT32": "f"}[kind]
        rows = [
            struct.pack("<II" + fmt + "H", i + 1, i * 1000, (i + 1) * 20, i * 7)
            for i in range(2)
        ]
    dat = cfg.with_suffix(".DaT")
    dat.write_bytes(b"".join(rows))
    return cfg, dat, rows


@pytest.mark.parametrize("kind", ["ASCII", "BINARY", "BINARY32", "FLOAT32"])
def test_incomplete_or_extra_samples_are_not_silently_repaired(tmp_path, kind):
    cfg, dat, rows = pair(tmp_path, kind=kind)
    rec = load_oscillogram(cfg)
    assert list(rec.analog[0]) == [20, 40]
    assert list(rec.status[2]) == [0, 1]
    for raw in (b"", rows[0], b"".join(rows) + rows[0]):
        dat.write_bytes(raw)
        with pytest.raises(ValueError, match="DAT"):
            load_oscillogram(cfg)


def test_missing_bit_is_not_analog_value(tmp_path):
    cfg, dat, rows = pair(tmp_path)
    dat.write_bytes(b"1,0,1,0,0\n" + rows[1])
    with pytest.raises(ValueError, match="DAT"):
        load_oscillogram(cfg)


@pytest.mark.parametrize("mode", ["ordinary", "PDR", "PDR_cut", "SPEF"])
def test_single_scan_and_continuation(tmp_path, mode, monkeypatch):
    cfg, dat, rows = pair(tmp_path, "000")
    dat.write_bytes(rows[0])
    pair(tmp_path)
    pair(tmp_path, "002")[1].unlink()
    parser = ComtradeParser(tmp_path, tmp_path)
    norm = tmp_path / "norm.csv"
    names = ["000", "001", "002"]
    pl.DataFrame({"name": names, "norm": ["YES"] * 3, "1Ip_base": [1.0] * 3}).write_csv(
        norm
    )
    checks = tmp_path / "selection.csv"
    pl.DataFrame(
        {
            "filename": names,
            "contains_required_signals": ["YES"] * 3,
            "file_name_bus": [n + "_Bus 1" for n in names],
        }
    ).write_csv(checks)
    scans = []
    iterdir = Path.iterdir

    def scan(folder):
        if folder.samefile(tmp_path):
            scans.append(folder)
        return iterdir(folder)

    monkeypatch.setattr(Path, "iterdir", scan)
    if mode == "ordinary":
        frame = parser.create_csv("out.csv")
        assert frame["IA"].to_list() == [20, 40]
    elif mode == "SPEF":
        frame = parser.create_csv_for_SPEF("out.csv", checks, norm)
        assert frame["IA"].to_list() == [1, 2]
    else:
        frame = parser.create_csv_for_PDR(
            "out.csv", checks, norm, is_cut_out_area=mode == "PDR_cut"
        )
        assert frame["rPDR PS"].to_list() == [False, True]
    assert len(scans) == 1
    assert parser.unread_files == {"000.CFG", "002.CFG"}
    assert frame.height == 2 and all(
        s.startswith("001_Bus 1") for s in frame["file_name"]
    )
    assert pl.read_csv(tmp_path / "out.csv").height == 2
    assert parser.create_one_df(cfg, cfg.name).is_empty()


@pytest.mark.parametrize("before,after", [(0, 0), (0, 1), (2, 0), (1, 2), (9, 9)])
@pytest.mark.parametrize("pdr", [False, True])
def test_window_boundaries_and_input_columns(tmp_path, before, after, pdr):
    parser = ComtradeParser(tmp_path, analog_names={}, discrete_names={})
    inputs = [
        [0] * 9,
        [1] * 9,
        [1, 0, 1, 0, 0, 0, 0, 0, 1],
        [0, 1, 1, 0, 0, 1, 0, 0, 1],
    ]
    frames = []
    expected = []
    for k, bits in enumerate(inputs):
        name = f"v{k}"
        frames.append(
            pl.DataFrame(
                {
                    "file_name": [name] * len(bits),
                    "row_idx": range(len(bits)),
                    "signal": bits,
                    "event_group": bits,
                    "rPDR PS" if pdr else parser.ml_all[0]: bits,
                }
            )
        )
        hits = [i for i, b in enumerate(bits) if b != (bits[i - 1] if pdr and i else 0)]
        kept = [
            i
            for i in range(len(bits))
            if any(h - before <= i <= h + after for h in hits)
        ]
        if not hits:
            kept = (
                [i for i in range(len(bits)) if 4 - before <= i <= 4 + after]
                if 9 > before + after
                else list(range(9))
            )
        event = 0
        for j, i in enumerate(kept):
            if j and i != kept[j - 1] + 1:
                event += 1
            expected.append(
                (
                    name + (f" _event N{event}" if hits or pdr else ""),
                    i,
                    bits[i],
                    bits[i],
                )
            )
    cut = parser.cut_out_area_for_PDR if pdr else parser.cut_out_area
    result = cut(pl.concat(frames), before, after)
    assert (
        result.select("file_name", "row_idx", "signal", "event_group").rows()
        == expected
    )


def test_nominal_position_from_final_ledger(tmp_path):
    from dataclasses import replace

    from osc_tools.features.position_norm import Nominal, NominalIndex
    from osc_tools.io.position_csv import export_csv, pair_record

    cfg, dat, _ = pair(tmp_path)
    dat.rename(cfg.with_suffix(".dat"))
    record = pair_record(cfg, "v")
    ledger = export_csv([record], tmp_path / "wide")
    channel = ledger[0]
    values = pl.read_csv(tmp_path / "wide/samples.csv")[channel["column"]]
    nominal = Nominal("v", 1, 0, "Ip", "S", 1, "YES_raw", "synthetic")
    index = NominalIndex([nominal], allowed="YES_raw")

    def check(row, samples, bus=0):
        return index.normalize(row, samples, bus=bus, quantity="Ip")

    assert check(channel, values) == ("ok", [1.0, 2.0])
    assert check(dict(channel, included=False), values) == ("excluded", None)
    assert check(ledger[1], values) == ("unresolved", None)
    assert check(channel, []) == ("empty", None)
    assert check(channel, [20, None]) == ("invalid_sample", None)
    assert check(channel, [float("nan")]) == ("nonfinite", None)
    assert check(channel, values, bus=False) == ("scale", None)
    index = NominalIndex([replace(nominal, status="YES")], allowed="YES_raw")
    assert check(channel, values) == ("denied", None)


def test_split_audit_is_per_fold_and_preserves_unknowns():
    from osc_tools.features.position_norm import audit_splits, split_events

    groups = {"v1": "g1", "v2": "g1", "v3": "g2"}
    original = {
        "train": ["v1", "v1", "v4"],
        "validation": ["v2"],
        "test": ["v3", "v4", "v5"],
    }
    assert audit_splits(original, groups) == {
        "events": {"g1": ["train", "validation"]},
        "versions": {"v4": ["test", "train"]},
        "unknown": ["v4", "v5"],
    }
    assert original["train"] == ["v1", "v1", "v4"]
    for mapping in ({"g1": "train", "g2": "test"}, {"g1": "test", "g2": "validation"}):
        parts = split_events(["v1", "v2", "v3", "v4", "v5"], groups, mapping)
        assert parts["deferred"] == ["v4", "v5"]
        assert audit_splits(parts, groups) == {
            "events": {},
            "versions": {},
            "unknown": [],
        }


def test_legacy_label_sets_and_bus_isolation(tmp_path: Path) -> None:
    buses = ["0", "1", "2", "12"]
    analog = {f"Bus {b}": {"I": [f"I | Bus-{b} | phase: A"]} for b in buses}
    digital = {f"Bus {b}": {"PDR": [f"PDR | Bus-{b} | phase: PS"]} for b in buses}
    parser = ComtradeParser(
        tmp_path, uses_buses=buses, analog_names=analog, discrete_names=digital
    )
    old = [
        "1 1_1 1_1_1 1_2",
        "2 2_1 2_1_1 2_1_2 2_1_3 2_2 2_3 2_3_1 2_4 2_4_1 2_4_2",
        "3 3_1 3_2 3_3",
    ]
    raw = {"Time": [0, 1]}
    for bus in buses:
        for mask in range(8):
            options = [bool(mask & 1 << i) for i in range(3)]
            assert parser.get_ml_signals(bus, *options) == {
                f"MLsignal_{bus}_{suffix}"
                for enabled, group in zip(options, old, strict=True)
                if enabled
                for suffix in group.split()
            }
        raw[f"I | Bus-{bus} | phase: A"] = [int(bus), 0]
        raw[f"MLsignal_{bus}_2_1"] = [int(bus == "12"), int(bus == "2")]
        raw[f"PDR | Bus-{bus} | phase: PS"] = [int(bus == "1"), int(bus == "0")]
    data = pl.DataFrame(raw)
    sections = parser.split_buses(data, "001.cfg")
    spef = parser._process_signals_for_SPEF(sections)
    pdr = parser.split_buses_for_PDR(data, "001.cfg")
    assert set(spef.columns) == {"file_name", "IA", "ML_2_1"}
    assert set(pdr.columns) == {"file_name", "IA", "rPDR PS"}
    for bus in buses:
        key = pl.col("file_name") == f"001_Bus {bus}"
        assert spef.filter(key)["ML_2_1"].to_list() == raw[f"MLsignal_{bus}_2_1"]
        assert (
            pdr.filter(key)["rPDR PS"].to_list() == raw[f"PDR | Bus-{bus} | phase: PS"]
        )
        assert (
            spef.filter(key)["IA"].to_list()
            == pdr.filter(key)["IA"].to_list()
            == [int(bus), 0]
        )
