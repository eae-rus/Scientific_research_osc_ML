"""Synthetic contracts for roadmap §7.1."""

import csv
import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path
from zipfile import ZipFile

import polars as pl
import pytest

from osc_tools.data_management.cfg_names import plan_names
from osc_tools.data_management.name_stage import apply_batch, preview
from osc_tools.data_management.pipeline import run_002
from osc_tools.data_management.processing import grouping_by_sampling_rate_and_network
from osc_tools.features.position_norm import Nominal, NominalIndex, split_events
from osc_tools.io.comtrade_parser import ComtradeParser
from osc_tools.io.position_csv import export_csv
from osc_tools.verify_csv import verify_csv
from scripts.build_search import build


def pair(root, name="record", *, first=7, tick=0, hdr=None):
    root.mkdir(exist_ok=True, parents=True)
    cfg = root / (name + ".cfg")
    cfg.write_text(
        f"demo,x,1999\n3,3A,0D\n{first},IA,A,,A,1,0,0,-100,100,10,1,P\n"
        f"{first + 1},IB,B,,A,1,0,0,-100,100,10,1,S\n"
        f"{first + 2},IA,A,,A,1,0,0,-100,100,10,1,S\n"
        "50\n1\n1000,2\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\nASCII\n1\n",
        encoding="utf8",
    )
    cfg.with_suffix(".dat").write_bytes(
        f"1,{tick},20,30,40\n2,1000,21,31,41\n".encode()
    )
    if hdr:
        cfg.with_suffix(".hdr").write_bytes(hdr)
    return cfg


def test_standalone_cfg(tmp_path):
    from osc_tools.io.discrete_trace import describe as library
    from scripts.discrete_review import describe

    assert describe is library
    folder = tmp_path / "unpacked"
    with ZipFile(build(tmp_path / "cfg", "cfg")) as z:
        z.extractall(folder)
    assert not list(folder.rglob("*.dat"))
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("PYTHONPATH", "DOTNET_ROOT", "OSC_FORMATS_BRIDGE")
    }
    code = """import sys, pathlib, osc_tools, demo
from osc_tools.data_management.name_stage import plan_cfg
assert pathlib.Path(osc_tools.__file__).resolve().is_relative_to(pathlib.Path.cwd())
assert not {'numpy','polars','torch','scripts'}.intersection(sys.modules)"""
    out = subprocess.check_output(
        [sys.executable, "-B", "-S", "-c", code], cwd=folder, env=env
    )
    assert b"1999" in out and b"TRIP" in out


def block(rows):
    return (
        f"demo\n{len(rows)},{len(rows)}A,0D\n"
        + "".join(
            f"{i},{name},{phase},{circuit},V,1,0,0,-1,1\n"
            for i, (name, phase, circuit) in enumerate(rows, 1)
        )
    ).encode()


def test_conflicts_and_projection():
    current = block([("I | Bus-1 | phase: B", "C", "")])
    result, rows = plan_names(current, {}, {}, profile="dictionary")
    assert result == current and set(rows[0]["issues"]) == {"phase", "unit"}
    standard = [(f"U | BusBar-1 | phase: {p}", p, "") for p in "ABC"]
    reduced = block(standard[::2])
    assert plan_names(reduced, {}, {}, profile="08c.2", complete=False)[0] == reduced
    result, rows = plan_names(
        reduced, {}, {}, profile="08c.2", original=block(standard), positions=[1, 3]
    )
    assert result == reduced and [r["source_position"] for r in rows] == [1, 3]
    with pytest.raises(ValueError):
        plan_names(
            reduced, {}, {}, profile="08c.2", original=block(standard), positions=[1, 2]
        )
    codes = {f"Uвв1 | phase:{p}": "?" for p in ("B", "C", "")}
    raw = block([("Uвв1", p, "") for p in "CBC"])
    result, rows = plan_names(raw, codes, {}, profile="dictionary")
    assert result == raw and all(r["action"] == "defer" for r in rows)
    empty = block([("Uвв1", "", "")] * 3)
    assert [
        r["phase_after"] for r in plan_names(empty, codes, {}, profile="dictionary")[1]
    ] == list("ABC")
    raw = block([("U" + p, p, p) for p in "ABC"])
    codes = {f"U{p} | phase:{p}": name for name, p, _ in standard}
    assert plan_names(raw, codes, {}, profile="dictionary")[0] == raw
    historical, rows = plan_names(raw, codes, {}, profile="08c.2")
    assert historical != raw and all(
        r["action"] == "apply" and "circuit" in r["issues"] for r in rows
    )


def test_versions_to_disk(tmp_path):
    src = tmp_path / "src"
    for sub, hdr in (("a", b"h1"), ("b", b"h2"), ("c", b"h1")):
        pair(src / sub, hdr=hdr)
    pair(src / "bad", tick=9999999999999999999999)
    before = list(tmp_path.rglob("*"))
    planned = run_002(src, ({}, {}))
    assert before == list(tmp_path.rglob("*"))
    assert len(planned["records"]) == 2
    work = tmp_path / "work"
    run_002(src, ({}, {}), destination=work)
    batch = json.loads((work / "inventory.json").read_text(encoding="utf8"))
    records = batch["records"]
    assert sorted(r["status"] for r in batch["decisions"]) == ["copied"] * 3 + [
        "deferred"
    ]
    assert len({r["output"] for r in records}) == 2
    export_csv(records, tmp_path / "wide")
    with (tmp_path / "wide/samples.csv").open(encoding="utf8") as f:
        samples = list(csv.DictReader(f))
    assert {r["version"] for r in samples} == {r["version"] for r in records}
    assert [(float(r["IA"]), float(r["IA_2"])) for r in samples] == [
        (20, 40),
        (21, 41),
    ] * 2
    reasons = {(r["version"], "A", 2): "outside profile" for r in records}
    ledger = export_csv(records, tmp_path / "narrow", exclusions=reasons)
    assert verify_csv(records, tmp_path / "narrow", exclusions=reasons)["excluded"] == 2
    assert [r["number"] for r in ledger if r["included"]] == ["7", "9"] * 2
    assert [r["ps"] for r in ledger if r["included"]] == ["P", "S"] * 2
    assert [r["exclusion"] for r in ledger if not r["included"]] == [
        "outside profile"
    ] * 2
    assert "IB" not in (tmp_path / "narrow/samples.csv").read_text().splitlines()[0]
    with pytest.raises(ValueError, match="incomplete"):
        export_csv(
            [dict(records[0], rows=records[0]["rows"][:-1])], tmp_path / "incomplete"
        )
    Path(records[-1]["output"]).with_suffix(".dat").write_bytes(b"changed")
    with pytest.raises(ValueError, match="changed"):
        export_csv(records, tmp_path / "fail")
    assert not (tmp_path / "fail").exists()


def test_retry(tmp_path):
    paths = [pair(tmp_path / n) for n in ("one", "two")]
    plans = [preview(path, ({}, {})) for path in paths]
    dat = paths[1].with_suffix(".dat")
    original = dat.read_bytes()
    dat.write_bytes(b"changed")
    dest = tmp_path / "batch"
    with pytest.raises(ValueError, match="changed"):
        apply_batch(plans, dest)
    assert not dest.exists()
    dat.write_bytes(original)
    assert len(apply_batch(plans, dest)) == 2


@pytest.mark.parametrize("count", [3, 6])
def test_no_repeated_directory_scan(tmp_path, monkeypatch, count):
    src = tmp_path / "src"
    for i in range(count):
        pair(src, str(i), first=1, tick=i)
    visited = []
    scans = []
    read_bytes = Path.read_bytes
    reads = []
    scandir = os.scandir

    def scan(path):
        if isinstance(path, (Path, str)) and Path(path).samefile(src):
            scans.append(path)
        return scandir(path)

    def measure(path):
        data = read_bytes(path)
        if path.parent.samefile(src):
            reads.append((path.suffix, len(data)))
        return data

    monkeypatch.setattr(os, "scandir", scan)
    monkeypatch.setattr(Path, "read_bytes", measure)
    original = Path.iterdir

    def walk(path):
        for p in original(path):
            if path.samefile(src):
                visited.append(p)
            yield p

    monkeypatch.setattr(Path, "iterdir", walk)
    rows = grouping_by_sampling_rate_and_network(src, destination=tmp_path / "out")
    assert [r["status"] for r in rows] == ["copied"] * count
    assert not visited and len(scans) == 1
    for suffix in (".cfg", ".dat"):
        assert sum(ext == suffix for ext, _ in reads) == count * 2
    print(count, "pairs, bytes read outside inventory", sum(size for _, size in reads))


@pytest.mark.parametrize(
    "ps,b,expected",
    [
        (None, [None, None], []),
        (None, [0, None], []),
        (None, [0, 0], [False, False]),
        ([1, 1], [None, None], [True, True]),
    ],
)
def test_pdr_cut(tmp_path, ps, b, expected):
    parser = ComtradeParser(tmp_path, analog_names={}, discrete_names={})
    data = {"file_name": ["x"] * 2, "rPDR A": [0, 0], "rPDR B": b, "rPDR C": [0, 0]}
    if ps:
        data["rPDR PS"] = ps
    frame = parser.cut_out_area_for_PDR(pl.DataFrame(data), 1, 1)
    assert (frame["rPDR PS"].to_list() if frame.height else []) == expected


def test_nominals_and_events():
    rows = [
        Nominal("v", i, b, q, ps, base, "YES", "source")
        for i, (b, q, ps, base) in enumerate(
            [
                (1, "Ub", "S", 100),
                (2, "Ub", "S", 50),
                (12, "Ip", "P", 4),
                (12, "Ip", "S", 2),
            ],
            1,
        )
    ]

    def normalize(index, row, value):
        return index.normalize(
            {
                "kind": "A",
                "version": "v",
                "source_position": row.position,
                "ps": row.ps,
            },
            [value],
            bus=row.bus,
            quantity=row.quantity,
        )

    idx = NominalIndex(rows, allowed={"YES"})
    for row, value in zip(rows, [300, 150, 80, 40]):
        assert normalize(idx, row, value) == ("ok", [1.0])
    assert normalize(idx, replace(rows[-1], ps="P"), 40) == ("scale", None)
    other = replace(rows[0], base=50)
    for conflict in ([rows[0], other], [other, rows[0]]):
        assert normalize(NominalIndex(conflict, allowed={"YES"}), other, 300) == (
            "conflict",
            None,
        )
    unapproved = replace(rows[0], status="YES-review")
    assert normalize(NominalIndex([unapproved], allowed={"YES"}), unapproved, 300) == (
        "denied",
        None,
    )
    for base in (0, -1, float("nan"), float("inf")):
        bad = replace(rows[0], base=base)
        for conflicting in ([bad, rows[0]], [rows[0], bad]):
            assert normalize(NominalIndex(conflicting, allowed={"YES"}), bad, 1) == (
                "conflict",
                None,
            )
        assert normalize(NominalIndex([bad], allowed={"YES"}), bad, 1) == ("base", None)
    groups = {"v": "e", "v2": "e", "w": "f", "z": "g"}
    for parts in (["train", "validation", "test"], ["test", "train", "validation"]):
        result = split_events(
            ["v", "v2", "w", "z", "unknown"], groups, dict(zip("efg", parts))
        )
        assert result[parts[0]] == ["v", "v2"] and result["deferred"] == ["unknown"]
        assert result[parts[1]] == ["w"] and result[parts[2]] == ["z"]


def test_standalone_csv(tmp_path):
    folder = tmp_path / "unpacked"
    with ZipFile(build(tmp_path / "csv", "csv")) as z:
        z.extractall(folder)
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("PYTHONPATH", "DOTNET_ROOT", "OSC_FORMATS_BRIDGE")
    }
    code = """import sys, pathlib, osc_tools, demo
assert pathlib.Path(osc_tools.__file__).resolve().is_relative_to(pathlib.Path.cwd())
assert not {'torch','scripts','osc_tools.features.normalization'}.intersection(sys.modules)"""
    subprocess.run([sys.executable, "-B", "-c", code], check=True, cwd=folder, env=env)
    with (folder / "wide/samples.csv").open(encoding="utf8") as f:
        rows = list(csv.DictReader(f))
    assert [(r["version"], float(r["I"]), int(r["Trip"])) for r in rows] == [
        ("demo-version", 1, 0),
        ("demo-version", 2, 1),
    ]


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp1251", "cp866"])
def test_explicit_encoding_and_skip(encoding):
    data = "x,y,1999\r\n1,1A,0D\r\n7,In,,,A,1,0,0,-1,1,1,1,S\r\n".replace(
        "x,y", "тест,y"
    ).encode(encoding)
    codes = {"In | phase:": "-"}
    result, rows = plan_names(data, codes, {}, profile="08c.2", encoding=encoding)
    assert rows[0]["status"] == "skip" and rows[0]["reason"] == "author-1386"
    assert rows[0]["action"] == "apply"
    assert result.startswith("тест,y".encode(encoding))
    assert (
        plan_names(data, codes, {}, profile="dictionary", encoding=encoding)[0] == data
    )


def test_native_duplicate_to_bus(tmp_path, monkeypatch):
    from types import SimpleNamespace

    import numpy as np

    from osc_tools.io.oscillogram import NativeOscillogram

    monkeypatch.chdir(tmp_path)
    parser = ComtradeParser(tmp_path)
    name = "I | Bus-1 | phase: A"
    cfg = SimpleNamespace(
        analog_channels=[SimpleNamespace(name=name)] * 2, status_channels=[]
    )
    record = NativeOscillogram(
        "native", "demo", cfg, np.array([0.0]), [np.array([20]), np.array([40])], []
    )
    frame = parser.split_buses(record.to_dataframe(), "x.cfg", record)
    assert frame["IA"].to_list() == [20]
    assert frame[record.dataframe_channel_map()["A", 2]].to_list() == [40]


def test_exclusions_must_be_explained(tmp_path):
    from osc_tools.io.position_csv import pair_record

    record = pair_record(pair(tmp_path), "v")
    for reasons in ({("v", "A", 1): " "}, {("v", "A", 4): "unknown"}):
        with pytest.raises(ValueError):
            export_csv([record], tmp_path / "csv", exclusions=reasons)
        assert not (tmp_path / "csv").exists()


def test_cached_cfg_is_reverified(tmp_path, monkeypatch):
    from osc_tools.data_management import processing

    src = tmp_path / "src"
    path = pair(src, first=1)
    prepare_one = processing.prepare_one

    def changed(*args, **kwargs):
        path.write_bytes(path.read_bytes().replace(b"demo,", b"other,"))
        return prepare_one(*args, **kwargs)

    monkeypatch.setattr(processing, "prepare_one", changed)
    rows = grouping_by_sampling_rate_and_network(src, destination=tmp_path / "out")
    assert rows[0]["status"] == "ValueError"
    assert not list((tmp_path / "out").rglob("record.cfg"))


def test_002_pdr_missing_middle_phase_on_disk(tmp_path):
    src = tmp_path / "source"
    src.mkdir()
    phases = [(1, p) for p in "ABC"] + [(2, p) for p in "AC"]
    names = [f"PDR | Bus-{bus} | phase: {phase}" for bus, phase in phases]
    channels = "".join(
        f"{i},{name},{phase},,0\n"
        for i, (name, (_, phase)) in enumerate(zip(names, phases), 1)
    )
    (src / "record.cfg").write_text(
        "demo,x,1999\n5,0A,5D\n"
        + channels
        + "50\n1\n1000,2\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\nASCII\n1\n",
        encoding="utf8",
    )
    (src / "record.dat").write_bytes(b"1,0,0,0,0,0,0\n2,1000,1,1,1,0,0\n")
    batch = run_002(src, ({}, {}), destination=tmp_path / "batch")
    export_csv(batch["records"], tmp_path / "wide")
    wide = pl.read_csv(tmp_path / "wide/samples.csv")
    version = batch["records"][0]["version"]
    parser = ComtradeParser(
        tmp_path,
        analog_names={"Bus 1": {}, "Bus 2": {}},
        discrete_names={"Bus 1": {"pdr": names[:3]}, "Bus 2": {"pdr": names[3:]}},
    )
    buses = parser.split_buses_for_PDR(wide, version + ".cfg")
    assert buses["rPDR B"].null_count() == 2
    selected = parser.cut_out_area_for_PDR(buses, 1, 1)
    selected.write_csv(tmp_path / "pdr.csv")
    result = pl.read_csv(tmp_path / "pdr.csv")
    assert result["rPDR PS"].to_list() == [False, True]
    assert all(name.startswith(version + "_Bus 1") for name in result["file_name"])


def test_projection_through_csv(tmp_path):
    from osc_tools.io.position_csv import pair_record

    source = pair(tmp_path, "original")
    copy = tmp_path / "copy.cfg"
    lines = source.read_text(encoding="utf8").splitlines()
    copy.write_text(
        "\n".join(
            [lines[0], "2,2A,0D", "1" + lines[2][1:], "2" + lines[4][1:], *lines[5:]]
        )
        + "\n",
        encoding="utf8",
    )
    copy.with_suffix(".dat").write_bytes(b"1,0,20,40\n2,1000,21,41\n")
    for bad in ([1, 2], [1, 1], [True, 3], [1, 4], [1]):
        with pytest.raises(ValueError, match="projection"):
            pair_record(copy, "v", original=source, positions=bad)
    item = pair_record(copy, "v", original=source, positions=[1, 3])
    ledger = export_csv([item], tmp_path / "projected")
    assert [
        (r["source_position"], r["position"], r["source_number"], r["included"])
        for r in ledger
    ] == [(1, 1, "7", True), (2, None, "8", False), (3, 2, "9", True)]
    assert ledger[1]["exclusion"] == "absent from projection"
    frame = pl.read_csv(tmp_path / "projected/samples.csv")
    assert frame.columns == ["version", "Time", "IA", "IA_2"]
    assert verify_csv([item], tmp_path / "projected")["excluded"] == 1
    assert frame["IA_2"].to_list() == [40, 41]
    nominals = [
        Nominal("v", 1, 0, "Ip", "P", 1, "YES", "primary"),
        Nominal("v", 3, 12, "Ip", "S", 2, "YES_raw", "secondary"),
    ]
    index = NominalIndex(nominals, allowed={"YES", "YES_raw"})
    assignments = {("v", 3): (12, "Ip"), ("v", 1): (0, "Ip")}
    results = list(index.normalize_records([item], assignments))
    assert [result.channel for result in results] == ledger
    assert [result.status for result in results] == ["ok", "excluded", "ok"]
    assert [result.values for result in results] == [[1, 1.05], None, [1, 1.025]]
    assert results[-1].candidates == (nominals[-1],)
    source.write_bytes(source.read_bytes().replace(b"demo", b"changed"))
    with pytest.raises(ValueError, match="original CFG changed"):
        export_csv([item], tmp_path / "invalid")
    assert not (tmp_path / "invalid").exists()


def test_position_normalization_preserves_evidence(tmp_path):
    from osc_tools.io.position_csv import pair_record

    cfg = pair(tmp_path)
    records = [pair_record(cfg, version) for version in ("v", "other")]
    first = Nominal("v", 1, 1, "Ip", "P", 1, "YES", "source")
    second = replace(first, base=2, origin="other")
    assignments = {("v", 1): (1, "Ip"), ("other", 1): (1, "Ip")}
    exclusions = {("other", "A", 2): "manual"}
    for order in ([first, second], [second, first]):
        index = NominalIndex(order, allowed="YES")
        result = list(
            index.normalize_records(records, assignments, exclusions=exclusions)
        )
        assert [r.status for r in result] == [
            "conflict",
            "unassigned",
            "unassigned",
            "missing",
            "excluded",
            "unassigned",
        ]
        assert all(r.values is None for r in result)
        assert result[0].candidates == tuple(order)
        assert result[4].channel["exclusion"] == "manual"
    for key in (("v", True), ("v", 4), ("unknown", 1)):
        with pytest.raises(ValueError, match="assignment"):
            list(index.normalize_records(records, {key: (1, "Ip")}))
    assert [p.name for p in tmp_path.iterdir() if p.is_dir()] == []
