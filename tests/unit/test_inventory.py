"""Regression cases for read-only inventory and import decisions."""
import csv
import hashlib
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
import zipfile

import pytest

from osc_tools.data_management.search import SearchOscillograms
from osc_tools.io.coverage import coverage
from osc_tools.io.inventory import inventory, plan_import, system_path


@pytest.mark.parametrize("nested", [False, True])
def test_occurrences_and_variants(tmp_path, nested):
    contents = {
        "путь/one.cfg": b"first", "путь/one.DAT": b"samples",
        "two.cfg": b"first", "two.dat": b"samples",
        "three.cfg": b"other", "three.dat": b"samples",
        "missing.cfg": b"orphan", "alone.dat": b"orphan", "readme.txt": b"note",
    }
    if nested:
        inner = io.BytesIO()
        with zipfile.ZipFile(inner, "w") as output:
            for name, value in contents.items():
                output.writestr(name, value)
        with zipfile.ZipFile(tmp_path / "outer.zip", "w") as output:
            output.writestr("sub/inner.zip", inner.getvalue())
    else:
        for name, value in contents.items():
            path = tmp_path / name
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(value)
    before = [(p, p.stat().st_mtime_ns, p.read_bytes()) for p in tmp_path.rglob("*") if p.is_file()]
    policy = dict(hashes=True, archives="nested", header_bytes=3)
    events = list(inventory(tmp_path, policy))
    assert sum(e["event"] == "file" for e in events) == len(contents) + 2 * nested
    groups = [e for e in plan_import(events, {}) if e.get("kind") == "pair" and "decision" in e]
    assert sorted(e["status"] for e in groups) == ["complete"] * 3 + ["missing_cfg", "missing_dat"]
    usable = [e for e in groups if e["complete"]]
    assert sorted(e["decision"] for e in usable) == ["candidate", "candidate", "retain_origin"]
    assert len({e["component_id"] for e in usable}) == 2
    for e in usable:
        assert e["candidate_md5"] == hashlib.md5(b"samples").hexdigest()
        for item in e["components"]:
            assert item["chain"] == (["outer.zip", "sub/inner.zip"] if nested else [])
            assert item["header_hex"] == contents[item["path"]][:3].hex()
    legacy = {usable[0]["candidate_md5"]: ["old.cfg", "unused"]}
    assert next(plan_import(usable, legacy))["decision"] == "review"
    assert next(plan_import(usable, {}, {"kinds": []}))["decision"] == "exclude"
    assert all(p.read_bytes() == data and p.stat().st_mtime_ns == stamp for p, stamp, data in before)
    assert len(before) == sum(p.is_file() for p in tmp_path.rglob("*"))


def test_neighbors_and_shared_config(tmp_path):
    names = ["DR1F0.001", "DR1F1.001", "DR1F0.002", "DR1F1.002", "DR2F0.001",
             "DR2F1.001", "WConfig.001", "WConfig.002", "DR3F0.003", "one.DO",
             "one.D01", "two.D01", "one.T0A", "one.TO", "a.dfr", "a.brs", "a.dex",
             "a.os1", "a.osc", "a.cff", "a.in", "a.hdr", "orphan.xml", "a.cfg", "a.dat"]
    for name in names:
        (tmp_path / name).write_bytes(b"data")
    events = list(inventory(tmp_path))
    assert all(not e["opened"] for e in events if e["event"] == "file")
    groups = [e for e in events if e["event"] == "group"]
    ndr = [e for e in groups if e["kind"] == "ndr" and e["complete"]]
    assert len(ndr) == 3
    for group in ndr:
        assert len({Path(f["path"]).suffix for f in group["components"]}) == 1
        assert len(group["components"]) == 3
    assert {e["status"] for e in groups} >= {"standalone_d01", "missing_config", "orphan_sidecar",
                                             "needs_header_grouping"}
    assert {e["kind"] for e in groups} >= {"bresler", "dex", "in", "osc", "neva", "cff"}
    for kind, count in [("trend", 2), ("pair", 3), ("parma", 2)]:
        assert max(len(e["components"]) for e in groups if e["kind"] == kind) == count


def test_archive_boundaries_and_cli(tmp_path):
    with zipfile.ZipFile(tmp_path / "blocked.zip", "w") as archive:
        for name in ("../escape.dat", "A.cfg", "a.CFG", "a.dat", "tool.exe"):
            archive.writestr(name, b"123")
    events = list(inventory(tmp_path, {"archives": "list"}))
    assert not any(e.get("extracted") for e in events)
    assert any(e.get("status") == "ambiguous" for e in events)
    assert any(e.get("error") == "unsafe_or_encrypted" for e in events)
    assert not (tmp_path.parent / "escape.dat").exists()
    result = subprocess.run([sys.executable, "-B", "-S", "-m", "scripts.preprocessing",
                             "inventory", str(tmp_path), "--archives", "nested", "--hashes"],
                            capture_output=True, cwd=Path(__file__).resolve().parents[2])
    assert result.returncode == 2
    assert any(json.loads(line).get("error") for line in result.stdout.splitlines())
    assert any(e["event"] == "error" for e in inventory(tmp_path / "absent"))


@pytest.mark.parametrize("limit", [{"max_total_bytes": 5}, {"max_members": 1}, {"max_depth": 0}])
def test_budget_across_archives(tmp_path, limit):
    for name in ("one.zip", "two.zip"):
        with zipfile.ZipFile(tmp_path / name, "w") as archive:
            archive.writestr("rec.brs", b"123")
    events = list(inventory(tmp_path, dict(archives="nested", hashes=True, **limit)))
    assert any("error" in e for e in events)
    assert sum(bool(e.get("extracted")) for e in events) <= 1


def test_long_paths(tmp_path):
    root = system_path(tmp_path / "source")
    folder = root.joinpath(*(["осциллограммы"] * 22))
    folder.mkdir(parents=True)
    (folder / "a.brs").write_bytes(b"data")
    item = next(inventory(root, {"hashes": True}))
    assert not Path(item["path"]).is_absolute()
    assert item["md5"] == hashlib.md5(b"data").hexdigest()
    dest = system_path(tmp_path / "out" / item["path"])
    dest.parent.mkdir(parents=True)
    shutil.copy2(root / item["path"], dest)
    assert dest.read_bytes() == b"data"


@pytest.mark.parametrize("types", [None, []])
def test_legacy_filters_and_terminal_hash(tmp_path, types):
    root = tmp_path / "src"
    root.mkdir()
    (root / "a.cfg").write_bytes(b"config")
    (root / "a.dat").write_bytes(b"data")
    search = SearchOscillograms()
    assert search.copy_new_oscillograms(root, tmp_path / "copies", types_to_copy=types) == 1
    terminals = {"T": [hashlib.md5(b"data").hexdigest()]}
    search.organize_oscillograms_by_terminal(root, tmp_path / "empty", types, terminals, False)
    assert not (tmp_path / "empty").exists()
    search.organize_oscillograms_by_terminal(root, tmp_path / "out", ["T"], terminals, False)
    assert (tmp_path / "out/T/a.dat").read_bytes() == b"data"


def test_reconciliation_counts_occurrences_not_names():
    rows = [dict(wave=wave, path=path, md5=key, sha256="digest") for wave, path, key in [
        (0, "a.dat", "one"), (0, "a.cfg", "cfg"), (1, "b.dat", "two"),
        (0, "x.brs", "three"), (1, "y.brs", "three")]]
    d = {k: [name, "unused"] for k, name in zip(
        ["one", "two", "three", "four", "five"], ["a.cfg", "b.dat", "x.brs", "z.in", "x.dll"])}
    output = io.StringIO()
    counts = coverage(rows, {}, {"one": d["one"]}, d, output)
    assert counts["missing_cfg_names"] == 0
    assert {row["key"]: row["status"] for row in csv.DictReader(io.StringIO(output.getvalue()))} == {
        "one": "подтверждено здесь", "two": "найдено в другом месте", "three": "несколько кандидатов",
        "four": "нет локально", "five": "вне профиля"}


def test_snapshot_rejects_missing_extra_and_changed(tmp_path):
    from osc_tools.io.coverage import checked_records, wave_files

    config = {"roots": {"october": tmp_path}, "waves": []}
    sample = tmp_path / "one.brs"
    sample.write_bytes(b"raw")
    snapshot = [json.dumps(f) for f in wave_files(config)]
    assert list(checked_records(config, snapshot)) == list(wave_files(config))
    for invalid in ([], snapshot * 2):
        with pytest.raises(ValueError):
            list(checked_records(config, invalid))
    sample.write_bytes(b"changed")
    with pytest.raises(ValueError):
        list(checked_records(config, snapshot))


def test_plan_command_without_site_packages(tmp_path):
    root = tmp_path / "source"
    root.mkdir()
    old = tmp_path / "old.json"
    old.write_text("{}", encoding="utf8")
    (root / "one.brs").write_bytes(b"record")
    result = subprocess.run([sys.executable, "-B", "-S", "-m", "scripts.preprocessing",
                             "plan_import", str(root), "--old-index", str(old), "--hashes"],
                            capture_output=True, check=True, cwd=Path(__file__).resolve().parents[2])
    file, group = map(json.loads, result.stdout.splitlines())
    assert file["opened"] and group["decision"] == "candidate"
    assert group["new_to_release"] is None
    assert not group["copied"] and not group["decoded"]


def test_manifest_identity_and_zero_dat(tmp_path):
    (tmp_path / "one.cfg").write_bytes(b"cfg")
    data = tmp_path / "one.dat"
    data.touch()
    assert next(e for e in inventory(tmp_path) if e["event"] == "group")["status"] == "empty"
    data.write_bytes(b"samples")
    events = list(inventory(tmp_path, {"hashes": True}))
    plan = list(plan_import(events, {}, {"component_ids": [events[-1]["component_id"]]}))
    assert plan[-1]["reason"] == "known_components"
    assert plan[-1]["new_to_release"] is False
    assert list(plan_import(inventory(tmp_path), {}))[-1]["decision"] == "inspect"


def test_prefix_resume_and_changed_file(tmp_path):
    import osc_tools.io.coverage as module

    config = {"roots": {"october": tmp_path}, "waves": []}
    for name in ["a.brs", "b.brs", "c.brs"]:
        (tmp_path / name).write_bytes(name.encode())
    records = list(module.wave_files(config))
    prefix = list(map(json.dumps, records[:2]))
    (tmp_path / "b.brs").write_bytes(b"new input")
    expected = list(module.wave_files(config))
    with patch.object(module, "inspect_file", wraps=module.inspect_file) as inspected:
        assert list(module.wave_files(config, workers=2, prior=prefix)) == expected
    assert sorted(call.args[0].name for call in inspected.call_args_list) == ["b.brs", "c.brs"]


@pytest.mark.skipif(sys.platform != "win32", reason="Windows path syntax")
def test_unc_conversion_is_idempotent():
    source = r"\\host\share\осциллограммы\data.cfg"
    extended = system_path(source)
    assert str(extended) == r"\\?\UNC\host\share\осциллограммы\data.cfg"
    assert system_path(extended) == extended


def test_split_volume_and_limit_without_extracting(tmp_path):
    (tmp_path / "part.7z.001").write_bytes(b"volume")
    with zipfile.ZipFile(tmp_path / "file.zip", "w") as archive:
        archive.writestr("record.cfg", b"config")
    with patch("osc_tools.io.inventory.ArchiveReader.extract", side_effect=AssertionError):
        events = list(inventory(tmp_path, {"archives": "list"}))
    assert any(e.get("error") == "volume_not_supported" for e in events)
    with pytest.raises(ValueError):
        list(inventory(tmp_path, {"archives": "list", "header_bytes": 1}))
