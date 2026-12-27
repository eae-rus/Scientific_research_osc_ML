"""Verified publication, independent mode and recovery."""
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
from unittest.mock import patch
import zipfile

import pytest

from osc_tools.io.collection import collect, verify, restore_sources, _source_path
from osc_tools.io.inventory import system_path


@pytest.fixture
def job(tmp_path):
    source = tmp_path / "source"
    source.mkdir()
    (source / "one.cfg").write_bytes(b"config")
    (source / "one.dat").write_bytes(b"signal")
    return {"roots": {"raw": str(source)}, "destination": str(tmp_path / "out"), "device": "test"}


@pytest.mark.parametrize("fault", [PermissionError(), OSError(28, "disk full"), KeyboardInterrupt()])
def test_interruption_between_components(job, tmp_path, fault):
    out = tmp_path / "out"
    original = shutil.copyfile

    def interrupt(source, target):
        if target.suffix == ".dat":
            raise fault
        return original(source, target)

    with patch("osc_tools.io.collection.shutil.copyfile", side_effect=interrupt):
        if isinstance(fault, KeyboardInterrupt):
            with pytest.raises(KeyboardInterrupt):
                collect(job)
        else:
            assert collect(job)["status"] == "incomplete"
    assert not list((out / "groups").iterdir())
    assert not list((out / "staging").iterdir())
    old = next((out / "journals").glob("*.jsonl"))
    with old.open("ab") as journal:
        journal.write(b'{"run_id":')
    history = old.read_bytes()
    run = json.loads((out / "run.json").read_text())["run_id"]
    result = collect(job, resume=run)
    assert result["status"] == "complete"
    assert result["counts"]["copied"] == 1
    assert old.read_bytes() == history
    assert collect(job, resume=run)["counts"]["verified"] == 1


def test_changed_input_and_output(job, tmp_path):
    original = shutil.copyfile

    def change(source, target):
        Path(source).write_bytes(b"corrupt")
        return original(source, target)

    with patch("osc_tools.io.collection.shutil.copyfile", side_effect=change):
        result = collect(job)
    assert result["status"] == "incomplete"
    assert not list((tmp_path / "out/groups").iterdir())
    (tmp_path / "source/one.cfg").write_bytes(b"config")
    (tmp_path / "source/one.dat").write_bytes(b"signal")
    run = result["run_id"]
    assert collect(job, resume=run)["status"] == "complete"
    next((tmp_path / "out/groups").rglob("*.dat")).write_bytes(b"alter!")
    assert collect(job, resume=run)["counts"]["failed"] == 1


def test_reject_foreign_profile_and_overlap(job, tmp_path):
    for dest in (tmp_path, tmp_path / "source", tmp_path / "source/sub"):
        with pytest.raises(ValueError):
            collect(dict(job, destination=str(dest)))
    run = collect(job)["run_id"]
    with pytest.raises(FileExistsError):
        collect(job)
    for config, token in ((job, "bad"), (dict(job, device="other"), run),
                          (dict(job, formats=["parma"]), run)):
        with pytest.raises(ValueError):
            collect(config, resume=token)
    old = next((tmp_path / "out/journals").glob("*.jsonl"))
    with old.open("ab") as stream:
        stream.write(b"invalid\n")
    with pytest.raises(ValueError):
        collect(job, resume=run)


def test_alias_variants_and_archives(job, tmp_path):
    root = tmp_path / "source"
    nested = io.BytesIO()
    with zipfile.ZipFile(nested, "w") as z:
        z.writestr("zip/other.cfg", b"config")
        z.writestr("zip/other.dat", b"signal")
        z.writestr("zip/two.cfg", b"variant")
        z.writestr("zip/two.dat", b"signal")
        z.writestr("zip/rec.do", b"do")
        z.writestr("zip/rec.d01", b"part")
    with zipfile.ZipFile(root / "nested.zip", "w") as z:
        z.writestr("inner.zip", nested.getvalue())
    result = collect(job, workers=4)
    assert result["status"] == "complete"
    assert verify(job["destination"]) == result
    assert result["counts"]["aliases"] == 1
    assert result["counts"]["copied"] == 3
    assert result["counts"]["legacy_conflicts"] == 1
    out = tmp_path / "out"
    table = json.loads((out / "_hash_table.json").read_text(encoding="utf8"))
    assert len(table) == 1 and next(iter(table.values()))[0] == "rec.do"
    assert len(list((out / "groups").rglob("*.cfg"))) == 2
    assert collect(job, resume=result["run_id"])["counts"]["verified"] == 3


def test_missing_source_on_resume(job, tmp_path):
    state = collect(job)
    (tmp_path / "source/one.dat").unlink()
    assert collect(job, resume=state["run_id"])["status"] == "incomplete"


def test_conflict_retains_each_original_folder_and_cfg_after_transfer(job, tmp_path):
    """A flat MD5 table cannot tell which of two configurations came from each folder."""
    import hashlib

    src = tmp_path / "source"
    key = hashlib.md5(b"signal").hexdigest()
    # A renamed duplicate plus a genuinely different interpretation of the same DAT.
    for folder, name, cfg in (("mirror", key, b"config"), ("second", "one", b"changed")):
        directory = src / folder
        directory.mkdir()
        (directory / (name + ".cfg")).write_bytes(cfg)
        (directory / (name + ".dat")).write_bytes(b"signal")
    result = collect(job)
    assert result["counts"]["copied"] == 2 and result["counts"]["aliases"] == 1
    dest = tmp_path / "received"
    shutil.copytree(job["destination"], dest)
    src.rename(tmp_path / "offline")
    assert verify(dest) == result
    assert key not in json.loads((dest / "_hash_table.json").read_bytes())
    assert json.loads((dest / "conflicts.json").read_bytes()) == [key]
    originals = json.loads((dest / "_source_paths.json").read_bytes())[key]
    assert set(originals) == {str(src / "one.cfg"), str(src / "mirror" / (key + ".cfg")),
                              str(src / "second/one.cfg")}
    entries = (dest / "journals" / (result["attempt"] + ".jsonl")).read_bytes().splitlines()
    sources, outputs = {}, {}
    for line in entries:
        record = json.loads(line)
        data = record["data"]
        if record["state"] in {"copied", "verified", "origin"}:
            cfg = next(p for p in data["components"] if p["role"] == ".cfg")
            sources[cfg["path"]] = data["component_id"]
        elif record["state"] == "outputs":
            relative = next(p for p in data["paths"] if p.endswith(".cfg"))
            outputs[data["component_id"]] = (dest / relative).read_bytes()
    assert {name: outputs[k] for name, k in sources.items()} == {
        "one.cfg": b"config", f"mirror/{key}.cfg": b"config", "second/one.cfg": b"changed"}


def test_raw_dfr_and_long_path(job, tmp_path):
    folder = system_path(tmp_path / "source").joinpath(*(["длинный_путь"] * 22))
    folder.mkdir(parents=True)
    for name in ("x.dfr", "y.dfr"):
        (folder / name).write_bytes(name.encode())
    result = collect(job)
    assert result["counts"]["copied"] == 2
    assert len({p.parent for p in (tmp_path / "out/groups").rglob("*.dfr")}) == 1


def test_empty_dfr_never_reported_as_complete(job, tmp_path):
    (tmp_path / "source/empty.dfr").touch()
    report = collect(job)
    assert report["status"] == "incomplete"
    assert report["counts"]["review"] == 1
    assert not list((tmp_path / "out/groups").rglob("*.dfr"))
    assert verify(job["destination"]) == report


def test_progress_and_selective_content_reads(job, tmp_path):
    source = tmp_path / "source"
    for name in ("notes.txt", "x.dfr", "extra.brs"):
        (source / name).write_bytes(b"not requested")
    with zipfile.ZipFile(source / "data.zip", "w") as z:
        z.writestr("ignored.brs", b"outside profile")
        z.writestr("test.cfg", b"test")
        z.writestr("test.dat", b"data")
    events = []
    from osc_tools.io.inventory import inspect_file
    with patch("osc_tools.io.inventory.inspect_file", wraps=inspect_file) as inspect:
        report = collect(dict(job, formats=["pair"]), progress=events.append)
    hashed = {call.args[0].name for call in inspect.call_args_list if call.kwargs["hashes"]}
    assert hashed == {"one.cfg", "one.dat", "test.cfg", "test.dat"}
    assert report["status"] == "complete" and report["counts"]["copied"] == 2
    assert events[0]["phase"] == "start" and events[-1]["phase"] == "finished"
    assert events[0]["counts"]["copied"] == 0
    assert events[-1]["counts"] == report["counts"]
    assert events[-1]["scanned"] == 9
    checks = []
    assert verify(job["destination"], progress=checks.append) == report
    assert [e["checked"] for e in checks[:-1]] == list(range(checks[-1]["total"] + 1))
    assert checks[-1]["phase"] == "verified"


def test_reordered_roots_with_different_alias_names(job, tmp_path):
    other = tmp_path / "alias"
    other.mkdir()
    for suffix in ("cfg", "dat"):
        shutil.copyfile(tmp_path / "source" / ("one." + suffix), other / ("two." + suffix))
    job["roots"]["alias"] = str(other)
    result = collect(job)
    job["roots"] = dict(reversed(job["roots"].items()))
    repeated = collect(job, resume=result["run_id"])
    assert repeated["status"] == "complete"
    assert repeated["counts"]["verified"] == repeated["counts"]["aliases"] == 1


def test_missing_archiver_is_visible(job, tmp_path):
    (tmp_path / "source/a.7z").write_bytes(b"7z\xbc\xaf\x27\x1c")
    with patch("osc_tools.io.archive_reader.shutil.which", return_value=None), \
         patch("osc_tools.io.archive_reader.subprocess.run", side_effect=FileNotFoundError):
        result = collect(job)
    assert result["status"] == "incomplete"
    assert result["counts"]["issues"] >= 1
    assert "missing_7zip" in next((tmp_path / "out/journals").glob("*.jsonl")).read_text(encoding="utf8")


def test_legacy_zip_subfolder(job, tmp_path):
    from osc_tools.data_management.search import SearchOscillograms

    with zipfile.ZipFile(tmp_path / "source/sub.zip", "w") as z:
        z.writestr("nested/two.cfg", b"meta")
        z.writestr("nested/two.dat", b"signal-two")
    search = SearchOscillograms()
    assert search.copy_new_oscillograms(tmp_path / "source", tmp_path / "out") == 2
    assert next((tmp_path / "out").rglob("two.dat")).read_bytes() == b"signal-two"


def test_transfer_verifier(job, tmp_path):
    report = collect(job)
    root = tmp_path / "out"
    shutil.copytree(root, tmp_path / "received")
    assert verify(tmp_path / "received") == report
    next((root / "groups").rglob("*.cfg")).write_bytes(b"wrong")
    with pytest.raises(ValueError):
        verify(root)


def test_original_paths_and_offline_recovery(job, tmp_path):
    source = tmp_path / "source"
    with zipfile.ZipFile(source / "data.zip", "w") as z:
        z.writestr("folder/alias.cfg", b"config")
        z.writestr("folder/alias.dat", b"signal")
    out = tmp_path / "out"
    report = collect(job)
    table = json.loads((out / "_hash_table.json").read_text(encoding="utf8"))
    key, = table
    assert table[key] == ["one.cfg", str(source / "one.cfg")]
    paths = json.loads((out / "_source_paths.json").read_text(encoding="utf8"))
    assert set(paths[key]) == {table[key][1], str(source / "data.zip") + "!/folder/alias.cfg"}
    source.rename(tmp_path / "offline")
    recovered = restore_sources(out)
    for name in ("_hash_table.json", "_source_paths.json", "conflicts.json"):
        assert (out / name).read_bytes() == (recovered / name).read_bytes()
    assert verify(out) == report


def test_unc_original():
    part = {"path": "подстанция/a.cfg", "chain": []}
    assert _source_path(r"\\?\UNC\server\share", part) == r"\\server\share\подстанция\a.cfg"


def test_portable_archive_cli_python_and_001(tmp_path, job):
    import hashlib
    import os
    from scripts.build_search import build

    archive = build(tmp_path / "build")
    folder = tmp_path / "portable"
    with zipfile.ZipFile(archive) as z:
        z.extractall(folder)
    package = json.loads((folder / "package.json").read_text())
    for name, digest in package["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    env = {k: v for k, v in os.environ.items() if not k.upper().startswith(("PYTHON", "PHASE6_"))}
    env["PATH"] = ""
    cmd = [sys.executable, "-B", "-S", "-m", "osc_tools.io.collection"]
    kwargs = dict(cwd=folder, env=env, check=True, capture_output=True)
    sample = json.loads((folder / "sample.json").read_text())
    result = json.loads(subprocess.run(cmd + ["sample.json"], **kwargs).stdout)
    assert result["status"] == "complete"
    assert result["counts"]["copied"] == 2 and result["counts"]["aliases"] == 1
    again = json.loads(subprocess.run(cmd + ["sample.json", "--resume", result["run_id"]], **kwargs).stdout)
    assert again["counts"]["verified"] == 2 and not again["counts"]["copied"]
    assert json.loads(subprocess.run(cmd + ["--verify", "sample-output"], **kwargs).stdout) == again

    config = dict(sample, roots={"demo": str(folder / "sample")}, destination=str(tmp_path / "api"))
    api = collect(config)
    assert api["counts"] == result["counts"]
    config["destination"] = str(tmp_path / "book")
    (folder / "config.json").write_text(json.dumps(config), encoding="utf8")
    code = """
import json, sys
from pathlib import Path
book = json.loads(next(Path.cwd().glob('001*')).read_text(encoding='utf8'))
cells = {c['id']: ''.join(c['source']) for c in book['cells'] if c['cell_type'] == 'code'}
for code in cells.values():
    exec(code)
assert not mode and 'result' not in globals()
for action in ('new', 'resume', 'verify'):
    params = cells['config'].replace('mode = ""', 'mode = ' + repr(action))
    exec(params.replace('settings_file = ""', 'settings_file = "config.json"'))
    exec(cells['new'])
    exec(cells['resume'])
    assert result['status'] == 'complete'
    if action == 'new':
        assert result['counts']['copied'] == 2
assert result['counts']['verified'] == 2
assert Path(collection.__file__).resolve().is_relative_to(Path.cwd())
assert not {'numpy','polars','tqdm','torch'} & set(sys.modules)
"""
    subprocess.run([sys.executable, "-B", "-S", "-c", code], **kwargs)
    expected = {f.relative_to(folder / "sample-output/groups"): f.read_bytes()
                for f in (folder / "sample-output/groups").rglob("*") if f.is_file()}
    for kind in ("book", "api"):
        root = tmp_path / kind / "groups"
        assert expected == {f.relative_to(root): f.read_bytes() for f in root.rglob("*") if f.is_file()}


@pytest.mark.parametrize("key,value,blocked", [
    ("Symbolic Link", "", False), ("Hard Link", "other.dat", True),
    ("Symbolic Link", "target", True), ("Copy Link", "other.cfg", True),
    ("Alternate Stream", "+", True),
])
def test_rar_link_fields(tmp_path, key, value, blocked):
    from osc_tools.io.archive_reader import ArchiveReader

    path = tmp_path / "input.rar"
    path.write_bytes(b"Rar!\x1a\x07\x01\x00")
    fields = {"Path": "one.dat", "Size": "7", "Hard Link": "", "Symbolic Link": "",
              "Copy Link": "", "Alternate Stream": "-"}
    fields[key] = value
    with patch("osc_tools.io.archive_reader.subprocess.run") as run:
        run.return_value.stdout = "\r\n".join(f"{k} = {v}" for k, v in fields.items()).encode()
        assert ArchiveReader(seven_zip="7z").list(path)[0]["link"] is blocked
