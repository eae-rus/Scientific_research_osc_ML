"""Check the public CLI against the same 002 function used by the notebook."""

import csv
import json
import os
import subprocess
import sys
from zipfile import ZipFile

import pytest

from osc_tools.data_management.pipeline import run_002
from osc_tools.io.position_csv import export_csv
from scripts.build_search import build


@pytest.fixture
def package(tmp_path):
    folder = tmp_path / "external"
    with ZipFile(build(tmp_path / "pipeline", "pipeline")) as archive:
        assert not any(
            "processing.py" in name or "private/" in name for name in archive.namelist()
        )
        archive.extractall(folder)
    return folder


def cli(folder, *options, lightweight=False, expected=0):
    env = {
        k: v
        for k, v in os.environ.items()
        if k.upper() not in ("PYTHONPATH", "OSC_FORMATS_BRIDGE", "DOTNET_ROOT")
    }
    cmd = [sys.executable, "-B"]
    if lightweight:
        cmd.append("-S")
    result = subprocess.run(
        [*cmd, "-m", "osc_tools.prepare", *options],
        cwd=folder,
        env=env,
        check=False,
        capture_output=True,
        text=True,
        timeout=45,
    )
    assert result.returncode == expected, result.stderr
    return result.stdout


def test_cli_and_notebook_function_match(package):
    assert "--wide" in cli(package, "--help", lightweight=True)
    args = ["sample", "--digital", "digital.csv", "--supply", "synthetic"]
    before = {p: p.read_bytes() for p in package.rglob("*") if p.is_file()}
    preview = json.loads(cli(package, *args))
    assert before == {p: p.read_bytes() for p in package.rglob("*") if p.is_file()}
    api = run_002(
        package / "sample",
        ({}, {"Trip": "TRIP"}),
        profile="dictionary",
        supply="synthetic",
    )
    assert preview == api
    written = json.loads(cli(package, *args, "--output", "batch", "--wide"))
    batch = package / "batch"
    assert written == json.loads((batch / "inventory.json").read_text(encoding="utf8"))
    (actual,) = written["records"]
    output = actual.pop("output")
    assert actual == api["records"][0]
    assert output == written["decisions"][0]["output"]
    with (batch / "wide/samples.csv").open(encoding="utf8") as stream:
        rows = list(csv.DictReader(stream))
    assert [(r["version"], r["TRIP"]) for r in rows] == [
        (actual["version"], "0"),
        (actual["version"], "1"),
    ]
    assert (
        len((batch / "wide/positions.jsonl").read_text(encoding="utf8").splitlines())
        == 2
    )
    cli(package, *args, "--output", "batch", expected=2)
    cli(package, *args, "--wide", expected=2)


def test_abort_csv_leaves_no_named_batch(package, monkeypatch):
    from osc_tools.data_management import pipeline

    target = package / "out"

    def fail(records, destination):
        assert records and not target.exists()
        raise OSError("write failure")

    with monkeypatch.context() as patch:
        patch.setattr(pipeline, "export_csv", fail)
        with pytest.raises(OSError, match="write failure"):
            run_002(package / "sample", ({}, {}), destination=target, wide=True)
    assert not target.exists()
    run_002(package / "sample", ({}, {}), destination=target, wide=True)
    assert (target / "wide/samples.csv").is_file()


def test_false_source_coordinates_rejected(package):
    batch = run_002(package / "sample", ({}, {}), destination=package / "out")
    (record,) = batch["records"]
    record["rows"][0]["source_position"] = 9
    with pytest.raises(ValueError, match="channel map"):
        export_csv([record], package / "wrong")
    assert not (package / "wrong").exists()
