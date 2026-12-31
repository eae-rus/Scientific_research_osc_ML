"""Check the public CLI against the same 002 function used by the notebook."""

import csv
import json
import os
import subprocess
import sys
from pathlib import Path
from zipfile import ZipFile

import pytest

from osc_tools.data_management.pipeline import run_002
from osc_tools.io.position_csv import export_csv
from osc_tools.verify_csv import verify_batch
from scripts.build_search import build, build_wheel


@pytest.fixture
def package(tmp_path):
    folder = tmp_path / "external"
    with ZipFile(build(tmp_path / "pipeline", "pipeline")) as archive:
        assert not any(
            "processing.py" in name or "private/" in name for name in archive.namelist()
        )
        archive.extractall(folder)
    return folder


def test_pipeline_documentation(package: Path) -> None:
    import tomllib

    guide = (package / "README.md").read_text(encoding="utf8")
    version = tomllib.loads((package / "pyproject.toml").read_text(encoding="utf8"))[
        "project"
    ]["version"]
    for required in (
        version,
        "--digital-only",
        "CheckedPrecompute",
        "audit_release",
        "trailing-window-1",
        "LabelProfile",
        "compare_contacts",
        "compare_window",
        "sample_overlaps",
    ):
        assert required in guide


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
    report = subprocess.check_output(
        [sys.executable, "-B", "-E", "-m", "osc_tools.verify_csv", "batch"],
        cwd=package,
        timeout=45,
    )
    assert json.loads(report) == verify_batch(batch)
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


def test_moved_batch_checks_every_occurrence(package, tmp_path):
    import shutil

    for name in ("b", "c"):
        sibling = package / "sample" / name
        sibling.mkdir()
        for suffix in ("cfg", "dat"):
            shutil.copyfile(
                package / f"sample/demo.{suffix}", sibling / f"demo.{suffix}"
            )
        (sibling / "demo.hdr").write_bytes(b"another version")
    run_002(package / "sample", ({}, {}), destination=package / "batch", wide=True)
    moved = tmp_path / "moved"
    (package / "batch").rename(moved)
    assert verify_batch(moved) == {
        "versions": 2,
        "samples": 4,
        "values": 8,
        "positions": 4,
        "excluded": 0,
        "occurrences": {"copied": 3},
    }
    inventory = moved / "inventory.json"
    data = json.loads(inventory.read_text(encoding="utf8"))
    data["decisions"][0]["pair"] = 9
    inventory.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="occurrence"):
        verify_batch(moved)


@pytest.mark.parametrize(
    "defect",
    ["missing", "extra", "version", "time", "digital", "analog", "ledger", "header"],
)
def test_verify_corrupt_output(package, defect):
    folder = package / "batch"
    run_002(package / "sample", ({}, {}), destination=folder, wide=True)
    path = folder / "wide/samples.csv"
    with path.open(encoding="utf8", newline="") as f:
        rows = list(csv.reader(f))
    if defect == "ledger":
        path = folder / "wide/positions.jsonl"
        path.write_text(
            path.read_text(encoding="utf8").replace(
                '"source_position": 1', '"source_position": 2', 1
            ),
            encoding="utf8",
        )
    else:
        if defect == "missing":
            rows.pop()
        elif defect == "extra":
            rows.append(rows[-1])
        elif defect == "header":
            rows[0][-1] = rows[0][-2]
        else:
            rows[-1][["version", "time", "analog", "digital"].index(defect)] = "12"
        with path.open("w", newline="", encoding="utf8") as f:
            csv.writer(f).writerows(rows)
    before = path.read_bytes()
    with pytest.raises(
        ValueError, match="extra CSV rows" if defect == "extra" else "mismatch"
    ):
        verify_batch(folder)
    assert path.read_bytes() == before


def test_light_wheel_in_external_project(tmp_path):
    from importlib.metadata import PackageNotFoundError, version

    try:
        version("pip")
        major, minor, *_ = version("setuptools").split(".")
    except PackageNotFoundError:
        pytest.skip("offline build requires pip and setuptools")
    if (int(major), int(minor)) < (70, 1):
        pytest.skip("offline wheel build requires setuptools >= 70.1")
    wheel = build_wheel(tmp_path / "dist")
    target = tmp_path / "external"
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-m",
            "pip",
            "install",
            "--no-index",
            "--disable-pip-version-check",
            "--no-deps",
            "--no-compile",
            "--target",
            str(target),
            str(wheel),
        ],
        check=True,
        cwd=tmp_path,
        timeout=60,
    )
    subprocess.run(
        [
            sys.executable,
            "-B",
            "-E",
            "-S",
            "-c",
            (
                "from osc_tools.data_management.name_stage import plan_cfg; "
                "import osc_tools.data_management as data; "
                "assert callable(plan_cfg) and data.__all__ == []"
            ),
        ],
        check=True,
        cwd=target,
        timeout=30,
    )


@pytest.mark.parametrize("defect", ["cfg", "hdr", "size", "path", "sidecar", "repeat"])
def test_verify_component_links(package, defect):
    folder = package / "batch"
    (package / "sample/demo.hdr").write_bytes(b"sidecar")
    data = run_002(package / "sample", ({}, {}), destination=folder, wide=True)
    row = data["decisions"][0]
    components = {part["role"]: part for part in row["components"]}
    if defect in ("cfg", "hdr"):
        components["." + defect]["sha256"] = "0" * 64
    elif defect == "size":
        components[".dat"]["size"] += 1
    elif defect == "sidecar":
        components[".hdr"]["path"] = "elsewhere/demo.hdr"
    elif defect == "path":
        row["dat"] = "other.dat"
    else:
        data["decisions"].append(row)
    (folder / "inventory.json").write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="occurrence"):
        verify_batch(folder)


def test_same_dat_different_cfg_and_time_report(package):
    cfg = package / "sample/demo.cfg"
    dat = cfg.with_suffix(".dat")
    dat.write_bytes(dat.read_bytes().replace(b"2,1000,", b"2,3200,"))
    cfg.with_name("scaled.cfg").write_bytes(
        cfg.read_bytes().replace(b",A,1,0,0,", b",A,3,0,0,")
    )
    cfg.with_name("scaled.dat").write_bytes(dat.read_bytes())
    folder = package / "batch"
    data = run_002(package / "sample", ({}, {}), destination=folder, wide=True)
    records = data["records"]
    assert len(records) == 2
    assert len({r["dat_hash"] for r in records}) == 1
    assert len({r["version"] for r in records}) == 2
    with (folder / "wide/samples.csv").open(encoding="utf8", newline="") as f:
        assert [float(row["I"]) for row in csv.DictReader(f)] == [1, 2, 3, 6]
    report = verify_batch(folder, clocks=True)
    assert report["occurrences"] == {"copied": 2}
    assert set(report["clocks"]) == {r["version"] for r in records}
    for timing in report["clocks"].values():
        assert timing["max_reader_error_us"] == pytest.approx(2200, abs=0.001)


def test_digital_batch_is_portable(package: Path) -> None:
    args = ["sample", "--digital", "digital.csv", "--digital-only"]
    cli(package, *args, expected=2)
    cli(package, *args, "--wide", "--output", "bad", expected=2)
    assert not (package / "bad").exists()
    with pytest.raises(ValueError, match="one CSV profile"):
        run_002(
            package / "sample",
            ({}, {}),
            destination=package / "bad",
            wide=True,
            digital_only=True,
        )
    batch = json.loads(cli(package, *args, "--output", "batch"))
    assert batch["csv_profile"] == "digital"
    moved = (package / "batch").rename(package / "copy")
    assert not (moved / "wide").exists()
    with (moved / "digital/samples.csv").open(encoding="utf8") as stream:
        rows = csv.DictReader(stream)
        assert rows.fieldnames == ["version", "Time", "D__1"]
        assert [row["D__1"] for row in rows] == ["0", "1"]
    report = verify_batch(moved, clocks=True)
    assert (
        report["values"] == 2
        and report["excluded"] == 1
        and report["csv_profile"] == "digital"
    )
    batch["csv_profile"] = "../another"
    (moved / "inventory.json").write_text(json.dumps(batch), encoding="utf8")
    with pytest.raises(ValueError, match="unknown CSV profile"):
        verify_batch(moved)
