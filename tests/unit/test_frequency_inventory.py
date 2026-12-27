import csv
import hashlib
import json
from pathlib import Path

import pytest

from osc_tools.data_management import processing
from statistical_processing.statistical_processing import StatisticalProces


@pytest.fixture
def records(tmp_path):
    root = tmp_path / "f_network = 60 and f_rate = 20"
    root.mkdir()
    for name, rates in (("good", "1\n1000.01,2"), ("multi", "2\n1000,1\n2000,2"),
                        ("zero", "0\n0,2"), ("fraction", "1\n1000.5,2")):
        (root / f"{name}.CFG").write_text(
            "TEST,DEMO,1999\n1,1A,0D\n1,I,A,,A,1,0,0,-10,10,1,1,S\n"
            f"50.01\n{rates}\n01/01/2020,00:00:00.000000\n"
            "01/01/2020,00:00:00.010000\nASCII\n1\n", encoding="utf8")
        (root / f"{name}.DAT").write_bytes(b"1,0,1\n2,1000,2\n")
    (root / "orphan.dat").write_bytes(b"orphan")
    return root


def test_frequency_consumers_agree_and_do_not_move(records, tmp_path):
    before = {p: p.read_bytes() for p in records.iterdir()}
    assert processing.extract_frequencies(records / "good.CFG") == (50, 1000)
    for name in ("multi", "zero", "fraction"):
        assert processing.extract_frequencies(records / f"{name}.CFG") == (0, 0)
    result = processing.grouping_by_sampling_rate_and_network(records)
    assert {r["status"] for r in result} == {
        "ready", "multiple_rates", "zero_rates", "non_integer", "missing_cfg"}
    assert StatisticalProces().frequency_statistics(records) == {50: {1000: 1}}
    out = tmp_path / "summary.csv"
    assert len(processing.process_dat_files(records, out)) == 4
    with out.open(encoding="utf8") as f:
        assert list(csv.reader(f))[1:] == [
            ["1", "50", "1000", "good.DAT", hashlib.md5(before[records / "good.DAT"]).hexdigest()]]
    with pytest.raises(FileExistsError):
        processing.process_dat_files(records, out)
    with pytest.raises(ValueError):
        processing.grouping_by_sampling_rate_and_network(records, destination=records / "out")
    assert before == {p: p.read_bytes() for p in records.iterdir()}


def test_trigger_and_different_cfg_under_one_dat(records):
    index = {}
    path = records / "multi.CFG"
    result = processing.detect_date(path, records, "utf8", index)
    assert result["trigger_date"]["second"] == "00.010000"
    assert result["delay_ns"] == 10_000_000
    path.write_bytes(path.read_bytes().replace(b".010000", b".011000"))
    with pytest.raises(ValueError, match="conflicting"):
        processing.detect_date(path, records, "utf8", index)
    assert processing.detect_date(path, records, "utf8")["delay_ns"] == 11_000_000


def test_002_stages_only_verified_copies(records, tmp_path):
    notebook = Path(__file__).resolve().parents[2] / "notebooks/002_run_processing_oscillograms_guide.ipynb"
    cells = json.loads(notebook.read_text(encoding="utf8"))["cells"]
    scope = {"project_root": str(tmp_path)}
    before = {p: p.read_bytes() for p in records.iterdir()}
    for i in (2, 4, 6, 8):
        if i == 4:
            scope["input_dir"] = str(records)
        exec("".join(cells[i]["source"]), scope)
    assert len(list(scope["work"].rglob("record.cfg"))) == 1
    assert before == {p: p.read_bytes() for p in records.iterdir()}


def test_comtrade_package_runs_from_clean_directory(tmp_path):
    import os
    import subprocess
    import sys
    import zipfile
    from scripts.build_search import build, COMTRADE_FILES

    archive = build(tmp_path / "package", profile="comtrade")
    folder = tmp_path / "unpacked"
    with zipfile.ZipFile(archive) as z:
        assert set(z.namelist()) == set(COMTRADE_FILES) | {
            "README.md", "sample/demo.cfg", "sample/demo.dat", "package.json"}
        z.extractall(folder)
    manifest = json.loads((folder / "package.json").read_text(encoding="utf8"))
    for name, digest in manifest["files"].items():
        assert hashlib.sha256((folder / name).read_bytes()).hexdigest() == digest
    example = (folder / "README.md").read_text(encoding="utf8").split("```python\n")[1].split("```")[0]
    env = {k: v for k, v in os.environ.items()
           if k.upper() not in ("PYTHONPATH", "OSC_FORMATS_BRIDGE", "DOTNET_ROOT")}
    env["PATH"] = ""
    output = subprocess.check_output([sys.executable, "-B", "-c", example],
                                     cwd=folder, env=env, text=True, timeout=60)
    assert output.strip() == hashlib.sha256((folder / "sample/demo.dat").read_bytes()).hexdigest()
