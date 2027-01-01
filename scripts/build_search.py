"""Assemble a portable preprocessing profile from an explicit allowlist."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import zipfile

FILES = ("osc_tools/__init__.py", "osc_tools/io/__init__.py", "osc_tools/io/collection.py",
         "osc_tools/io/archive_reader.py", "osc_tools/io/inventory.py", "osc_tools/io/format_detection.py")


COMTRADE_FILES = tuple(f for f in FILES if f != "osc_tools/io/collection.py") + (
    "osc_tools/core/__init__.py", "osc_tools/core/channels.py", "osc_tools/core/comtrade_custom.py",
    "osc_tools/io/cfg.py", "osc_tools/io/oscillogram.py", "osc_tools/io/comtrade_pair.py")


CFG_FILES = ("osc_tools/__init__.py", "osc_tools/io/__init__.py", "osc_tools/io/cfg.py",
             "osc_tools/core/__init__.py", "osc_tools/core/channels.py") + tuple(
    f"osc_tools/data_management/{module}.py"
    for module in ("__init__", "channel_phases", "analog_plan", "reviewed_names", "voltage_review", "cfg_names", "name_stage")
)
CSV_FILES = COMTRADE_FILES + ("osc_tools/io/position_csv.py", "osc_tools/verify_csv.py")
PIPELINE_FILES = tuple(dict.fromkeys((*CFG_FILES, *CSV_FILES))) + (
    "osc_tools/io/sample_table.py", "osc_tools/io/label_projection.py", "osc_tools/io/frequencies.py", "osc_tools/data_management/pipeline.py",
    "osc_tools/features/__init__.py", "osc_tools/features/position_norm.py",
    "osc_tools/features/legacy_nominals.py", "osc_tools/prepare.py",
    "osc_tools/features/feature_frame.py", "osc_tools/features/phasor.py",
    "osc_tools/features/polar.py", "osc_tools/ml/__init__.py", "osc_tools/ml/labels.py",
    "osc_tools/data_management/split_audit.py", "osc_tools/data_management/label_coverage.py",
    "osc_tools/core/group_split.py", "osc_tools/data_management/source_splits.py",
    "osc_tools/data_management/feature_cache.py", "osc_tools/data_management/checked_precompute.py",
)
PROFILES = {"csv": CSV_FILES, "search": FILES, "comtrade": COMTRADE_FILES,
            "cfg": CFG_FILES, "pipeline": PIPELINE_FILES}


def build(destination, profile="search"):
    if profile not in PROFILES:
        raise ValueError("unknown profile")
    repo = Path(__file__).resolve().parents[1]
    destination.mkdir(parents=True, exist_ok=False)
    for name in PROFILES[profile]:
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(repo / name, target)
    if profile in ("cfg", "csv", "pipeline"):
        shutil.copyfile(repo / "docs/preprocessing/PORTABLE.md", destination / "README.md")
    if profile == "cfg":
        (destination / "demo.cfg").write_bytes(
            b"demo,x,1999\n1,0A,1D\n1,Trip,,,0\n50\n1\n1000,1\n"
            b"01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.000000\nASCII\n1\n")
        (destination / "demo.py").write_text(
            'from pathlib import Path\nfrom osc_tools.io.cfg import parse_cfg\n'
            'from osc_tools.data_management.cfg_names import plan_names\n'
            'raw = Path(__file__).with_suffix(".cfg").read_bytes()\n'
            'print(parse_cfg(raw).revision)\n'
            'result, rows = plan_names(raw, {}, {"Trip":"TRIP"}, profile="dictionary")\nprint(rows[0])\nprint(result.decode())\n',
            encoding="utf8")
        return _package(destination, "cfg-3", [], [])
    if profile in ("comtrade", "csv", "pipeline"):
        import tomllib

        metadata = repo / "scripts/portable/pyproject.toml"
        required = tomllib.loads(metadata.read_text(encoding="utf8"))["project"]["optional-dependencies"]["signals"]
        if profile == "comtrade":
            shutil.copyfile(repo / "docs/preprocessing/COMTRADE.md", destination / "README.md")
        demo = destination / "sample"
        demo.mkdir()
        (demo / "demo.cfg").write_bytes(
            b"DEMO,REC,2013\n2,1A,1D\n1,I,A,,A,1,0,0,-10,10,1,1,S\n1,Trip,,,0\n"
            b"50\n1\n1000,2\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\nASCII\n1\n0,0\n0,0\n")
        (demo / "demo.dat").write_bytes(b"1,0,1,0\n2,1000,2,1\n")
        if profile == "csv":
            (destination / "demo.py").write_text(
                'from pathlib import Path\nfrom osc_tools.io.position_csv import export_csv, pair_record\n'
                'base = Path(__file__).resolve().parent\n'
                'record = pair_record(base / "sample/demo.cfg", "demo-version")\n'
                'export_csv([record], base / "wide")\n', encoding="utf8")
        if profile == "pipeline":
            shutil.copyfile(metadata, destination / "pyproject.toml")
            (destination / "digital.csv").write_text(
                "Key,universal_code\nTrip,TRIP\n", encoding="utf8")
        versions = {"csv":"csv-6", "pipeline":"pipeline-12", "comtrade":"comtrade-7"}
        return _package(destination, versions[profile], required, [])
    guide = repo / "notebooks/001_run_search_oscillograms_guide.ipynb"
    book = json.loads(guide.read_text(encoding="utf8"))
    book["cells"] = [cell for cell in book["cells"] if "search-profile" in cell["metadata"].get("tags", [])]
    if not book["cells"] or any(cell.get("outputs") for cell in book["cells"]):
        raise ValueError("missing profile or unexpected notebook output")
    book["metadata"] = {"kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}}
    (destination / guide.name).write_text(json.dumps(book, ensure_ascii=False, indent=1), encoding="utf8")
    shutil.copyfile(repo / "docs/preprocessing/TRANSFER.md", destination / "README.md")
    demo = destination / "sample"
    demo.mkdir()
    cfg = b"DEMO,REC,1999\n1,1A,0D\n1,U,A,,V,1,0,0,-10,10,1,1,S\n50\n1\n1000,1\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.000000\nASCII\n1\n"
    dat = b"1,0,1\r\n"
    (demo / "demo.cfg").write_bytes(cfg)
    (demo / "demo.dat").write_bytes(dat)
    with zipfile.ZipFile(demo / "sample.zip", "w") as z:
        z.writestr("inside/demo.cfg", cfg)
        z.writestr("inside/demo.dat", dat)
        z.writestr("inside/another.cfg", cfg)
        z.writestr("inside/another.dat", b"1,0,2\r\n")
    for name, config in {
        "sample.json": dict(device="demo", roots={"demo": "sample"}, destination="sample-output"),
        "config.example.json": dict(device="", roots={"source_1": ""}, destination="")
    }.items():
        (destination / name).write_text(json.dumps(config, indent=2), encoding="utf8")
    return _package(destination, "search-1", [], ["7-Zip for 7z/RAR"])


def _package(destination, profile, required, optional):
    files = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(destination.rglob("*")) if p.is_file()}
    manifest = dict(profile=profile, python="3.12" if profile.partition("-")[0] in ("cfg", "csv", "pipeline") else "3.13", required=required, optional=optional,
                    files=files)
    (destination / "package.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    archive = destination.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in [*files, "package.json"]:
            z.write(destination / name, name)
    return archive


def build_wheel(destination):
    """Build offline from a fresh pipeline export, never from the project root."""
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory() as tmp:
        root = Path(tmp)
        package = root / "pipeline"
        build(package, "pipeline")
        subprocess.run(
            [sys.executable, "-B", "-m", "pip", "wheel", "--no-index",
             "--disable-pip-version-check", "--no-cache-dir", "--no-build-isolation",
             "--no-deps", "--wheel-dir", str(root), "."],
            cwd=package, check=True,
        )
        wheel, = root.glob("*.whl")
        with zipfile.ZipFile(wheel) as archive:
            included = {name for name in archive.namelist() if ".dist-info/" not in name}
            if included != set(PIPELINE_FILES):
                raise ValueError("wheel contents differ from pipeline allowlist")
        target = destination / wheel.name
        with target.open("xb") as stream:
            stream.write(wheel.read_bytes())
        return target


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    options = parser.add_mutually_exclusive_group()
    options.add_argument("--profile", choices=tuple(PROFILES), default="search")
    options.add_argument("--wheel", action="store_true", help="build the standalone pipeline wheel")
    args = parser.parse_args()
    print(build_wheel(args.destination) if args.wheel else build(args.destination, args.profile))
