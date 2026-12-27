"""Assemble the closed-transfer search profile from an explicit allowlist."""
import argparse
import hashlib
import json
from pathlib import Path
import shutil
import zipfile

FILES = ("osc_tools/__init__.py", "osc_tools/io/__init__.py", "osc_tools/io/collection.py",
         "osc_tools/io/archive_reader.py", "osc_tools/io/inventory.py", "osc_tools/io/format_detection.py")


def build(destination):
    repo = Path(__file__).resolve().parents[1]
    destination.mkdir(parents=True, exist_ok=False)
    for name in FILES:
        target = destination / name
        target.parent.mkdir(exist_ok=True, parents=True)
        shutil.copyfile(repo / name, target)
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
        "config.example.json": dict(device="", roots={"raw": "", "exports": "", "new": ""}, destination="")
    }.items():
        (destination / name).write_text(json.dumps(config, indent=2), encoding="utf8")
    files = {p.relative_to(destination).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
             for p in sorted(destination.rglob("*")) if p.is_file()}
    manifest = dict(profile="search-1", python="3.13", required=[], optional=["7-Zip for 7z/RAR"],
                    files=files)
    (destination / "package.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    archive = destination.with_suffix(".zip")
    with zipfile.ZipFile(archive, "x", compression=zipfile.ZIP_DEFLATED) as z:
        for name in [*files, "package.json"]:
            z.write(destination / name, name)
    return archive


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("destination", type=Path)
    print(build(parser.parse_args().destination))
