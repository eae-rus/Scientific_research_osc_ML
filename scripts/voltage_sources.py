"""Build local paired source header index from P3, without reading DAT samples."""
import json
from hashlib import sha256
from pathlib import Path
from concurrent.futures import ThreadPoolExecutor

ROOT = Path("private/preprocessing")
OUT = ROOT / "names08/voltage-v4"
CONFIG = json.loads((ROOT / "config.json").read_text("utf8"))


def header(item):
    wave, path, digest, md5 = item
    try:
        data = path.read_bytes()
        if sha256(data).hexdigest() != digest or not path.with_suffix(".dat").is_file():
            return
        try:
            lines = data.decode("utf-8-sig").splitlines()
        except UnicodeError:
            lines = data.decode("cp1251").splitlines()
        n = int(lines[1].split(",")[1].strip()[:-1])
        rows = [line.split(",")[1:5] for line in lines[2:n+2]]
        if n and len(rows) == n and all(len(r) == 4 for r in rows):
            return json.dumps([wave, str(path), digest, md5, rows], ensure_ascii=False)
    except (ValueError, IndexError, OSError):
        return


def index():
    OUT.mkdir(exist_ok=True)
    roots = [CONFIG["roots"]["october"], *CONFIG["waves"]]
    pairs = {}
    for row in map(json.loads, (ROOT / "scan03.jsonl").open(encoding="utf8")):
        if row.get("md5") and row["path"].lower().endswith((".cfg", ".dat")):
            pairs[row["wave"], row["path"].lower()] = row
    items = []
    for (wave, name), row in pairs.items():
        dat = pairs.get((wave, name[:-4]+".dat"))
        if name.endswith(".cfg") and dat:
            path = Path("\\\\?\\" + roots[wave]) / row["path"]
            items.append((wave, path, row["sha256"], dat["md5"]))
    with ThreadPoolExecutor(8) as pool, (OUT / "sources.jsonl").open("x", encoding="utf8") as out:
        for result in pool.map(header, items):
            if result:
                print(result, file=out)


if __name__ == "__main__":
    index()
