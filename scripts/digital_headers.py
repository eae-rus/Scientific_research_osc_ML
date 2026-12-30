"""Private digital header cache keyed by verified P3 CFG digest."""

import json
from concurrent.futures import ThreadPoolExecutor
from hashlib import sha256
from pathlib import Path
from .voltage_sources import OUT

ROOT = OUT.parent / "names-08c"


def load(item):
    digest, path = item
    try:
        data = Path(path).read_bytes()
        if sha256(data).hexdigest() != digest:
            return digest, "changed"
        try:
            lines = data.decode("utf-8-sig").splitlines()
        except UnicodeDecodeError:
            lines = data.decode("cp1251").splitlines()
        total, a, d = lines[1].split(",")
        a, d = int(a.strip()[:-1]), int(d.strip()[:-1])
        block = [line.split(",") for line in lines[2 + a : 2 + a + d]]
        if (
            len(block) != d
            or int(total) != a + d
            or any(len(r) not in (3, 5) for r in block)
        ):
            return digest, "ambiguous"
        return digest, block
    except (OSError, ValueError, IndexError):
        return digest, "unsupported"


def main():
    ROOT.mkdir(exist_ok=True)
    lookup = {}
    with (OUT / "sources.jsonl").open(encoding="utf8") as f:
        for line in f:
            _, path, digest, _, _ = json.loads(line)
            lookup.setdefault(digest, path)
    cache = ROOT / "digital.jsonl"
    if cache.exists():
        with cache.open(encoding="utf8") as f:
            for line in f:
                lookup.pop(json.loads(line)[0], None)
    with ThreadPoolExecutor(8) as pool, cache.open("a", encoding="utf8") as out:
        for record in pool.map(load, lookup.items()):
            print(
                json.dumps(record, ensure_ascii=False, separators=(",", ":")), file=out
            )


if __name__ == "__main__":
    main()
