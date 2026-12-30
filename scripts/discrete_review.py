"""08c read-only key census and discrete bit evidence on local paired examples."""

from collections import Counter, defaultdict
import csv
from hashlib import md5, sha256
import json
from pathlib import Path
import re

import numpy as np

from osc_tools.data_management.analog_plan import analog_key
from osc_tools.data_management.name_stage import digital_proposal as proposal
from osc_tools.io.discrete_trace import decode
from .digital_headers import ROOT
from .voltage_sources import CONFIG, OUT
from .voltage_table import local_link


def table(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as stream:
        rows = list(csv.DictReader(stream))
    result = {r["Key"]: r["universal_code"] for r in rows}
    if len(result) != len(rows):
        raise ValueError("duplicate dictionary key")
    return result


def write(name, rows):
    with (ROOT / name).open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), delimiter=";")
        writer.writeheader()
        writer.writerows(rows)


def category(name, code):
    tag = code.split(" |")[0] if code else ""
    if tag in ("IFB", "BC", "BC Bypass") or re.search(
        r"РП[ОВ]|РК[ОВ]|выключател|[12]ВВ|[12] ВВ|БК Q|команда (?:от|в)ключ", name, re.I
    ):
        return "1 breaker"
    if tag == "FABT" or "БАВР" in name.upper():
        return "2 БАВР"
    if "АВР" in name.upper():
        return "3 АВР"
    if tag == "RNM" or "ВНР" in name.upper():
        return "4 ВНР"
    if tag == "PDR" or "РНМ" in name.upper():
        return "5 РНМ"
    return "6 other"


def describe(bits):
    x = bits.astype(np.int8)
    changes = np.diff(x)
    rising = np.flatnonzero(changes == 1) + 2
    falling = np.flatnonzero(changes == -1) + 2
    # Only bounded one-sample events, both high and low, no invented boundary edges.
    pulses = np.flatnonzero((x[1:-1] != x[:-2]) & (x[1:-1] != x[2:])) + 2
    return dict(
        count=len(x),
        first=int(x[0]),
        last=int(x[-1]),
        ones=int(x.sum()),
        fraction=float(x.mean()),
        rising=rising.tolist(),
        falling=falling.tolist(),
        single=pulses.tolist(),
        constant=not bool(np.any(changes)),
        packed_little_hex=np.packbits(x, bitorder="little").tobytes().hex(),
    )


def census():
    a, d = map(table, CONFIG["dictionaries"][-2:])
    known = set(d.values()) - {"-", "?", ""}
    paths = {}
    counts = Counter()
    channels = Counter()
    examples = defaultdict(list)
    issues = []
    with (OUT / "sources.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            wave, path, h, key, src = json.loads(line)
            if h in paths:
                continue
            paths[h] = (path, key)
            tags = [analog_key(*r[:2]) for r in src]
            for i, k in enumerate(tags, 1):
                if k not in a:
                    channels["A", k] += 1
                    if len(examples["A", k]) < 2:
                        examples["A", k].append((h, i))
            counts.update(("A", k) for k in set(tags) if k not in a)
    candidates = defaultdict(list)
    seen = set()
    with (ROOT / "digital.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            h, block = json.loads(line)
            if isinstance(block, str):
                issues.append(dict(sha256=h, reason=block))
                continue
            seen.add(h)
            names = [r[1] for r in block]
            counts.update(("D", n) for n in set(names))
            for i, k in enumerate(names, 1):
                channels["D", k] += 1
                if len(examples["D", k]) < 3:
                    examples["D", k].append((h, i))
    assert len(seen) + len(issues) == len(paths)
    write("unsupported.csv", issues)
    old, new = [], []
    for typ, k in sorted(set(counts) | {("D", k) for k in d}):
        code = d.get(k) if typ == "D" else None
        state = (
            ("standard" if k.strip() in known else "absent")
            if code is None
            else ({"-": "skip", "?": "review", "": "blank"}.get(code, "mapped"))
        )
        group = category(k, code) if typ == "D" else "analog"
        hint = proposal(k, code) if typ == "D" else ""
        extra = re.fullmatch(r"U([ABC])([34])КЛ \| phase:\1", k)
        if typ == "A" and extra:
            hint = f"U | CableLine-{extra[2]} | phase: {extra[1]}"
        ex = examples[typ, k]
        h, pos = ex[0] if ex else ("", "")
        path, key = paths[h] if h else ("", "")
        row = dict(
            type=typ,
            Key=k,
            status=state,
            old=code or "",
            group=group,
            proposal=hint,
            headers=counts[typ, k],
            channels=channels[typ, k],
            hash=key,
            sha256=h,
            position=pos,
            CFG=Path(path.removeprefix("\\\\?\\")).as_uri() if path else "",
        )
        (new if state == "absent" else old).append(row)
        if typ == "D" and (
            state == "mapped" or hint or group != "6 other" and state != "standard"
        ):
            for digest, position in ex[:2]:
                candidates[digest].append((position, k, group))
    write("name_review.csv", sorted(old, key=lambda r: (r["group"], -r["headers"])))
    write("new_keys.csv", sorted(new, key=lambda r: (r["group"], -r["headers"])))
    print(
        "counts",
        Counter((r["type"], r["status"]) for r in old + new),
        len(candidates),
        flush=True,
    )
    return candidates, paths, d


def inspect(candidates, paths, d):
    errors = []
    results = []
    with (ROOT / "bits.jsonl").open("w", encoding="utf8") as out:
        for h, items in candidates.items():
            path, key = paths[h]
            path = Path(path)
            try:
                cfg = path.read_bytes()
                dat = path.with_suffix(".dat").read_bytes()
                if sha256(cfg).hexdigest() != h or md5(dat).hexdigest() != key:
                    raise ValueError("changed pair")
                try:
                    lines = cfg.decode("utf-8-sig").splitlines()
                    enc = "utf-8-sig"
                except UnicodeError:
                    lines = cfg.decode("cp1251").splitlines()
                    enc = "cp1251"
                rec = decode(cfg, dat, enc)
                start = 2 + int(lines[1].split(",")[1].strip()[:-1])
                link = local_link(path, key, h)
            except (OSError, IndexError, ValueError, OverflowError) as exc:
                errors.append(dict(sha256=h, reason=str(exc)[:120]))
                continue
            for pos, name, group in items:
                assert name == rec.names[pos - 1]
                fields = lines[start + pos - 1].split(",")
                evidence = describe(rec.bits[:, pos - 1])
                meta = dict(
                    hash=key,
                    sha256=h,
                    CFG=link,
                    position=pos,
                    number=fields[0],
                    name=name,
                    phase=fields[2] if len(fields) == 5 else "",
                    circuit=fields[3] if len(fields) == 5 else "",
                    y=fields[-1],
                    group=group,
                    code=d.get(name),
                    rate=rec.rate,
                    format=rec.representation,
                )
                print(
                    json.dumps(dict(**meta, **evidence), ensure_ascii=False), file=out
                )
                results.append(
                    dict(
                        **meta,
                        **{
                            k: v
                            for k, v in evidence.items()
                            if k != "packed_little_hex"
                        },
                    )
                )
    write("discrete.csv", results)
    if errors:
        write("decode-errors.csv", errors)
    print("samples", len(results), len(errors), Counter(r["group"] for r in results))


if __name__ == "__main__":
    inspect(*census())
