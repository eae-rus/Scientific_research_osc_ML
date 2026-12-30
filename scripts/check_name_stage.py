"""Exercise 08c on closed copies, including reviewed layouts outside 002 clock profiles."""

from collections import Counter
import contextlib
import csv
from osc_tools.core.comtrade_custom import Comtrade
from osc_tools.io.comtrade_parser import ComtradeParser
import io
from itertools import groupby
import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
from urllib.parse import unquote, urlparse

from osc_tools.data_management.name_stage import (
    profile,
    approved_digital,
    cable_triples,
    preview_batch,
    apply_batch,
    preview,
)
from osc_tools.data_management.analog_plan import plan_analogs
from .voltage_sources import CONFIG, OUT
from .analog_review import DEST, read
from .digital_headers import ROOT
from .discrete_review import write


def local(url):
    return Path(unquote(urlparse(url).path[1:]))


def trace_columns(item, parser):
    """Position markers exercise actual wide CSV and narrowed profile selectors."""
    record = Comtrade()
    record._total_samples, record._time_values = 1, [0]
    for kind, names, values in (
        ("A", record._analog_channel_ids, record._analog_values),
        ("D", record._status_channel_ids, record._status_values),
    ):
        for number, r in enumerate(item.rows, 1):
            if r["kind"] == kind:
                names.append(r["final"].strip())
                values.append([number])
    frame = record.to_dataframe()
    wide = next(csv.DictReader(frame.write_csv().splitlines()))
    columns = record.dataframe_channel_map()
    assert len(wide) == len(item.rows) + 1
    profiles = {}
    for mode, split in (
        ("SPEF", parser.split_buses),
        ("PDR", parser.split_buses_for_PDR),
    ):
        section = split(frame, "check.cfg", record)
        if mode == "SPEF":
            section = parser._process_signals_for_SPEF(section)
        for rec in section.to_dicts():
            for column, value in rec.items():
                if column == "file_name" or value is None:
                    continue
                if mode == "PDR" and column not in (
                    "UA BB",
                    "UB BB",
                    "UC BB",
                    "UA CL",
                    "UB CL",
                    "UC CL",
                    "IA",
                    "IB",
                    "IC",
                    "rPDR A",
                    "rPDR B",
                    "rPDR C",
                    "rPDR PS",
                ):
                    continue
                profiles[mode, value] = rec["file_name"] + " / " + column
    for number, r in enumerate(item.rows, 1):
        name = columns[r["kind"], r["position"]]
        assert int(wide[name]) == number
        yield dict(
            sha256=item.cfg_hash,
            kind=r["kind"],
            position=r["position"],
            key=r["key"],
            final=r["final"],
            column=name,
            SPEF=profiles.get(("SPEF", number), "outside SPEF selection"),
            PDR_input=profiles.get(("PDR", number), "outside PDR inputs"),
        )


def main():
    codes = profile(
        *CONFIG["dictionaries"][-2:], DEST / "V3-08b.json", ROOT / "V3-08c.json"
    )
    changed = Counter()
    touched = {}
    for digest, rows in groupby(
        read(OUT / "layout-check.csv"), key=lambda r: r["sha256"]
    ):
        source = [(r["source"], r["phase"], r["circuit"], r["unit"]) for r in rows]
        first = plan_analogs(source, codes[0], reviewed=True)
        after = plan_analogs(
            [(r.name, r.phase, *r.source[2:]) for r in first], codes[0], reviewed=True
        )
        assert [(r.name, r.phase) for r in first] == [(r.name, r.phase) for r in after]
        for r in first:
            if r.reason.startswith(("В3", "author")):
                changed[r.reason] += 1
        touched[str([list(s) for s in source])] = [
            (pos, first[pos - 1].key, name)
            for pos, name in cable_triples(first).items()
        ]
    print("layouts", len(touched), changed)
    d = codes[1]
    actions = []

    seen = set()
    with (OUT / "sources.jsonl").open(encoding="utf8") as f:
        for line in f:
            _, _, h, key, src = json.loads(line)
            if h in seen:
                continue
            seen.add(h)
            for pos, k, name in touched[str(src)]:
                actions.append(
                    dict(
                        sha256=h,
                        kind="A",
                        pos=pos,
                        key=k,
                        old="",
                        target=name,
                        rule="В3-8",
                    )
                )
    with (ROOT / "digital.jsonl").open(encoding="utf8") as f:
        for line in f:
            h, rows = json.loads(line)
            if isinstance(rows, str):
                continue
            for pos, row in enumerate(rows, 1):
                k = row[1]
                result = approved_digital(k, d.get(k))
                if result:
                    name, rule = result
                    actions.append(
                        dict(
                            sha256=h,
                            kind="D",
                            pos=pos,
                            key=k,
                            old=d.get(k),
                            target=name,
                            rule=rule,
                        )
                    )
    write("approved-v2.csv", actions)
    for rule in sorted({r["rule"] for r in actions}):
        rows = [r for r in actions if r["rule"] == rule]
        print(
            rule,
            len(rows),
            len({r["sha256"] for r in rows}),
            Counter(r["key"] for r in rows),
        )

    links = list(
        dict.fromkeys(
            [r["CFG"] for r in read(DEST / "examples.csv")]
            + [
                r["CFG"]
                for r in read(ROOT / "discrete.csv")
                if r["name"]
                in ("D01. РПВ Q1", " O7 Команда отключение 1ВВ", " РНМ В1 Сраб. A")
            ]
            + [
                r["CFG"]
                for r in read(ROOT / "new_keys.csv")
                if r["Key"] in ("UA3КЛ | phase:A", "UA4КЛ | phase:A")
            ]
        )
    )
    cells = json.loads(
        Path("notebooks/002_run_processing_oscillograms_guide.ipynb").read_text("utf8")
    )["cells"]
    with TemporaryDirectory(dir=ROOT) as tmp:
        root = Path(tmp).resolve()
        raw = root / "input"
        raw.mkdir()
        for i, url in enumerate(links):
            for ext in (".cfg", ".dat"):
                shutil.copyfile(local(url).with_suffix(ext), raw / f"{i}{ext}")
        plans, skip = preview_batch(sorted(raw.glob("*.cfg")), codes, root / "check")
        assert not skip, skip
        parser = ComtradeParser(".")
        lineage = [r for item in plans for r in trace_columns(item, parser)]
        write("columns_v2.csv", lineage)
        print("columns", Counter(r["kind"] for r in lineage))
        outputs = apply_batch(plans, root / "result")
        for item, path in zip(plans, outputs, strict=True):
            second = preview(path, codes)
            assert item.result == second.result and second.dat_hash == item.dat_hash
            for i, (a, b) in enumerate(
                zip(
                    item.path.read_bytes().splitlines(True),
                    item.result.splitlines(True),
                    strict=True,
                )
            ):
                if 2 <= i < len(item.rows) + 2:
                    left, right = a.split(b","), b.split(b",")
                    assert left[:1] + left[3:] == right[:1] + right[3:]
                    if item.rows[i - 2]["kind"] == "D":
                        assert left[-1] == right[-1]
                else:
                    assert a == b
        print("direct copies", len(outputs))
        scope = {}
        for i, cell in enumerate(cells):
            if cell["cell_type"] == "code":
                with contextlib.redirect_stdout(io.StringIO()):
                    exec("".join(cell["source"]), scope)
                if i == 2:
                    scope.update(input_dir=raw, ALLOW_CP1251=True)
                if i == 4:
                    scope["private"] = root
                if i == 8:
                    scope["private"] = OUT.parents[1]
        assert not scope["outputs"] and not (scope["review"] / "named").exists()
        from osc_tools.io.comtrade_pair import parse_cfg, inspect_dat

        exceptions = []
        for entry in scope["decisions"]:
            if entry["status"] == "copied":
                continue
            path = raw / entry["path"]
            data = path.read_bytes()
            try:
                try:
                    parsed = parse_cfg(data)
                except UnicodeError:
                    parsed = parse_cfg(data, "cp1251")
                inspect_dat(parsed, path.with_suffix(".dat").read_bytes())
            except ValueError as exc:
                from hashlib import sha256

                exceptions.append(
                    dict(
                        sha256=sha256(data).hexdigest(),
                        status=entry["status"],
                        detail=str(exc),
                    )
                )
        write("deferred002.csv", exceptions)
        print("002", Counter(r["status"] for r in scope["decisions"]))
        for i in (16, 18):
            exec(
                "".join(cells[i]["source"]).replace(
                    "APPLY_NAMES = False", "APPLY_NAMES = True"
                ),
                scope,
            )
        assert scope["outputs"]


if __name__ == "__main__":
    main()
