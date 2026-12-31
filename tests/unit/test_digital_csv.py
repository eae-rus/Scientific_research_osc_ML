"""Physical D columns are identified within a version, never by an ML name."""

import csv
import json
import struct
from pathlib import Path

import pytest

from osc_tools.io.position_csv import export_csv, pair_record
from osc_tools.verify_csv import verify_csv


def pair(
    path: Path, count: int, kind: str = "ASCII", analog: int = 1
) -> list[list[int]]:
    names = ["ML_1", "ML_1", "Target_Normal", "Time", "version", "IA"]
    path.write_text(
        f"demo,x,1999\n{analog + count},{analog}A,{count}D\n"
        + "".join(f"{i + 1},IA,A,,A,1,0,0,-100,100,10,1,S\n" for i in range(analog))
        + "".join(f"{i + 1},{names[i % len(names)]},,,{i % 2}\n" for i in range(count))
        + "50\n1\n1000,3\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\n"
        + kind
        + "\n1\n",
        encoding="utf8",
    )
    expected = []
    with path.with_suffix(".dat").open("wb") as out:
        for t in range(3):
            bits = [int((i + t) % 3 == 1) for i in range(count)]
            expected.append(bits)
            fields = [t + 1, t * 1000, *([2] * analog)]
            if kind == "ASCII":
                out.write((",".join(map(str, fields + bits)) + "\n").encode())
            else:
                out.write(
                    struct.pack(
                        "<II"
                        + {"BINARY": "h", "BINARY32": "i", "FLOAT32": "f"}[kind]
                        * analog,
                        *fields,
                    )
                )
                for start in range(0, count, 16):
                    word = sum(
                        bit << j for j, bit in enumerate(bits[start : start + 16])
                    )
                    used = min(count - start, 16)
                    out.write(struct.pack("<H", word | ((65535 << used) & 65535)))
    return expected


@pytest.mark.parametrize("kind", ["ASCII", "BINARY", "BINARY32", "FLOAT32"])
@pytest.mark.parametrize("count", [0, 1, 15, 16, 17, 32, 33])
def test_digital_words(tmp_path: Path, count: int, kind: str) -> None:
    cfg = tmp_path / "demo.cfg"
    expected = pair(cfg, count, kind)
    item = pair_record(cfg, "v")
    folder = tmp_path / "bits"
    ledger = export_csv([item], folder, digital_only=True)
    assert ledger[0]["exclusion"] == "digital only"
    assert [row["y"] for row in ledger[1:]] == [str(i % 2) for i in range(count)]
    assert [row["final"] for row in ledger[1:]] == [
        r["final"] for r in item["rows"][1:]
    ]
    with (folder / "samples.csv").open(newline="") as stream:
        rows = csv.reader(stream)
        assert next(rows) == ["version", "Time", *(f"D__{i + 1}" for i in range(count))]
        assert [[int(v) for v in row[2:]] for row in rows] == expected
    assert verify_csv([item], folder, digital_only=True)["values"] == count * 3


def test_projection_and_empty_cells(tmp_path: Path) -> None:
    full, reduced, other = [
        tmp_path / f"{name}.cfg" for name in ("full", "copy", "other")
    ]
    pair(full, 3, analog=2)
    pair(reduced, 3)
    pair(other, 1)
    items = [
        pair_record(reduced, "v", original=full, positions=[2]),
        pair_record(other, "w"),
    ]
    folder = tmp_path / "bits"
    kw = {"digital_only": True, "exclusions": {("v", "D", 2): "review"}}
    ledger = export_csv(items, folder, **kw)
    assert [r["exclusion"] for r in ledger] == [
        "absent from projection",
        "digital only",
        "",
        "review",
        "",
        "digital only",
        "",
    ]
    assert verify_csv(items, folder, **kw)["values"] == 9
    path = folder / "samples.csv"
    rows = path.read_text().splitlines()
    assert rows[0] == "version,Time,D__1,D__3"
    assert all(row.endswith(",") for row in rows[-3:])
    path.write_text("\n".join(rows[:-1] + [rows[-1] + "0"]) + "\n")
    with pytest.raises(ValueError, match="CSV value mismatch"):
        verify_csv(items, folder, **kw)
    path.write_text("\n".join(rows) + "\n")
    ledger[2]["y"] = "1"
    (folder / "positions.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in ledger)
    )
    with pytest.raises(ValueError, match="position mismatch"):
        verify_csv(items, folder, **kw)


def test_bad_second_pair_no_publication(tmp_path: Path) -> None:
    cfg = tmp_path / "demo.cfg"
    pair(cfg, 2)
    good = pair_record(cfg, "v")
    bad = dict(
        good, version="w", rows=[*good["rows"][:-1], dict(good["rows"][-1], y="0")]
    )
    folder = tmp_path / "bits"
    with pytest.raises(ValueError, match="normal state"):
        export_csv([good, bad], folder, digital_only=True)
    assert not folder.exists()


@pytest.mark.parametrize(
    "revision,encoding,rates",
    [
        ("1991", "cp866", "1\n1000,3"),
        ("1999", "cp1251", "0\n0,3"),
        ("2013", "utf-8-sig", "2\n1000,2\n500,3"),
    ],
)
def test_only_contacts(
    tmp_path: Path, revision: str, encoding: str, rates: str
) -> None:
    cfg = tmp_path / "contact.cfg"
    head = "s,d" if revision == "1991" else f"s,d,{revision}"
    middle = "" if revision == "1991" else ",,"
    tail = {"1991": "", "1999": "1\n", "2013": "1\n0,0\n0,0\n"}[revision]
    cfg.write_text(
        f"{head}\n2,0A,2D\n7,Контакт,{middle}1\n7,Контакт,{middle}0\n50\n{rates}\n"
        f"01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\nASCII\n{tail}",
        encoding=encoding,
    )
    cfg.with_suffix(".dat").write_bytes(b"1,0,0,1\n2,1000,1,0\n3,3000,0,1\n")
    item = pair_record(cfg, "v", encoding=encoding)
    folder = tmp_path / "bits"
    ledger = export_csv([item], folder, digital_only=True)
    assert [(r["number"], r["final"], r["y"]) for r in ledger] == [
        ("7", "Контакт", "1"),
        ("7", "Контакт", "0"),
    ]
    assert [
        line.split(",")[2:]
        for line in (folder / "samples.csv").read_text().splitlines()[1:]
    ] == [["0", "1"], ["1", "0"], ["0", "1"]]
    clock = verify_csv([item], folder, digital_only=True, clocks=True)["clocks"]["v"]
    assert clock["sections"] == int(rates[0]) and clock["last"] == 3000
