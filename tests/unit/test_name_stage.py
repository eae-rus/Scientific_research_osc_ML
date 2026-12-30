import csv

import pytest
import numpy as np

from osc_tools.data_management.name_stage import (
    apply_copy,
    dictionary,
    plan_cfg,
    preview,
)
from osc_tools.data_management.reviewed_names import reviewed_names, verify_snapshot
from osc_tools.data_management.renaming import rename_digital_signals
from osc_tools.io.discrete_trace import describe


@pytest.mark.parametrize("phases", ["AC", "ABC"])
def test_only_unsigned_groups(phases):
    src = []
    for i in (1, 2):
        src += [(f"IВ{i}СШ", "", "", "A")] * len(phases)
        if len(phases) == 3:
            src.append((f"UВ{i}СШ", "", "", "V"))
        src += [(f"U{i}СШ", "", "", "V")] * 4
    plan = reviewed_names(src)
    assert [
        v[0].split(": ")[1] for v in plan.values() if v[0].startswith("I ")
    ] == list(phases * 2)
    assert plan[len(src)][0] == "U | BusBar-2 | phase: N"
    src[0] = ("IВ1СШ", "C", "", "A")
    assert all(reason != "В3-1" for _, reason in reviewed_names(src).values())


def test_shared_bus_template_is_exact():
    names = (
        "Ua1 Ub1 Uc1 UaСШ Ia1 Ib1 Ic1 UbСШ Ua2 Ub2 Uc2 Резерв Ia2 Ib2 Ic2 UcСШ".split()
    )
    src = [
        (n, p, "", "A" if n.startswith("I") else "V")
        for n, p in zip(names, list("ABCAABCBABC") + [""] + list("ABCC"), strict=True)
    ]
    result = reviewed_names(src)
    assert [result[i][0] for i in (4, 8, 16)] == [
        f"U | BusBar-1 | phase: {p}" for p in "ABC"
    ]
    assert result[9][0] == "U | CableLine-2 | phase: A"
    src[11] = ("other", "", "", "V")
    assert not reviewed_names(src)


def test_neutrals_are_case_sensitive():
    src = [
        (n, "", str(j), "A" if j <= 4 else "V")
        for j, n in enumerate("iA iB iC iN vA vB vC vGnd".split(), 1)
    ]
    assert reviewed_names(src)[4][0] == "I | Bus-1 | phase: N"
    src[3] = ("In", "", "4", "A")
    assert reviewed_names(src)[4][1] == "author-1386"
    src[3] = ("in", "", "4", "A")
    assert not reviewed_names(src)
    assert reviewed_names([("IN Sensible", "", "", "A")])[1][0] == "IN Sensible"


def test_digital_preview_and_pair_guard(tmp_path):
    cfg = tmp_path / "test.cfg"
    data = (
        "station,X,1999\r\n5,0A,5D\r\n1,D01. РПВ Q1,,,1\r\n2, input,,,0\r\n"
        "3,input,,,1\r\n4,empty,,,1\r\n5,unknown,,,0\r\n"
    ).encode("cp1251")
    cfg.write_bytes(data)
    dat = cfg.with_suffix(".dat")
    dat.write_bytes(b"original")
    codes = {
        "D01. РПВ Q1": "IFB | Bus-1 | open",
        " input": "IFB | Bus-2 | close",
        "input": "-",
        "empty": "",
    }
    plan = preview(cfg, ({}, codes))
    assert [r["status"] for r in plan.rows] == [
        "mapped",
        "mapped",
        "skip",
        "blank",
        "absent",
    ]
    assert plan.rows[0]["conflict"] == "polarity"
    assert plan.result == data.replace(b", input,", b",IFB | Bus-2 | close,")
    out = apply_copy(plan, tmp_path / "copy")
    assert out.with_suffix(".dat").read_bytes() == dat.read_bytes()
    assert cfg.read_bytes() == data
    with pytest.raises(FileExistsError):
        apply_copy(plan, tmp_path / "copy")
    dat.write_bytes(b"changed")
    with pytest.raises(ValueError):
        apply_copy(plan, tmp_path / "second")
    with pytest.raises(ValueError):
        plan_cfg(data.replace(b",input,", b",input,comma,"), {}, codes)
    with pytest.raises(ValueError):
        verify_snapshot(cfg, dat, dat)


def test_edges_and_normal_state():
    result = describe(np.array([1, 1, 0, 1, 0, 0], dtype=np.uint8))
    assert (
        result["rising"] == [4]
        and result["falling"] == [3, 5]
        and result["single"] == [3, 4]
    )
    assert describe(np.zeros(8, dtype=np.uint8))["constant"]


def test_old_digital_entry_and_csv(tmp_path):
    names = tmp_path / "names.csv"
    with names.open("w", encoding="utf-8-sig", newline="") as f:
        csv.writer(f).writerows(
            [
                ["Key", "universal_code"],
                ['x,"q"', "?"],
                ["name", "BC | Bus-12 | open"],
                ["new", "-"],
            ]
        )
    assert dictionary(names)['x,"q"'] == "?"
    cfg = tmp_path / "input.cfg"
    cfg.write_bytes(b"s,x\r\n1,0A,1D\r\n1,name,1\r\n")
    rename_digital_signals(tmp_path, names)
    assert cfg.read_bytes() == b"s,x\r\n1,0A,1D\r\n1,BC | Bus-12 | open,1\r\n"


def test_pdr_missing_channel_is_not_false():
    import polars as pl
    from osc_tools.io.comtrade_parser import ComtradeParser

    parser = ComtradeParser(".")
    frame = pl.DataFrame(
        {
            "file_name": ["one", "two"],
            "IA": [1, 1],
            "IC": [2, 2],
            **{f"U{p} BB": [1, 1] for p in "ABC"},
            "rPDR A": [1, 0],
            "rPDR B": [1, None],
            "rPDR C": [1, 0],
        }
    )
    result = parser._process_signals_for_PDR(frame)
    assert result["file_name"].to_list() == ["one"]
    assert result["rPDR PS"].to_list() == [1]


def test_author_digital_labels_without_bit_inversion():
    cfg = (
        "demo\n4,0A,4D\n1,D01. РПВ Q1,,,1\n2,D02. РПО Q1,,,0\n"
        "3, SO13 Команда включение 2ВВ,,,1\n4, РНМ В1 Сраб. C,,,0\n"
    ).encode()
    d = {"D01. РПВ Q1": "IFB | Bus-1 | open", "D02. РПО Q1": "IFB | Bus-1 | close"}
    result, rows = plan_cfg(cfg, {}, d, True)
    assert [r["final"] for r in rows] == [
        "IFB | Bus-1 | close",
        "IFB | Bus-1 | open",
        "IFB | Bus-2 | command close",
        "PDR | Bus-1 | phase: C",
    ]
    assert [r["y"] for r in rows] == list("1010")
    assert plan_cfg(result, {}, d, True)[0] == result
    assert plan_cfg(cfg, {}, d)[0] == cfg


@pytest.mark.parametrize("section", ["3", "4"])
def test_new_cable_needs_free_adjacent_triple(section):
    rows = [f"{i},U{p} {section}КЛ,{p},,V,1,0,0,-1,1\n" for i, p in enumerate("ABC", 1)]

    def check(items):
        raw = (f"demo\n{len(items)},{len(items)}A,0D\n" + "".join(items)).encode()
        return plan_cfg(raw, {}, {}, True)[1]

    assert [r["final"] for r in check(rows)] == [
        f"U | CableLine-{section} | phase: {p}" for p in "ABC"
    ]
    extra = f"4,U | CableLine-{section} | phase: B,B,,V,1,0,0,-1,1\n"
    for items in (
        rows[:2],
        rows + [extra],
        rows[:1] + ["4,I,A,,A,1,0,0,-1,1\n"] + rows[1:],
        [rows[0].replace(",V,", ",A,")] + rows[1:],
    ):
        assert all(r["reason"] != "В3-8" for r in check(items))
