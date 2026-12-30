"""Regression coverage for partial analog groups in the bus consumer."""
import csv

import polars as pl
import pytest

from osc_tools.core.comtrade_custom import Comtrade
from osc_tools.io.comtrade_parser import ComtradeParser


@pytest.mark.parametrize("pdr", [False, True])
def test_sections_do_not_match_individual_digits(pdr):
    parser = ComtradeParser(".")
    columns = {}
    for section in (0, 1, 2, 12):
        columns[f"I | Bus-{section} | phase: C"] = [section]
        if section:
            label = f"PDR | Bus-{section} | phase: A" if pdr else f"MLsignal_{section}_1"
            columns[label] = [100 + section]
    split = parser.split_buses_for_PDR if pdr else parser.split_buses
    result = split(pl.DataFrame(columns), "x.cfg")
    assert result.height == 4
    for r in result.to_dicts():
        assert r["file_name"] == f"x_Bus {r['IC']}"
        assert r["rPDR A" if pdr else "ML_1"] == (100+r["IC"] if r["IC"] else None)
    assert "IB" not in result.columns


def test_reader_to_section_csv_preserves_duplicates_and_neutral(monkeypatch):
    parser = ComtradeParser(".")
    record = Comtrade()
    names = ["I | Bus-12 | phase: A", "U | BusBar-12 | phase: CA",
             "I | Bus-12 | phase: N", "I | Bus-12 | phase: C"]
    record._analog_channel_ids = names + names[:3]
    record._total_samples, record._time_values = 1, [0]
    record._analog_values = [[i] for i in range(7)]
    monkeypatch.setattr(parser.readComtrade, "read_comtrade", lambda _: (record, record.to_dataframe()))
    result = parser.create_one_df("x.cfg", "x.cfg")
    row = next(csv.DictReader(result.write_csv().splitlines()))
    assert row.pop("file_name") == "x_Bus 12"
    assert row["IN"] == "2" and row["UCA BB"] == "1"
    assert sorted(map(int, row.values())) == list(range(7))
    assert row[record.dataframe_channel_map()["A", 7]] == "6"


def test_no_guess_by_technical_suffix():
    parser = ComtradeParser(".")
    df = pl.DataFrame({"I | Bus-1 | phase: A_2": [9], "I | Bus-1 | phase: C": [3]})
    assert parser.split_buses(df, "x.cfg").columns == ["IC", "file_name"]


def test_spacing_never_reassigns_section_or_collapses_same_phase():
    parser = ComtradeParser(".")
    df = pl.DataFrame({"I | Bus-12| phase: B": [12], "I|Bus-2|phase:B": [2],
                       "I | Bus-2 | phase: B": [22]})
    result = parser.split_buses(df, "x.cfg")
    assert result.filter(pl.col("file_name")=="x_Bus 12")["IB"].item() == 12
    pair = result.filter(pl.col("file_name")=="x_Bus 2")
    assert pair["IB"].item() == 22 and pair["I|Bus-2|phase:B"].item() == 2
