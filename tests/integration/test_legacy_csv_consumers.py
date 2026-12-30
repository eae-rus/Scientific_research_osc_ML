"""Isolated stage 10 comparisons. Only temporary CSVs, no release or training."""

import numpy as np
import polars as pl
import pytest

from osc_tools.data_management import DatasetManager
from osc_tools.features.legacy_nominals import LegacyNominals
from osc_tools.features.normalization import NormOsc
from osc_tools.io.comtrade_parser import ComtradeParser
from osc_tools.io.position_csv import pair_record, read_signals
from osc_tools.verify_csv import compare_csv_layout


def test_bus_order_and_positional_reference(tmp_path):
    buses = [0, 1, 2, 12]
    bases = [10, 100, 50, 25]
    values = [3 * b for b in bases]
    names = [f"U | BusBar-{b} | phase: N" for b in buses]
    cfg = tmp_path / "001.cfg"
    cfg.write_text(
        "\n".join(
            [
                "demo,x,1999",
                "4,4A,0D",
                *(
                    f"{i},{name},N,,V,1,0,0,-500,500,10,1,S"
                    for i, name in enumerate(names, 1)
                ),
                "50",
                "1",
                "1000,2",
                "01/01/2000,00:00:00.000000",
                "01/01/2000,00:00:00.001000",
                "ASCII",
                "1",
                "",
            ]
        ),
        encoding="utf8",
    )
    cfg.with_suffix(".dat").write_bytes(b"1,0,30,300,150,75\n2,1000,30,300,150,75\n")
    path = tmp_path / "norm.csv"
    pl.DataFrame(
        {
            "name": ["001"],
            "norm": ["YES"],
            **{f"{b}Ub_base": [v] for b, v in zip(buses, bases, strict=True)},
            **{f"{b}Ub_PS": ["s"] for b in buses},
        }
    ).write_csv(path)
    parser = ComtradeParser(
        str(tmp_path),
        uses_buses=list(map(str, buses)),
        analog_names={
            f"Bus {b}": {"N": [n]} for b, n in zip(buses, names, strict=True)
        },
        discrete_names={},
    )
    raw = read_signals(
        cfg.read_bytes(), cfg.with_suffix(".dat").read_bytes(), "utf8"
    ).to_dataframe()
    assert raw.select(names).row(0) == tuple(values)
    norm = NormOsc(path)

    def split(frame):
        return parser.split_buses(frame, cfg.name)

    def by_bus(frame):
        assert frame.height == 8
        return [
            frame.filter(pl.col("file_name") == f"001_Bus {b}")["UN BB"].to_list()
            for b in buses
        ]

    # Characterize both legacy orders. Neither is the expected physical result.
    first = by_bus(split(norm.normalize_bus_signals(raw, "001")))
    last = by_bus(norm.normalize_bus_signals(split(raw), "001"))
    assert first == [[30] * 2, [1] * 2, [1] * 2, [75] * 2]
    assert last == [[0.2] * 2, [2] * 2, [1] * 2, [0.5] * 2]
    record = pair_record(cfg, "v")
    assignments = {("v", i): (bus, "Ub") for i, bus in enumerate(buses, 1)}
    checks = list(LegacyNominals(path).check("001", record, assignments, allowed="YES"))
    assert [c.result.values for c in checks] == [[1, 1]] * 4
    positional = pl.DataFrame(
        {c.result.channel["column"]: c.result.values for c in checks}
    )
    assert by_bus(split(positional)) == [[1, 1]] * 4


@pytest.mark.parametrize("voltage", ["BB", "CL"])
def test_precompute_reads_historical_csv(tmp_path, voltage):
    path = tmp_path / "nom.csv"
    dm = DatasetManager(str(tmp_path), str(path))
    points = 64
    rows = {
        "sample": list(range(points)),
        "file_name": ["001_Bus 12"] * points,
        "IA": [20.0] * points,
        "IB": [40.0] * points,
        "IC": [60.0] * points,
        "IN": [5.0] * points,
        **{f"U{phase} {voltage}": [300.0] * points for phase in "ABCN"},
        "IA_2": [99.0] * points,
        "TRIP": [1] * points,
        "ML_1_1": [0, 1] * (points // 2),
    }
    frame = pl.DataFrame(rows)
    frame.write_csv(tmp_path / dm.TEST_CSV)
    frame.with_columns(pl.lit("002_Bus 0").alias("file_name")).write_csv(
        tmp_path / dm.TRAIN_CSV
    )
    path.write_text(
        "name,norm,12Ip_base,12Iz_base,12Ub_base,12Uc_base\n001,YES,1,1,100,50\n",
        encoding="utf8",
    )
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    test = dm.load_test_df()
    assert dm.load_train_df()["file_name"].unique().to_list() == ["002_Bus 0"]
    assert (
        test.select("sample", "file_name", "IA_2", "TRIP").rows()
        == frame.select("sample", "file_name", "IA_2", "TRIP").rows()
    )
    assert test["Target_ML_1"].to_list() == rows["ML_1_1"]
    assert dm._get_standardized_columns(test) == list(rows)[2:10]
    output = dm.create_precomputed_test_csv(num_harmonics=1)
    audit = compare_csv_layout(tmp_path / dm.TEST_CSV, output)
    assert audit["key_mismatches"] == 0
    assert audit["removed"]["IA_2"] == audit["removed"]["TRIP"] == 1
    result = dm.load_test_df(precomputed=True)
    assert (
        result.select("file_name", "sample").rows()
        == frame.select("file_name", "sample").rows()
    )
    assert result["Target_ML_1"].to_list() == rows["ML_1_1"]
    assert "IA_2" not in result.columns and "TRIP" not in result.columns
    # The active manager always uses Ub, including for CL. Record the deviation.
    assert (
        result.select(dm.ANALOG_COLS_RAW).rows() == [(1, 2, 3, 1, 1, 1, 1, 1)] * points
    )
    if voltage == "CL":
        assert 300 / (3 * 50) == 2 and result["UN"][0] == 1
    assert all(p.read_bytes() == raw for p, raw in before.items())


def test_legacy_denial_and_partial_scaling(tmp_path):
    dm = DatasetManager(str(tmp_path))
    raw = np.array([[20, 20, 20, 5, 300, 300, 300, 300]], dtype=np.float32)
    old = pl.DataFrame(
        {
            "name": ["H"],
            "norm": ["NOT_YES"],
            "1Ip_base": ["1"],
            "1Iz_base": [""],
            "1Ub_base": ["0"],
        }
    )
    observed = dm._apply_normalization(raw, "H_Bus 1", old)
    assert observed.tolist() == [[1, 1, 1, 5, 300, 300, 300, 300]]
    assert np.array_equal(dm._apply_normalization(raw, "unknown_Bus 1", old), raw)
    assert raw[0, 0] == 20


def test_raw_header_and_row_multiplicity(tmp_path):
    first = tmp_path / "first.csv"
    second = tmp_path / "second.csv"
    first.write_text(
        "file_name,sample,IA,IA\n001_Bus 1,0,1,2\n001_Bus 1,1,2,3\n001_Bus 2,0,4,5\n",
        encoding="utf-8-sig",
    )
    second.write_text(
        "sample,file_name,IA,IA_2\n1,001_Bus 1,2,3\n0,001_Bus 1,1,2\n0,001_Bus 1,1,2\n",
        encoding="utf8",
    )
    audit = compare_csv_layout(first, second)
    assert audit["duplicates_before"] == {"IA": 2}
    assert audit["duplicates_after"] == {}
    assert audit["removed"] == {"IA": 1} and audit["added"] == {"IA_2": 1}
    assert audit["rows_before"] == audit["rows_after"] == 3
    assert audit["missing_by_file"] == {"001_Bus 2": 1}
    assert audit["extra_by_file"] == {"001_Bus 1": 1}
    assert audit["key_mismatches"] == 3 and audit["first_mismatch"]["row"] == 1
    second.write_text("file_name,sample,sample\n", encoding="utf8")
    with pytest.raises(ValueError, match="exactly one"):
        compare_csv_layout(first, second)
