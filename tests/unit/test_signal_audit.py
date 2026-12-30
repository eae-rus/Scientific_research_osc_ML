"""Synthetic paired records with explicit analog projection and repeated digital names."""

import struct

import pytest

from osc_tools.io.position_csv import export_csv, pair_record
from osc_tools.verify_csv import compare_projection, verify_csv


def make_pair(
    root,
    name,
    *,
    projected=False,
    kind="ASCII",
    changed=False,
    multiplier=1,
    last=1000,
    count=2,
    digital=17,
    precision=6,
):
    analog = ["1,IA,A,,A,1,0,0,-100,100,10,1,S"]
    if not projected:
        analog.append("2,IB,B,,A,1,0,0,-100,100,10,1,S")
    cfg = root / f"{name}.cfg"
    digits = "0" * precision
    cfg.write_text(
        "\n".join(
            [
                "demo,x,2013",
                f"{len(analog) + digital},{len(analog)}A,{digital}D",
                *analog,
                *(f"{i + 1},TRIP,,,0" for i in range(digital)),
                "50",
                "1",
                f"1000,{count}",
                f"01/01/2000,00:00:00.{digits}",
                f"01/01/2000,00:00:00.001{digits[3:]}",
                kind,
                str(multiplier),
                "0,0",
                "0,0",
                "",
            ]
        ),
        encoding="ascii",
    )
    with cfg.with_suffix(".dat").open("wb") as f:
        for i in range(count):
            row = [i + 1, last if i else 0, *range(1, len(analog) + 1)]
            bit = int(bool(i) != changed) if i else 0
            if kind == "ASCII":
                values = row + ([1] * 16 + [bit] if digital else [])
                f.write((",".join(map(str, values)) + "\n").encode())
            else:
                fmt = {"BINARY": "h", "BINARY32": "i", "FLOAT32": "f"}[kind]
                f.write(struct.pack("<II" + fmt * len(analog), *row))
                if digital:
                    f.write(struct.pack("<HH", 65535, 65534 + bit))
    return cfg


@pytest.mark.parametrize("kind", ["ASCII", "BINARY", "BINARY32", "FLOAT32"])
@pytest.mark.parametrize("changed", [False, True])
def test_projection_digital_second_word(tmp_path, kind, changed):
    source = make_pair(tmp_path, "source")
    copy = make_pair(
        tmp_path, "copy", projected=True, kind=kind, changed=changed, last=999
    )
    original = pair_record(source, "src")
    projected = pair_record(copy, "copy", original=source, positions=[1])
    report = compare_projection(original, projected)
    assert report["ticks"] == {"first_sample": 2, "different": 1, "max_abs_delta": 1}
    assert report["same_tick_scale"] and report["same_rates"] and report["same_delay"]
    assert report["digital_positions"] == 17
    assert report["digital_mismatches"] == (
        [{"position": 17, "first_sample": 2, "different": 1}] if changed else []
    )
    source.with_suffix(".dat").write_bytes(b"changed")
    with pytest.raises(ValueError, match="named pair changed"):
        compare_projection(original, projected)


def test_projection_requires_matching_inputs(tmp_path):
    src = make_pair(tmp_path, "src", digital=0)
    copy = make_pair(tmp_path, "copy", projected=True, digital=0, count=1)
    projected = pair_record(copy, "copy", original=src, positions=[1])
    with pytest.raises(ValueError, match="different sample counts"):
        compare_projection(pair_record(src, "original"), projected)
    other = make_pair(tmp_path, "other", digital=0)
    with pytest.raises(ValueError, match="specified original"):
        compare_projection(pair_record(other, "other"), projected)


def test_projection_same_ticks_different_scale(tmp_path):
    source = make_pair(tmp_path, "src", digital=0)
    copy = make_pair(tmp_path, "copy", projected=True, digital=0, multiplier=2)
    report = compare_projection(
        pair_record(source, "src"),
        pair_record(copy, "copy", original=source, positions=[1]),
    )
    assert report["ticks"]["different"] == 0 and not report["same_tick_scale"]
    assert report["ticks"]["max_abs_delta"] is None
    assert report["digital_positions"] == 0


@pytest.mark.parametrize("precision,multiplier,last", [(6, 2, 1600), (9, 1, 3200000)])
def test_clock_units_without_second_dat_read(
    tmp_path, monkeypatch, precision, multiplier, last
):
    from pathlib import Path

    src = make_pair(
        tmp_path, "source", precision=precision, multiplier=multiplier, last=last
    )
    record = pair_record(src, "src")
    folder = tmp_path / "wide"
    export_csv([record], folder)
    assert "clocks" not in verify_csv([record], folder)
    calls = []
    read = Path.read_bytes

    def counted(path):
        calls.append(path)
        return read(path)

    monkeypatch.setattr(Path, "read_bytes", counted)
    clock = verify_csv([record], folder, clocks=True)["clocks"]["src"]
    assert calls == [src, src.with_suffix(".dat")]
    assert clock["last"] == last
    assert clock["reader_error_sample"] == 2
    assert clock["max_reader_error_us"] == pytest.approx(2200, abs=0.001)
    assert clock["max_error_ticks"] * clock["tick_us"] == pytest.approx(2200)


def test_mixed_dat_extension(tmp_path):
    cfg = make_pair(tmp_path, "source")
    cfg.with_suffix(".dat").rename(cfg.with_suffix(".DaT"))
    record = pair_record(cfg, "v")
    export_csv([record], tmp_path / "csv")
    assert verify_csv([record], tmp_path / "csv")["samples"] == 2


def test_negative_tick_does_not_wrap(tmp_path):
    src = make_pair(tmp_path, "src", last=-1)
    copy = make_pair(tmp_path, "copy", projected=True, last=1)
    report = compare_projection(
        pair_record(src, "src"), pair_record(copy, "copy", original=src, positions=[1])
    )
    assert report["ticks"]["max_abs_delta"] == 2
