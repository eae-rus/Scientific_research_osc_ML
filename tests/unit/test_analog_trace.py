"""Positional analog evidence for the P3 controls, independent of discrete values."""
import struct

import pytest
import numpy as np

from osc_tools.io.analog_trace import analog_fingerprint, analog_view, compare_analog, single_rate_fields, trace_analog_channels
from osc_tools.io.discrete_trace import decode


def test_fingerprint_preserves_masks_order_and_multiplicity():
    a = np.array([-0., np.nan, 2.], dtype=">f8")
    b = [1, 1, 1]
    f = analog_fingerprint([a, b, b])
    assert f == analog_fingerprint([[0., np.nan, 2], b, b])
    assert np.signbit(a[0]) and np.isnan(a[1])
    assert f.varying == 1 and f.channels[1] == f.channels[2]
    other = analog_fingerprint([b, a, b])
    assert f.unordered == other.unordered and f.ordered != other.ordered
    for rows in ([a, b], [a, a, b], [[0, 0, 2], b, b], [[np.nan, 0, 2], b, b]):
        assert f.unordered != analog_fingerprint(rows).unordered
    assert analog_fingerprint([b, b]).varying == 0
    assert analog_fingerprint([b]).ordered != analog_fingerprint([b[:2]]).ordered


@pytest.mark.parametrize("rows", [[], [[]], [[1], [1, 2]], [[np.inf]]])
def test_invalid_fingerprint(rows):
    with pytest.raises(ValueError):
        analog_fingerprint(rows)


def test_ndr_decimal_comma_requires_explicit_profile():
    with pytest.raises(ValueError):
        single_rate_fields("599,640288,672")
    assert single_rate_fields("599,640288,672", ekra_ndr=True) == ("599.640288", "672")
    for line in ("599,64028,672", "599,64x288,672", "599,640288,672,1"):
        with pytest.raises(ValueError):
            single_rate_fields(line, ekra_ndr=True)


def test_historical_ascii_eof_and_signed_binary32():
    cfg = (b"DEMO,REC,1999\n2,1A,1D\n1,I,A,,A,2,1,0,-100000,100000,1,1,S\n"
           b"1,aux,,,0\n50\n1\n1000,2\n01/01/2000,00:00:00.000000\n"
           b"01/01/2000,00:00:00.001000\nASCII\n1\n")
    ascii_dat = b"1,0,-40000,1\r\n2,1000,70000,0\r\n\x1a"
    binary_dat = struct.pack("<IIiHIIiH", 1, 0, -40000, 1, 2, 1000, 70000, 0)
    for header, data in [(cfg, ascii_dat), (cfg.replace(b"ASCII", b"BINARY32"), binary_dat)]:
        assert analog_view(header, data)[4][:, 0].tolist() == [-79999, 140001]
        assert decode(header, data, "ascii").bits[:, 0].tolist() == [1, 0]
    with pytest.raises(ValueError):
        analog_view(cfg, ascii_dat + b"\x1a")
    with pytest.raises(ValueError):
        decode(cfg, ascii_dat + b"\x1a", "ascii")


def test_zero_sections_is_diagnostic_only_and_preserves_recorded_clock():
    cfg = (b"DEMO,REC,1999\n1,1A,0D\n1,I,A,,A,1,0,0,-10,10,1,1,S\n"
           b"50\n00\n00600,000002\n01/01/2000,00:00:00.000000\n"
           b"01/01/2000,00:00:00.001000\nBINARY\n1\n")
    dat = struct.pack("<IIhIIh", 1, 0, 1, 2, 1664, 2)
    with pytest.raises(ValueError):
        analog_view(cfg, dat)
    for invalid in (dat[:10], dat + dat, dat[:10] + dat[:10], dat[:14] + bytes(4) + dat[-2:]):
        with pytest.raises(ValueError):
            analog_view(cfg, invalid, inspect_zero_rates=True)
    source = analog_view(cfg, dat, inspect_zero_rates=True)
    release = analog_view(cfg.replace(b"\n00\n", b"\n1\n"),
                          struct.pack("<IIhIIh", 1, 0, 1, 2, 1666, 2))
    result = trace_analog_channels(source, release)
    assert result["declared_sections"] == 0 and not result["transfer"]
    assert result["clock_evidence"]["mismatches"]["integer_floor"] == [1, 0]
    assert result["clock_evidence"]["max_delta_ticks"] == 2
    assert source[3][1, 1] == 1664


def test_chain_retains_equal_sequences_and_clock_disagreement():
    cfg = (b"DEMO,REC,1999\n3,2A,1D\n1,I,A,,A,2,0,0,-10,10,1,1,S\n"
           b"2,J,B,,A,1,0,0,-10,10,1,1,S\n1,aux,,,0\n50\n1\n1000,2\n"
           b"01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\nASCII\n1\n")
    source = analog_view(cfg, b"1,0,1,2,0\n2,999,2,4,1\n")
    release = analog_view(cfg, b"1,0,1,3,1\n2,1000,2,4,0\n")
    result = trace_analog_channels(source, release)
    assert result["changed_ticks"] == 1 and result["same_numbers"]
    assert result["matches"] == [[{"position": 1, "changed": []},
                                   {"position": 2, "changed": ["name", "phase", "a"]}], []]
    assert result["transfer"] is False


@pytest.mark.parametrize("kind", ["ASCII", "BINARY", "FLOAT32"])
def test_equal_dat_does_not_prove_equal_scale_or_time(kind):
    cfg = ("DEMO,REC,1999\n2,1A,1D\n1,I,A,,A,2,0,0,-10,10,1,1,S\n1,aux,,,0\n"
           "50\n1\n1000,2\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\n"
           + kind + "\n1\n").encode()
    dat = b"1,0,1,0\n2,1000,2,1\n"
    if kind != "ASCII":
        fmt = "<IIhH" if kind == "BINARY" else "<IIfH"
        dat = struct.pack(fmt, 1, 0, 1, 0) + struct.pack(fmt, 2, 1000, 2, 1)
    relabelled = cfg.replace(b"1,I,A", b"1,J,B").replace(b"aux", b"renamed")
    result = compare_analog(cfg, relabelled, dat)
    assert result["changed"] == {"name": [1], "phase": [1]}
    assert result["same_scaled"] and not result["transfer"]
    modified = cfg.replace(b",A,2,0", b",V,3,0").replace(
        b"01/01/2000,00:00:00.000000", b"01/01/0001,01:01:01.000000").replace(
        b"01/01/2000,00:00:00.001000", b"01/01/0001,01:01:01.000000")
    result = compare_analog(cfg, modified, dat)
    assert result["same_clock"] and not result["same_delay"]
    assert result["placeholder"] == [False, True]
    assert result["changed"] == {"unit": [1], "a": [1]}
    assert not result["same_scaled"] and not result["transfer"]


def test_no_discrete_field_used_for_matching():
    cfg = ("DEMO,REC,1999\n2,1A,1D\n1,I,A,,A,1,0,0,-10,10,1,1,S\n1,aux,,,0\n"
           "50\n1\n1000,1\n12/30/99,00:00:00.000000\n12/30/99,00:00:00.000000\n"
           "ASCII\n1\n").encode()
    result = compare_analog(cfg, cfg.replace(b"aux", b"another"), b"1,0,5,ignored\n")
    assert result["same_scaled"] and result["changed"] == {}
    assert result["date_formats"][0][0] == "%m/%d/%y"
    assert result["transfer"] is False
