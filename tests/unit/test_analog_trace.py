"""Positional analog evidence for the P3 controls, independent of discrete values."""
import struct

import pytest

from osc_tools.io.analog_trace import analog_view, compare_analog, trace_analog_channels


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
