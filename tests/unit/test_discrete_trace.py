"""P3 discrete trace contracts. No duplicate matching or metadata migration."""
import struct

import numpy as np
import pytest

from osc_tools.io.discrete_trace import Record, analyze, compare_digital_positions, decode, marker_runs, projections


def test_position_map_distinguishes_unregistered_inputs_from_padding():
    samples = np.arange(1, 4)
    left = Record(["A", "B"], samples, samples, np.array([[1, 0], [1, 1], [1, 1]]), 50, "", "")
    right = Record(["B", "C"], samples, samples, np.array([[0, 0, 1], [0, 0, 1], [1, 0, 1]]), 50, "", "")
    result = compare_digital_positions(left, right, [2, None])
    assert result["omitted"] == [1]
    assert result["channels"][0]["changed_samples"] == [2]
    assert result["channels"][0]["changed_edges"] == [2, 3]
    assert result["channels"][1] == dict(source=None, target=2, ones=0)
    for mapping in ([1, 1], [1], [1, 3]):
        with pytest.raises(ValueError):
            compare_digital_positions(left, right, mapping)
    right.rate = 60
    with pytest.raises(ValueError):
        compare_digital_positions(left, right, [2, None])


def test_confirmed_copy_extra_analog_and_wrong_bus():
    from scripts.trace_preprocessing import _confirmed_evidence

    header = b"demo,rec,1999\n"
    analog = b"1,I,A,,A,1,0,0,-10,10,1,1,S\n"
    tail = b"50\n1\n1000,2\n01/01/2000,00:00:00.000000\n01/01/2000,00:00:00.001000\nASCII\n1\n"
    src = (header + b"1,1A,0D\n" + analog + tail, b"1,0,3\n2,1000,4\n")
    marked = (header + b"3,2A,1D\n" + analog + b"2,J,B,,A,1,0,0,-10,10,1,1,S\n"
              b"1,MLsignal_2_2_1,,,0\n" + tail, b"1,0,3,5,0\n2,1000,4,6,1\n")
    result = _confirmed_evidence(src, marked, [["1", "bus", "+"]])
    assert result["analog_delta"] == 1 and result["same_original_values"]
    assert result["same_clock"] and result["same_inputs"] and result["active"]
    assert not result["bus_hit"] and not result["transfer"]


def test_marker_boundaries_do_not_invent_intervals():
    record = Record(["marker"], np.arange(1, 6), np.array([0, 833, 1666, 2500, 3333]),
                    np.array([[1], [0], [1], [1], [1]]), 1200, "utf8", "ASCII")
    first, last = marker_runs(record, 1)
    assert first["open_left"] and first["next_tick"] == 833
    assert last["first"] == 3 and last["last"] == 5 and last["next_tick"] is None
    record.bits[:] = 0
    assert marker_runs(record, 1) == []
    with pytest.raises(ValueError):
        marker_runs(record, 2)
    record.samples[-1] += 1
    with pytest.raises(ValueError):
        marker_runs(record, 1)


def test_two_packings_with_repeated_names_and_simultaneous_edges():
    source_cfg = (
        "demo,test,1999\n5,1A,4D\n1,I,A,,A,1,0,0,-1,1,1,1,S\n"
        "1, P,,,0\n2,К,,,0\n3,К,,,0\n4,unknown,,,0\n"
        "50\n1\n1200,3\n0,0.000000\n0,0.000000\nASCII\n1\n"
    )
    target_cfg = (
        "demo,test,2013\n3,1A,2D\n1,I,A,,A,1,0,0,-1,1,1,1,S\n"
        "1, IFB | X,,,0\n2, IFB | X,,,0\n"
        "50\n1\n1200,3\n0,0.000000\n0,0.000000\nFLOAT32\n1\n"
    ).encode()
    source = decode(source_cfg.encode("cp1251"),
                    b"1,0,0,1,0,1,0\n2,833,0,1,1,0,1\n3,1667,0,0,1,0,0\n", "cp1251")
    outputs = []
    for words in ((5, 3, 2), (2, 1, 1)):
        data = b"".join(struct.pack("<IIfH", i+1, i*1_000_000//1200, 0, word)
                        for i, word in enumerate(words))
        outputs.append(decode(target_cfg, data, "utf8"))
    codes = {" P": "PDR | X", "К": "IFB | X", "unknown": "?"}
    diffs = []
    result, mapping = analyze(source, *outputs, codes, lambda *args: diffs.append(args))
    assert [row[:3] for row in mapping] == [(1, 1, None), (2, 2, 1), (3, 3, 2)]
    assert result["work_padding"] == [3]
    assert result["source_edges"] == result["release_edges"] == 2
    assert result["mismatched_bits"] == result["edge_errors"] == 0
    assert result["min_delta_us"] == -1 and result["changed_ticks"] == 1
    assert any(row[1:5] == ("timestamp_us", 3, 1667, 1666) for row in diffs)
    outputs[1].bits[1, 0] ^= 1
    result, _ = analyze(source, *outputs, codes, lambda *args: None)
    assert result["mismatched_bits"] == 1 and result["edge_errors"] == 2
    outputs[1].samples[0] = 8
    with pytest.raises(ValueError, match="grid"):
        analyze(source, *outputs, codes, lambda *args: None)


def test_unversioned_ascii_requires_consistent_legacy_fields():
    cfg = ("demo,test\n3,1A,2D\n1,U,,,V,1,0,0,-10,10\n1, A,0\n2,B,1\n"
           "50\n1\n1200,2\n01/01/99,00:00:00.000000\n01/01/99,00:00:00.000000\nASCII\n")
    data = b"1,0,7,0,1\r\n2,833,9,1,0\r\n\x1a"
    result = decode(cfg.encode(), data, "ascii")
    assert result.names == [" A", "B"]
    assert result.ticks.tolist() == [0, 833]
    assert result.bits.tolist() == [[0, 1], [1, 0]]
    for old, new in [("demo,test", "demo,test,1999"), ("ASCII", "BINARY"),
                     (" A,0", " A,,,0"), ("-10,10", "-10,10,1,1,S")]:
        with pytest.raises(ValueError):
            decode(cfg.replace(old, new).encode(), data, "ascii")


def test_binary_word_boundary_and_unused_bits():
    cfg = ("demo,test,1999\n17,0A,17D\n" +
           "".join(f"{i},name,,,0\n" for i in range(1, 18)) +
           "50\n1\n1600,1\n0,0.000000\n0,0.000000\nBINARY\n1\n").encode()
    payload = struct.pack("<IIHH", 1, 0, 0x8001, 0x8001)
    parsed = decode(cfg, payload, "utf8")
    assert np.flatnonzero(parsed.bits).tolist() == [0, 15, 16, 31]
    with pytest.raises(ValueError, match="length"):
        decode(cfg, payload[:-1], "utf8")
    with pytest.raises(ValueError, match="rate"):
        decode(cfg.replace(b"50\n1", b"50\n2"), payload, "utf8")


def test_exact_keys_keep_spaces_and_already_mapped_values():
    codes = {" a": "BC | A", "a": "RNM | A", "b": "-"}
    wide, narrow, _ = projections([" a", "a", "BC | A", "b"], codes)
    assert wide == [0, 1, 2] and narrow == [0, 2]
    with pytest.raises(ValueError, match="unknown"):
        projections(["a "], codes)
