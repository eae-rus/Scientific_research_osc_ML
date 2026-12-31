from hashlib import sha256, md5
import pytest
from struct import pack_into
from osc_tools.io.supply_links import SupplyIndex, brs_shape


def test_brs_candidate_shapes():
    classic = bytearray(320)
    classic[:4] = bytes((2, 12, 7, 6))
    pack_into("<ii", classic, 8, 10, 240)
    pack_into("<H6xH", classic, 174, 1600, 3)
    assert brs_shape(classic) == (3, 10, 1600)
    with pytest.raises(ValueError):
        brs_shape(classic[:299])
    fp = bytearray(340)
    fp[:4] = fp[200:204] = bytes((10, 8, 20, 3))
    fp[207] = 2
    pack_into("<I", fp, 336, 200)
    pack_into("<Ii48xi", fp, 232, 1200, 5, 2)
    assert brs_shape(fp) == (2, 5, 1200)
    fp[200] = 0
    with pytest.raises(ValueError):
        brs_shape(fp)


def pair(path, dat=b"data", cfg=b"cfg", extra=None):
    parts = [(".dat", dat), (".cfg", cfg)]
    if extra:
        parts.append((".hdr", extra))
    return dict(
        kind="pair",
        components=[
            dict(
                path=path + r,
                role=r,
                size=len(b),
                chain=[],
                sha256=sha256(b).hexdigest(),
                md5=md5(b).hexdigest(),
            )
            for r, b in parts
        ],
    )


def test_rebuild():
    network = r"\\pc\old\device"
    rows = [
        ("old", pair(network)),
        ("new", pair("copy")),
        ("new", pair("variant", cfg=b"new")),
    ]
    meta = dict(
        path=network, nominal=110, label="checked", stored=md5(b"data").hexdigest()
    )

    def build(events):
        index = SupplyIndex()
        for wave, g in events:
            index.add(wave, "root", g)
        original = next(
            k
            for k, v in index.versions.items()
            if sha256(b"cfg").hexdigest() in v.cfg and v.legacy == meta["stored"]
        )
        return list(index.plan({original: meta}))

    initial = build(rows)
    assert len(initial) == 2 and sum(len(x[1]) for x in initial) == 3
    assert [x[2] for x in initial if x[2]] == [meta]
    assert all(x[3][0][1] == "different_cfg" for x in initial)
    assert build(reversed(rows * 2)) == initial
    third = [
        ("third", pair(network, b"saved")),
        ("third", pair("converted", b"converted", b"converted")),
        ("third", pair("alias")),
    ]
    expanded = build(rows + third)
    assert len(expanded) == 4 and sum(len(x[1]) for x in expanded) == 6
    assert build(third + rows) == expanded
    assert build(rows) == initial


def test_release_pair_requires_both_hashes_and_preserves_alternatives():
    key = md5(b"data").hexdigest()
    cfg, dat, changed = (sha256(x).hexdigest() for x in (b"cfg", b"data", b"other"))
    index = SupplyIndex()
    assert index.release_pair(key, cfg, dat) == ("release_only", None, ())
    first = index.add("P1", "old", pair(key))
    assert index.add("V1", "new", pair("alias")) == first
    assert index.release_pair(key, cfg, dat) == ("exact_pair", first, (first,))
    assert index.release_pair("short_name", cfg, dat) == (
        "different_key",
        None,
        (first,),
    )
    assert index.release_pair(key, changed, dat) == ("dat_only", None, (first,))
    assert index.release_pair(key, cfg, changed) == ("one_by_H", None, (first,))
    second = index.add("V1", "new", pair("variant", cfg=b"new"))
    both = tuple(sorted((first, second)))
    assert index.release_pair(key, cfg, dat) == ("matching_variant", first, both)
    assert index.release_pair(key, cfg, changed) == ("several_by_H", None, both)
    sidecar = index.add("third", "new", pair("another", extra=b"hdr"))
    assert index.release_pair(key, cfg, dat) == (
        "check_sidecars",
        None,
        tuple(sorted((*both, sidecar))),
    )
    with pytest.raises(ValueError):
        index.release_pair(key, "", dat)


def test_sidecar_and_id():
    i = SupplyIndex()
    v = i.add("one", "a", pair("x", extra=b"a"))
    w = i.add("one", "a", pair("x", extra=b"b"))
    assert list(i.alternatives(v)) == [(w, "different_components")]
    with pytest.raises(ValueError, match="component_id"):
        i.add("two", "b", dict(pair("x"), component_id=v))


def test_dfr_folder_names():
    i = SupplyIndex()

    def folder(path):
        return dict(pair(path), kind="ekra-dfr")

    v = i.add("old", "a", folder("a/name"))
    assert v == i.add("new", "b", folder("b/name"))
    assert v != i.add("new", "b", folder("b/other"))


def test_repeat_resume_and_integrity(tmp_path):
    from osc_tools.io.collection import collect
    from scripts.plan_links import repeat

    source = tmp_path / "source"
    source.mkdir()
    out = tmp_path / "out"
    job = dict(roots={"raw": str(source)}, destination=str(out), device="test")
    for stem in ("first", "alias"):
        (source / f"{stem}.cfg").write_bytes(b"cfg")
        (source / f"{stem}.dat").write_bytes(b"dat")
    first = collect(job)
    a, b = SupplyIndex(), SupplyIndex()
    repeat(a, out, first)
    second = collect(job, resume=first["run_id"])
    repeat(b, out, second)
    assert first["counts"]["copied"] == second["counts"]["verified"] == 1
    assert a.versions == b.versions and a.origins == b.origins
    assert len(next(iter(a.origins.values()))) == 2
    journal = out / "journals" / (second["attempt"] + ".jsonl")
    original = journal.read_bytes()
    journal.write_bytes(original.replace(b'": "', b'":  "', 1))
    with pytest.raises(ValueError, match="checksum"):
        repeat(SupplyIndex(), out, second)


def test_failed_copy_cannot_publish_alias(tmp_path, monkeypatch):
    from osc_tools.io.collection import collect
    from scripts.plan_links import repeat

    src = tmp_path / "src"
    src.mkdir()
    for stem in ("a", "b"):
        (src / f"{stem}.cfg").write_bytes(b"header")
        (src / f"{stem}.dat").write_bytes(b"data")

    def fail(*args, **kwargs):
        raise OSError("disk full")

    monkeypatch.setattr("osc_tools.io.collection.shutil.copyfile", fail)
    out = tmp_path / "out"
    summary = collect(
        dict(roots={"test": str(src)}, destination=str(out), device="test")
    )
    assert summary["counts"]["aliases"] == 1
    idx = SupplyIndex()
    with pytest.raises(ValueError, match="unbound"):
        repeat(idx, out, summary)
    assert not idx.versions


def test_help_without_private_config(tmp_path, monkeypatch):
    import subprocess
    import sys
    from pathlib import Path

    monkeypatch.setenv("PYTHONPATH", str(Path(__file__).resolve().parents[2]))
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.plan_links", "--help"],
        cwd=tmp_path,
        capture_output=True,
    )
    assert result.returncode == 0 and b"--candidates" in result.stdout


def test_binary32_codes_and_ticks():
    import struct
    from osc_tools.io.analog_trace import analog_view, analog_fingerprint

    cfg = (
        b"DEMO,REC,1999\n1,1A,0D\n1,I,A,,A,1,0,0,-1,1,1,1,S\n"
        b"50\n1\n1000,2\n01/01/2000,00:00:00.000000\n"
        b"01/01/2000,00:00:00.001000\nBINARY32\n1\n"
    )
    fingerprints = []
    for n in (16777216, 16777217):
        dat = struct.pack("<IIiIIi", 1, 0, n, 2, 1234, 20)
        _, _, _, clock, scaled, raw = analog_view(cfg, dat, include_codes=True)
        assert raw[0, 0] == scaled[0, 0] == n and clock[1, 1] == 1234
        fingerprints.append(analog_fingerprint(raw.T))
    assert fingerprints[0] != fingerprints[1]


def test_si_comparison_preserves_clock_and_units():
    from types import SimpleNamespace as NS
    import numpy as np
    from scripts.plan_links import evidence

    m = NS(primary=1, secondary=1, pors="P", unit="V", a=0.01)
    t = NS(
        cfg=NS(analog_channels=[m]),
        analog=[np.array([1000.0, 2000.0])],
        time=np.array([0.0, 0.001]),
        status=[],
        analog_channel_ids=["U"],
        status_channel_ids=[],
        start_timestamp=0,
        trigger_timestamp=0,
    )
    from datetime import datetime

    t.start_timestamp = t.trigger_timestamp = datetime(2000, 1, 1)
    row = "1,U,A,,кВ,0.001,0,0,0,0,1,1,P".split(",")
    stamp = (t.start_timestamp, None)
    view = (
        [row],
        ("ASCII", 1000, 1, 1, stamp, stamp),
        np.array([[1, 0], [2, 1234]]),
        np.array([[1.0], [2.0]]),
        np.array([[1000], [2000]]),
        None,
    )
    evidence_row = evidence(t, view)
    assert evidence_row["primary_exact"] and evidence_row["grid_error_us"] == 234
    row[4] = "unknown"
    assert not evidence(t, view)["primary_close"]
    t.status = [[0, 1], [1, 0]]
    rec = NS(
        names=["one", "skip", "three"],
        encoding="cp866",
        bits=np.array([[0, 1, 1], [1, 1, 0]]),
    )
    projected = evidence(t, (*view[:-1], rec), (3, [1, 3]))
    assert projected["mapped_bits"] and projected["mapped_edges"]
    assert not projected["bits"] and projected["projection"] == "physical"


def test_registered_inputs_uses_one_based_mask():
    from scripts.plan_links import registered_inputs

    data = bytearray(240)
    data[:4] = bytes((2, 12, 7, 6))
    pack_into("<I", data, 12, 240)
    pack_into("<HH", data, 182, 1, 10)
    data[212:214] = bytes([5, 2])
    assert registered_inputs(data) == (10, [1, 3, 10])
    pack_into("<I", data, 12, 213)
    with pytest.raises(ValueError):
        registered_inputs(data)


def test_screen_preserves_both_calibrations_and_missing_values():
    from types import SimpleNamespace as NS
    import numpy as np
    from scripts.plan_links import sample_features, screen_samples, sample_positions

    meta = NS(primary=100, secondary=1, pors="P", unit="V", a=0.01)
    values = np.arange(35, dtype=float) * 1000
    values[0] = np.nan
    native = NS(cfg=NS(analog_channels=[meta]), analog=[values])

    def feature(unit, ratio, values):
        row = f"1,U,A,,{unit},0.001,0,0,0,0,{ratio},1,S".split(",")
        return sample_features(([row], None, None, values[:, None], None, None))

    features = [
        feature("V", 10, values / 100),
        feature("кВ", 1, values / 1000),
        feature("V", 100, np.nan_to_num(values / 100)),
        feature("V", 100, values),
    ]
    stacked = tuple(np.stack(column) for column in zip(*features))
    assert screen_samples(native, stacked).tolist() == [True, True, False, False]
    # A missing value after the first sample must also keep per-channel tolerances.
    native.analog = [values, values.copy()]
    native.cfg.analog_channels = [meta, meta]
    second = sample_positions(len(values))[1]
    native.analog[1][second] = np.nan
    paired = tuple(np.repeat(field, 2, axis=-1) for field in stacked)
    paired[0][0, 1, 1] = np.nan
    assert screen_samples(native, paired).tolist() == [True, False, False, False]
    assert sample_positions(2).tolist() == [0, 1]
    assert len(set(sample_positions(35))) == 17


def test_classic_code_index_does_not_guess_frame_size():
    from types import SimpleNamespace as NS
    import numpy as np
    from scripts.plan_links import classic_codes

    data = bytearray(216)
    data[:4] = bytes((2, 12, 7, 6))
    pack_into("<I", data, 12, 210)
    pack_into("<hBhB", data, 210, -3, 0, 5, 1)
    native = NS(
        total_samples=2,
        analog_count=1,
        analog=[[4, 20]],
        cfg=NS(analog_channels=[NS(a=2.0, b=10.0)]),
    )
    np.testing.assert_array_equal(classic_codes(data, native), [[-3], [5]])
    assert classic_codes(data + b"x", native) is None
    native.cfg.analog_channels[0].b = 0
    assert classic_codes(data, native) is None


def test_resume_screen_keeps_complete_versions(tmp_path, monkeypatch):
    from types import SimpleNamespace as NS
    import numpy as np
    from scripts import plan_links as links

    meta = NS(primary=1, secondary=1, pors="P", unit="V", a=1.0, b=0.0)
    x = np.array([[1.0], [3.0]])
    native = NS(
        cfg=NS(analog_channels=[meta], sample_rates=[[1000, 2]]),
        analog=x.T,
        total_samples=2,
        analog_count=1,
    )
    row = "1,U,A,,V,1,0,0,0,0,1,1,P".split(",")

    def pair(key):
        return [row], None, None, x, x, None

    seen = []

    def source(key):
        seen.append(key)
        if key == "b":
            raise ValueError("unreadable")
        return native, None, x

    monkeypatch.setattr(
        links, "evidence", lambda *args: dict(primary_close=True, within_P5=True)
    )
    monkeypatch.setattr(links, "OUT", tmp_path)
    shape = (1, 2, 1000)
    args = (
        {shape: ["c", "b", "a"]},
        {shape: {"p"}},
        pair,
        source,
        tmp_path,
        [dict(brs="c", pair="p", primary_close="True", start_us="0")],
    )
    path = tmp_path / "progress.sqlite"
    with pytest.raises(InterruptedError), links.checkpoints(path, "original") as db:
        links.screen_groups(*args, db, 2)
    assert seen == ["a", "b"] and not (tmp_path / "matches.csv").exists()
    with pytest.raises(ValueError, match="different checkpoint"):
        with links.checkpoints(path, "changed"):
            pass
    with links.checkpoints(path, "original") as db:
        links.screen_groups(*args, db)
        assert db.execute("SELECT count(*) FROM results").fetchone() == (3,)
    assert seen == ["a", "b", "c"]
    assert len((tmp_path / "matches.csv").read_text("utf8").splitlines()) == 3
    assert "unreadable" in (tmp_path / "deferred.csv").read_text("utf8")
