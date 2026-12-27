"""Contracts for the staged copy-only writer."""
import struct

import pytest

from osc_tools.io.comtrade_pair import inspect_dat, parse_cfg, prepare_one, verify_one


@pytest.fixture
def pair(tmp_path):
    src = tmp_path / "source"
    stage = tmp_path / "staging"
    src.mkdir()
    stage.mkdir()
    path = src / "SECRET.cfg"
    path.write_bytes(
        b"SECRET,SECRET,2013\r\n2,1A,1D\r\n"
        b"1,SECRET,A,SECRET,A,2,1,0,-10,10,10,1,S\r\n1,SECRET,,SECRET,0\r\n"
        b"50\r\n1\r\n1000,3\r\n01/01/2020,23:59:59.999000\r\n"
        b"02/01/2020,00:00:00.001000\r\nASCII\r\n1\r\n+3,+3\r\n0,0\r\n")
    path.with_suffix(".dat").write_bytes(b"1,0,3,0\n2,1000,2,1\n3,2000,0,0\n")
    path.with_suffix(".hdr").write_bytes(b"SECRET")
    return path, stage


@pytest.mark.parametrize("profile", ["anonymous", "closed", "legacy", "delay-preview"])
def test_stage_private_and_redacted(pair, profile):
    path, stage = pair
    before = path.read_bytes()
    report = prepare_one(path, profile, stage)
    out = report["output"]
    assert report["delay_ns"] == 2_000_000
    assert report["output_delay_ns"] == (0 if profile in ("anonymous", "legacy") else 2_000_000)
    assert path.read_bytes() == before and not report["publish"]
    assert out.with_suffix(".dat").read_bytes() == path.with_suffix(".dat").read_bytes()
    if profile == "closed":
        assert out.read_bytes() == before
    if profile in ("anonymous", "delay-preview"):
        assert all(x not in out.read_bytes() for x in (b"SECRET", b"+3", b"2020"))
    with pytest.raises(FileExistsError):
        prepare_one(path, profile, stage)
    out.with_suffix(".dat").write_bytes(b"broken")
    with pytest.raises(ValueError):
        verify_one(path, out, profile)


def test_rate_diagnostics_and_rejected_writes(pair):
    path, stage = pair
    cfg = path.read_bytes()
    multi = cfg.replace(b"1\r\n1000,3", b"2\r\n1000,2\r\n2000,3")
    path.write_bytes(multi)
    info = parse_cfg(multi)
    assert info.sections == 2 and info.delay_ns == 2_000_000
    assert inspect_dat(info, b"1,0,3,0\n2,1000,2,1\n3,1500,0,0")["max_error_ticks"] == 0
    with pytest.raises(ValueError, match="diagnostics"):
        prepare_one(path, "anonymous", stage)
    zero = parse_cfg(cfg.replace(b"1\r\n1000,3", b"0\r\n0,3"))
    assert inspect_dat(zero, path.with_suffix(".dat").read_bytes())["max_error_ticks"] is None
    with pytest.raises(ValueError):
        parse_cfg(cfg.replace(b"SECRET,SECRET,2013", b"x,y,z,2013"))
    with pytest.raises(UnicodeDecodeError):
        parse_cfg(b"\xff" + cfg)
    assert not list(stage.iterdir())


@pytest.mark.parametrize("kind,code", [(b"BINARY", "h"), (b"BINARY32", "i"), (b"FLOAT32", "f")])
def test_independent_time_and_padding_check(pair, kind, code):
    path, stage = pair
    path.write_bytes(path.read_bytes().replace(b"ASCII", kind))
    raw = b"".join(struct.pack("<II"+code+"H", i+1, t, 2, 0x8001)
                   for i, t in enumerate([0, 1000, 1997]))
    path.with_suffix(".dat").write_bytes(raw)
    info = parse_cfg(path.read_bytes())
    audit = inspect_dat(info, raw)
    assert audit["padding_rows"] == 3 and audit["max_error_ticks"] == 3 and audit["error_sample"] == 3
    with pytest.raises(ValueError, match="unsafe public"):
        prepare_one(path, "anonymous", stage)
    with pytest.raises(ValueError):
        inspect_dat(info, raw[:-1])
    assert not list(stage.iterdir())


def test_two_field_header_and_nanosecond_clock(pair):
    old = (b"STATION,DEVICE\n1,1A,0D\n1,IA,A,,A,1,0,0,-10,10\n"
           b"50\n1\n1000,2\n12/31/2000,00:00:00.000000\n"
           b"12/31/2000,00:00:00.001000\nASCII\n")
    cfg = parse_cfg(old)
    assert cfg.revision == "1991" and cfg.delay_ns == 1_000_000
    raw = pair[0].read_bytes().replace(b".999000", b".999000001").replace(
        b".001000", b".001000002").replace(b"ASCII\r\n1", b"ASCII\r\n10")
    cfg = parse_cfg(raw)
    assert cfg.delay_ns == 2_000_001 and cfg.precision == 9
    assert inspect_dat(cfg, b"1,0,1,0\n2,100000,2,0\n3,200000,3,1")["max_error_ticks"] == 0


def test_failed_reopen_does_not_publish_or_leave_files(pair, monkeypatch):
    path, stage = pair
    def fail(_):
        raise OSError("readback failed")

    monkeypatch.setattr("osc_tools.io.comtrade_pair.load_oscillogram", fail)
    with pytest.raises(OSError, match="readback failed"):
        prepare_one(path, "closed", stage)
    assert not list(stage.iterdir())
