"""Contracts for verified COMTRADE copies and exact FLOAT32 conversion."""
from hashlib import sha256
import os
import struct

import pytest

from osc_tools.io.comtrade_pair import inspect_dat, parse_cfg, prepare_one, split_cff, verify_one


@pytest.mark.parametrize("inf,hdr", [(b"", b"  header  \r\n"), (b"\xff\x80\n\n", b"")])
def test_split_cff_preserves_payloads_and_stops_at_binary(inf, hdr):
    dat = b"\xff\x00\n--- file type: CFG ---\r\n\x00"
    raw = (b"--- file type: CFG ---\r\nconfig\r\n--- file type: INF ---\r\n" + inf +
           b"--- file type: HDR ---\n" + hdr +
           b"--- file type: DAT FLOAT32: %010d ---\r\n" % len(dat) + dat)
    assert split_cff(raw) == {"CFG": b"config\r\n", "INF": inf, "HDR": hdr, "DAT": dat}
    for invalid in (raw[:-1], raw + b"\n", raw.replace(b"HDR", b"INF"),
                    raw.replace(b"INF", b"BAD"), b"prefix\n" + raw):
        with pytest.raises(ValueError):
            split_cff(invalid)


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


def test_cff_cfg_allows_lowercase_format_and_one_separator_line_only(pair):
    raw = pair[0].read_bytes().replace(b"ASCII", b"float32") + b"\r\n"
    with pytest.raises(ValueError, match="tail"):
        parse_cfg(raw)
    cfg = parse_cfg(raw, cff=True)
    assert cfg.kind == "FLOAT32" and "float32\r\n" in cfg.lines
    with pytest.raises(ValueError, match="tail"):
        parse_cfg(raw + b"extra\r\n", cff=True)


def test_private_companions_and_variants(pair):
    src, stage = pair
    src.with_suffix(".INF").write_bytes(b"SECRET\xff")
    src.with_suffix(".xml").write_bytes(b"<SECRET/>")
    result = prepare_one(src, "closed-full", stage)
    out = result["output"]
    assert set(result["companions"]) == {".hdr", ".inf", ".xml"}
    for role, digest in result["companions"].items():
        assert sha256(out.with_suffix(role).read_bytes()).hexdigest() == digest
    src.with_suffix(".hdr").write_bytes(b"changed")
    with pytest.raises(ValueError, match="companion mismatch"):
        verify_one(src, out, "closed-full")
    assert prepare_one(src, "closed-full", stage)["output"] != out
    assert out.with_suffix(".hdr").read_bytes() == b"SECRET"
    src.with_suffix(".extra").write_bytes(b"SECRET")
    with pytest.raises(ValueError, match="unclassified"):
        prepare_one(src, "closed-full", stage)


@pytest.mark.parametrize("profile", ["anonymous", "delay-preview"])
def test_redaction_boundary(pair, profile):
    src, stage = pair
    src.with_suffix(".INF").write_bytes(b"SECRET")
    src.with_suffix(".xml").write_bytes(b"SECRET")
    src.write_bytes(src.read_bytes().replace(b",A,SECRET", b",SECRET,SECRET"))
    out = prepare_one(src, profile, stage)["output"]
    assert {p.name for p in out.parent.iterdir()} == {"record.cfg", "record.dat"}
    assert all(b"SECRET" not in p.read_bytes() for p in out.parent.iterdir())
    out.with_suffix(".hdr").write_bytes(b"SECRET")
    with pytest.raises(ValueError, match="unexpected sidecar"):
        verify_one(src, out, profile)
    out.with_suffix(".hdr").unlink()
    os.utime(out, (946684800, 946684800.5))
    with pytest.raises(ValueError, match="unsafe mtime"):
        verify_one(src, out, profile)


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


@pytest.mark.parametrize("unit", ["%", "°", "SECRET"])
def test_redacted_units(pair, unit):
    src, stage = pair
    src.write_bytes(src.read_bytes().replace(b",A,2,", f",{unit},2,".encode()))
    if unit == "SECRET":
        with pytest.raises(ValueError, match="unapproved unit"):
            prepare_one(src, "anonymous", stage)
        return
    out = prepare_one(src, "anonymous", stage)["output"]
    assert parse_cfg(out.read_bytes()).lines[2].split(",")[4] == unit
    assert out.with_suffix(".dat").read_bytes() == src.with_suffix(".dat").read_bytes()


def test_clear_padding_preserves_fronts_across_word_boundary(pair):
    src, stage = pair
    cfg = src.read_bytes().replace(b"2,1A,1D", b"18,1A,17D").replace(b"ASCII", b"FLOAT32")
    src.write_bytes(cfg.replace(b"1,SECRET,,SECRET,0", b"\r\n".join(
        f"{i},SECRET,,SECRET,0".encode() for i in range(1, 18))))
    raw = b"".join(struct.pack("<IIfHH", i+1, i*1000, -0., i << 14, 0xfffe | (i%2))
                   for i in range(3))
    src.with_suffix(".dat").write_bytes(raw)
    with pytest.raises(ValueError, match="unsafe public"):
        prepare_one(src, "anonymous", stage)
    report = prepare_one(src, "anonymous-padding", stage)
    out = report["output"]
    assert report["numeric"]["edges"] == [0]*14 + [2, 1, 2]
    assert report["numeric"]["cleared_rows"] == 3 and report["clock"]["padding_rows"] == 0
    assert report["output_delay_ns"] == 0 and not report["publish"]
    assert src.with_suffix(".dat").read_bytes() == raw
    dat = out.with_suffix(".dat")
    clean = dat.read_bytes()
    for index, reason in [(11, "outside final word"), (14, "digital mismatch"), (15, "layout")]:
        changed = bytearray(clean)
        changed[index] ^= 128 if index == 11 else 1
        dat.write_bytes(changed)
        os.utime(dat, (946684800, 946684800))
        with pytest.raises(ValueError, match=reason):
            verify_one(src, out, "anonymous-padding")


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
    def fail(cfg, dat):
        raise OSError("readback failed")

    monkeypatch.setattr("osc_tools.io.comtrade_pair._read_pair", fail)
    with pytest.raises(OSError, match="readback failed"):
        prepare_one(path, "closed", stage)
    assert not list(stage.iterdir())


@pytest.mark.parametrize("kind,code", [("ASCII", None), ("BINARY", "h"), ("FLOAT32", "f")])
def test_exact_float32_preserves_calibration_clock_and_edges(pair, kind, code):
    source, stage = pair
    cfg = source.read_bytes().replace(b"ASCII", kind.encode()).replace(
        b"A,2,1,0,", b"A,2,1,35,").replace(b"10,1,S", b"10,1,P")
    source.write_bytes(cfg)
    if code:
        source.with_suffix(".dat").write_bytes(b"".join(
            struct.pack("<II"+code+"H", i+1, i*1000, v, int(i == 1) | (0x8000 if code == "h" else 0))
            for i, v in enumerate([3, 2, 0])))
    report = prepare_one(source, "float32-exact", stage)
    output = report["output"]
    assert output.read_bytes() == cfg.replace(kind.encode(), b"FLOAT32")
    assert report["source_dat_sha256"] == sha256(source.with_suffix(".dat").read_bytes()).hexdigest()
    assert report["dat_sha256"] == sha256(output.with_suffix(".dat").read_bytes()).hexdigest()
    assert report["numeric"]["edges"] == [2] and report["numeric"]["missing"] == [0]
    assert output.with_suffix(".dat").read_bytes() == b"".join(
        struct.pack("<IIfH", i+1, i*1000, v, int(i == 1)) for i, v in enumerate([3, 2, 0]))
    assert not report["publish"]


@pytest.mark.parametrize("field", [b"0.1", b"16777217", b"1.00000000000000001", b"99999"])
def test_float32_blocks_loss_before_staging(pair, field):
    source, stage = pair
    dat = source.with_suffix(".dat")
    dat.write_bytes(dat.read_bytes().replace(b",3,", b"," + field + b","))
    with pytest.raises(ValueError, match="lossy|missing"):
        prepare_one(source, "float32-exact", stage)
    assert not list(stage.iterdir())


def test_float32_nan_copy(pair):
    source, stage = pair
    source.write_bytes(source.read_bytes().replace(b"ASCII", b"FLOAT32"))
    raw = b"".join(struct.pack("<IIfH", i+1, i*1000, v, 0)
                   for i, v in enumerate([1., float("nan"), -3.]))
    source.with_suffix(".dat").write_bytes(raw)
    report = prepare_one(source, "float32-exact", stage)
    assert report["numeric"]["missing"] == [1]
    with pytest.raises(ValueError, match="unsafe FLOAT32"):
        prepare_one(source, "anonymous", stage)
    assert report["output"].with_suffix(".dat").read_bytes() == raw


def test_float32_rejects_one_tick_jitter_and_unknown_scale(pair):
    source, stage = pair
    dat = source.with_suffix(".dat")
    original = dat.read_bytes()
    dat.write_bytes(original.replace(b"1000", b"1001"))
    with pytest.raises(ValueError, match="irregular DAT clock at sample 2"):
        prepare_one(source, "float32-exact", stage)
    dat.write_bytes(original)
    source.write_bytes(source.read_bytes().replace(b"10,1,S", b"0,1,S"))
    with pytest.raises(ValueError, match="unconfirmed scale"):
        prepare_one(source, "float32-exact", stage)
    assert not list(stage.iterdir())


@pytest.mark.parametrize("offset,reason", [(4, "clock"), (8, "analog"), (12, "digital")])
def test_independent_conversion_verifier_detects_tampering(pair, offset, reason):
    source, stage = pair
    output = prepare_one(source, "float32-exact", stage)["output"]
    dat = output.with_suffix(".dat")
    buf = bytearray(dat.read_bytes())
    buf[offset] ^= 1
    dat.write_bytes(buf)
    with pytest.raises(ValueError, match=reason):
        verify_one(source, output, "float32-exact")


@pytest.mark.parametrize("profile", ["closed-full", "anonymous"])
def test_explicit_cp1251_1999(pair, profile):
    src, stage = pair
    raw = (src.read_bytes().replace(b"2013", b"1999").replace(b"+3,+3\r\n0,0\r\n", b"")
           .replace(b"SECRET", "Ток".encode("cp1251")))
    src.write_bytes(raw)
    with pytest.raises(UnicodeDecodeError):
        prepare_one(src, profile, stage)
    with pytest.raises(ValueError, match="unsupported CFG encoding"):
        prepare_one(src, profile, stage, encoding="auto")
    result = prepare_one(src, profile, stage, encoding="cp1251")
    out = result["output"]
    check = verify_one(src, out, profile, encoding="cp1251")
    assert check["source_encoding"] == "cp1251"
    assert parse_cfg(out.read_bytes(), check["output_encoding"]).revision == "1999"
    assert out.with_suffix(".dat").read_bytes() == src.with_suffix(".dat").read_bytes()
    if profile == "closed-full":
        assert out.read_bytes() == raw
    else:
        assert check["output_encoding"] == "utf-8-sig"
        assert "Ток" not in out.read_text(encoding="utf8")
    with pytest.raises(ValueError, match="conversion requires UTF-8"):
        prepare_one(src, "float32-exact", stage, encoding="cp1251")
