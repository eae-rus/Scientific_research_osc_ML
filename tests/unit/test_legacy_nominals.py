"""Stage 10. Legacy rows stay attached to H even for identical CFG and DAT."""

import csv

import pytest

from osc_tools.features.legacy_nominals import LegacyNominals
from osc_tools.io.position_csv import pair_record


def make_pair(root, name, channels, values):
    path = root / f"{name}.cfg"
    path.write_text(
        "\n".join(
            [
                "demo,x,1999",
                f"{len(channels)},{len(channels)}A,0D",
                *(
                    f"{i},{label},A,,A,1,0,0,-1000,1000,10,1,{ps}"
                    for i, (label, ps) in enumerate(channels, 1)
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
        encoding="ascii",
    )
    path.with_suffix(".dat").write_text(
        "".join(
            f"{i + 1},{i * 1000}," + ",".join(map(str, values)) + "\n" for i in range(2)
        ),
        encoding="ascii",
    )
    return path


def table(root, *rows):
    path = root / "old.csv"
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        writer = csv.writer(f, delimiter=";")
        writer.writerow(
            ["H", "norm", "1Ip_PS", "1Ip_base", "1Ip_h1", "1Ip_hx", "comment"]
        )
        for row in rows:
            writer.writerow([*row, "0003.00", "", "a;b\nc"])
    return LegacyNominals(path, delimiter=";", name_column="H")


@pytest.mark.parametrize(
    "ps,cfg,base,status,outcome,issues",
    [
        ("s", "S", "1", "YES", "ok", ()),
        ("S", "s", "1", "YES", "ok", ()),
        ("P", "p", "1", "YES", "ok", ()),
        ("p", "P", "1", "YES", "ok", ()),
        ("p", "S", "1", "YES", "scale", ("ps_mismatch",)),
        ("1", "S", "", "YES", "scale", ("unknown_ps", "missing_base")),
        ("1", "S", "1", "YES", "scale", ("unknown_ps",)),
        ("", "S", "", "YES", "scale", ("missing_ps", "missing_base")),
        ("s", "S", "", "YES", "base", ("missing_base",)),
        ("s", "S", "0", "YES", "base", ("invalid_base",)),
        ("p", "P", "inf", "YES", "base", ("invalid_base",)),
        ("s", "P", "1", "YES_raw", "denied", ("denied", "ps_mismatch")),
        ("s", "S", "1", "NOT_YES", "denied", ("denied",)),
    ],
)
def test_legacy_evidence(tmp_path, ps, cfg, base, status, outcome, issues):
    record = pair_record(make_pair(tmp_path, "raw", [("IA", cfg)], [20]), "v")
    old = table(tmp_path, ["001", status, ps, base], ["nan", "YES", "S", "2"])
    raw = old.path.read_bytes()
    (result,) = old.check("001", record, {("v", 1): (1, "Ip")}, allowed={"YES"})
    assert result.issues == issues
    assert result.result.status == outcome
    assert result.result.values == ([1, 1] if outcome == "ok" else None)
    assert result.source.number == 2
    assert list(result.source.fields.values()) == [
        "001",
        status,
        ps,
        base,
        "0003.00",
        "",
        "a;b\nc",
    ]
    assert old.service_rows[0].number == 3 and old.lookup("nan") is None
    assert old.path.read_bytes() == raw


def test_identical_pair_different_names_and_projection(tmp_path):
    channels = [("IA", "P"), ("IB", "S"), ("IA", "S")]
    original = make_pair(tmp_path, "full", channels, [20, 30, 40])
    short = make_pair(tmp_path, "short", channels[::2], [20, 40])
    record = pair_record(short, "pair", original=original, positions=[1, 3])
    path = tmp_path / "legacy.csv"
    path.write_text(
        "name,norm,0Ip_PS,0Ip_base,12Ip_PS,12Ip_base\n"
        "Ha,YES,p,1,s,2\nHb,YES_SCM,p,2,s,8\n",
        encoding="utf8",
    )
    table = LegacyNominals(path)
    assignments = {("pair", 1): (0, "Ip"), ("pair", 3): (12, "Ip")}
    for name, expected in [
        ("hb", [0.5, 0.25]),
        ("HA", [1.0, 1.0]),
        ("hb", [0.5, 0.25]),
    ]:
        rows = list(table.check(name, record, assignments, allowed={"YES", "YES_SCM"}))
        assert [x.result.channel["column"] for x in rows] == ["IA", "IB", "IA_2"]
        assert rows[1].result.status == "excluded"
        assert [x.result.values[0] for x in rows[::2]] == expected
        assert all(x.source.name.casefold() == name.casefold() for x in rows)
    missing = list(table.check("other", record, assignments, allowed="YES"))
    assert [x.result.status for x in missing] == ["missing", "excluded", "missing"]
    assert all(x.issues == ("missing_name",) for x in missing)
    with pytest.raises(ValueError, match="another version"):
        list(table.check("Ha", record, {("wrong", 1): (0, "Ip")}, allowed="YES"))


def test_ambiguous_source_rejected(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        table(tmp_path, ["a", "YES", "S", ""], ["A", "YES", "", "1"])
    path = tmp_path / "x.csv"
    for text in ("name,norm,norm\n", "name,norm\nx,YES,extra\n", "name,norm\nx\n"):
        path.write_text(text, encoding="utf8")
        with pytest.raises(ValueError):
            LegacyNominals(path)


@pytest.mark.parametrize("status", ["YES", "YES_raw", "YES_SCM", "YES_A3", "YES_A6"])
def test_all_legacy_fields_and_exact_status(tmp_path, status):
    cfg = make_pair(tmp_path, "legacy", [("IA", "S")], [20])
    record = pair_record(cfg, "component")
    header = ["name", "norm", "1Ip_base", "1Ip_PS"] + [f"extra_{i}" for i in range(289)]
    fields = ["0001", status, "1.00", "s"] + [
        str(i) if i % 3 else "" for i in range(289)
    ]
    path = tmp_path / "v14.csv"
    with path.open("w", newline="", encoding="utf8") as f:
        csv.writer(f).writerows([header, fields])
    old = LegacyNominals(path)
    assert list(old.lookup("0001").fields.items()) == list(
        zip(header, fields, strict=True)
    )
    assignments = {("component", 1): (1, "Ip")}
    (check,) = old.check("0001", record, assignments, allowed=status)
    assert check.result.values == [1, 1] and check.source.fields["norm"] == status
    (check,) = old.check("0001", record, assignments, allowed="YES")
    assert check.result.status == ("ok" if status == "YES" else "denied")


def test_missing_cfg_ps_never_inferred_from_nominals(tmp_path):
    cfg = make_pair(tmp_path, "legacy", [("IA", "S")], [20])
    lines = cfg.read_text(encoding="ascii").splitlines()
    lines[0] = "demo,x,1991"
    lines[2] = ",".join(lines[2].split(",")[:10])
    cfg.write_text("\n".join(lines[:-1]) + "\n", encoding="ascii")
    record = pair_record(cfg, "v")
    old = table(tmp_path, ["Ha", "YES", "s", "1"])
    (check,) = old.check("Ha", record, {("v", 1): (1, "Ip")}, allowed="YES")
    assert check.issues == ("unknown_cfg_ps",)
    assert check.result.status == "scale" and check.result.values is None
