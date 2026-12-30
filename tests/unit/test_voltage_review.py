from hashlib import sha256

import numpy as np
import pytest

from osc_tools.data_management.analog_plan import plan_analogs
from osc_tools.data_management.voltage_review import (
    ordered_input_voltages,
    apply_voltage_map, incomplete_voltages, source_voltage_names, voltage_corrections,
    voltage_evidence, voltage_groups, voltage_name,
)
from osc_tools.data_management.renaming import (
    _rename_duplicate_analog_signals_in_lines, audit_analog_templates, rename_analog_signals,
)


@pytest.mark.parametrize("phases", [("B", "C"), ("", "")])
def test_ordered_inputs_require_complete_template(tmp_path, phases):
    names = []
    for s, phase in enumerate(phases, 1):
        names.extend((f"U{x}.сш{s}", x, "V") for x in "ABC")
        names.append(("Резерв", "", "V"))
        names.extend((f"I{x}.сш{s}", x, "A") for x in "ABC")
        names.append((f"Uвв{s}", phase, "V"))
    lines = ["test\n", "16,16A,0D\n"] + [
        f"{i},{name},{phase},,{unit},1\n" for i, (name, phase, unit) in enumerate(names, 1)]
    cfg = tmp_path / "inputs.cfg"
    cfg.write_text("".join(lines), encoding="utf8")
    table = tmp_path / "names.csv"
    table.write_text("Key,universal_code\n" + "".join(
        f"Uвв{s} | phase:{ph},?\n" for s, ph in enumerate(phases, 1)), encoding="utf8")
    rename_analog_signals(str(tmp_path), str(table))
    result = cfg.read_text(encoding="utf8").splitlines()
    assert result[9] == "8,U | CableLine-1 | phase: AB,AB,,V,1"
    assert result[17] == "16,U | CableLine-2 | phase: BC,BC,,V,1"
    cfg.write_text("".join(lines).replace("UA.сш1", "other"), encoding="utf8")
    rename_analog_signals(str(tmp_path), str(table))
    assert "CableLine-2 | phase: AB" in cfg.read_text(encoding="utf8")
    assert "phase: BC" not in cfg.read_text(encoding="utf8")


def test_repeated_line_never_creates_another_cable():
    lines = ["test\n", "2,2A,0D\n"] + [
        f"{i},U | CableLine-1 | phase: CA,CA,,V,1\n" for i in (1, 2)]
    with pytest.warns(UserWarning, match="CA"):
        assert _rename_duplicate_analog_signals_in_lines(lines, "x") == (lines, False, [])


def test_template_audit_reports_conflicts_without_editing_rows():
    rows = [
        dict(Key="Uвв2 | phase:C", universal_code="U | CableLine-1 | phase: C"),
        dict(Key="TVL1-N | phase:", universal_code="U | BusBar-1 | phase: N"),
        dict(Key="TVL1-N | phase:", universal_code="?"),
        dict(Key="VoltageUL23 | phase:", universal_code="U | BusBar-1 | phase: BC")]
    flags = dict(audit_analog_templates(rows))
    assert flags[2] == ["section"]
    assert {"duplicate_key", "explicit_voltage"} <= set(flags[3])
    assert not flags[5]
    assert rows[2]["universal_code"] == "?"


def test_classify_source_before_projecting_dropped_phase():
    source = [(name, phase, "", "V") for name in ("UВ1СШ", "U1СШ") for phase in "ABC"]
    names = source_voltage_names(source, [1, 2, 4, 5, 6])
    assert names == {1: "U | CableLine-1 | phase: A", 2: "U | CableLine-1 | phase: B",
                     3: "U | BusBar-1 | phase: A", 4: "U | BusBar-1 | phase: B",
                     5: "U | BusBar-1 | phase: C"}
    assert incomplete_voltages(names.values()) == {"CableLine-1": ["A", "B"]}
    with pytest.raises(ValueError):
        source_voltage_names(source, [1, 1])
    source[0] = ("UВ1СШ C", "A", "", "V")
    assert not source_voltage_names(source, range(1, 7))


def test_source_pair_and_ambiguous_two_inputs():
    source = [(f"UВ2СШ {phase}", phase, "", "В") for phase in "AC"]
    source.extend(("U2СШ", phase, "", "В") for phase in "ABC")
    names = source_voltage_names(source, range(1, 6))
    assert names[1] == "U | CableLine-2 | phase: AB"
    assert names[2] == "U | CableLine-2 | phase: BC"
    assert not source_voltage_names([("Uвв1", "B", "", "В"), ("Uвв2", "C", "", "В")], [1, 2])


def test_current_label_requires_voltage_evidence_and_voltage_units():
    row = dict(position=1, before="I | Bus-3 | phase: B", phase_before="B",
               after="U | CableLine-1 | phase: C", phase_after="C")
    for unit in ("V", "A"):
        cfg = f"fixture\n1,1A,0D\n1,I | Bus-3 | phase: B,B,,{unit},1\n".encode()
        row["sha256"] = sha256(cfg).hexdigest()
        with pytest.raises(ValueError):
            apply_voltage_map(cfg, [row])
        verified = dict(row, reason="source_voltage")
        if unit == "A":
            with pytest.raises(ValueError):
                apply_voltage_map(cfg, [verified])
        else:
            assert b"CableLine-1 | phase: C,C,,V" in apply_voltage_map(cfg, [verified])


def test_voltage_map_checks_source_and_preserves_digital_block():
    cfg = (b"fixture\r\n3,2A,1D\r\n1, U | BusBar-1 | phase: A, A, ,V,1\r\n"
           b"2, U | CableLine-1 | phase: BC, BC, ,V,2\r\n1,marker,A,,0\r\n")
    row = dict(sha256=sha256(cfg).hexdigest(), position="1", before="U | BusBar-1 | phase: A",
               phase_before="A", after="U | CableLine-1 | phase: AB", phase_after="AB")
    result = apply_voltage_map(cfg, [row])
    assert result == cfg.replace(b"BusBar-1 | phase: A, A,", b"CableLine-1 | phase: AB, AB,")
    for change in (dict(position=3), dict(phase_after="BA"), dict(sha256="stale"),
                   dict(before="wrong"), dict(after="U | CableLine-1 | phase: BC", phase_after="BC")):
        with pytest.raises(ValueError):
            apply_voltage_map(cfg, [dict(row, **change)])
    with pytest.raises(ValueError):
        apply_voltage_map(cfg, [row, row])


def test_dictionary_warns_for_isolated_phase(tmp_path):
    cfg = tmp_path / "one.cfg"
    cfg.write_text("fixture\n1,1A,0D\n1,U1,A,,V,1\n", encoding="utf8")
    codes = tmp_path / "names.csv"
    codes.write_text("Key,universal_code\nU1 | phase:A,U | BusBar-1 | phase: A\n", encoding="utf8")
    with pytest.warns(UserWarning, match="BusBar-1"):
        rename_analog_signals(str(tmp_path), str(codes))


def test_alias_requires_verified_source():
    names = ["U | BusBar-1 | phase: A", "U | BusBar-3 | phase: A",
             "U | BusBar-1 | phase: B", "U | BusBar-1 | phase: C"]
    assert not voltage_corrections(enumerate(names, 4))
    names[1] = names[0]
    assert voltage_corrections(enumerate(names, 4)) == {4: "U | BusBar-1 | phase: AB"}


def test_paired_cables_include_last_signal_without_using_amplitude():
    names = [f"U | {kind}-{section} | phase: {phase}" for section in (1, 2)
             for kind, phases in (("BusBar", "ABCN"), ("CableLine", "A"))
             for phase in phases]
    assert voltage_corrections(enumerate(names, 1)) == {
        5: "U | CableLine-1 | phase: AB", 10: "U | CableLine-2 | phase: AB"}
    assert voltage_corrections(enumerate(names[:-1], 1)) == {5: "U | CableLine-1 | phase: AB"}


@pytest.mark.parametrize("source,target", [("BA", "AB"), ("CB", "BC"), ("AC", "CA"), ("СВ", "BC")])
def test_line_names_use_latin_cyclic_order(source, target):
    assert voltage_name(f"U | CableLine-1 | phase: {source}") == f"U | CableLine-1 | phase: {target}"
    assert voltage_name(f"I | Bus-1 | phase: {source}") == f"I | Bus-1 | phase: {source}"


def test_keep_existing_line_location():
    names = [f"U | BusBar-12 | phase: {ph}" for ph in ("A", "B", "C", "BA")]
    assert voltage_corrections(enumerate(names, 1)) == {4: "U | BusBar-12 | phase: AB"}
    assert voltage_corrections(enumerate(names + ["U | CableLine-12 | phase: BC"], 1)) == {
        4: "U | BusBar-12 | phase: AB"}
    assert not incomplete_voltages(names)
    assert incomplete_voltages(names[:2]) == {"BusBar-12": ["A", "B"]}


def test_duplicate_voltage_requires_review_before_section_assignment():
    lines = ["fixture\n", "4,4A,0D\n"] + [
        f"{i},U | BusBar-1 | phase: {ph},{ph},,V,1,0,0,-1,1,1,1,S\n"
        for i, ph in enumerate("AABC", 1)]
    with pytest.warns(UserWarning, match="BusBar-1"):
        result, changed, log = _rename_duplicate_analog_signals_in_lines(lines, "test.cfg")
    assert changed and log[0]["position"] == 1
    assert result[2].startswith("1,U | BusBar-1 | phase: AB,AB,")
    assert result[3:] == lines[3:]


def test_busbar_aliases_preserve_both_assignments_and_number_12():
    channels = [(4, "U | BusBar-1 | phase: A"), (5, "U | BusBar-12 | phase: А"),
                (6, "U | BusBar-1 | phase: B"), (7, "U | BusBar-1 | phase: C")]
    assert list(voltage_groups(channels)) == [(4, (5, 6, 7)), (5, (4, 6, 7))]
    assert not list(voltage_groups(channels + [(8, "U | BusBar-12 | phase: B"),
                                               (9, "U | BusBar-12 | phase: C")]))


def test_voltage_groups_ignore_currents_and_already_named_line_voltage():
    channels = [(1, "U | CableLine-2 | phase: AB"), (2, "I | Bus-2 | phase: A"),
                (3, "U | BusBar-2 | phase: A"), (4, "U | BusBar-2 | phase: B"),
                (5, "U | BusBar-2 | phase: C")]
    assert not list(voltage_groups(channels))
    channels[0] = (1, "U | CableLine-2 | phase: A")
    assert list(voltage_groups(channels)) == [(1, (3, 4, 5)), (3, (1, 4, 5))]


@pytest.mark.parametrize("first,second", [(0, 1), (1, 0), (0, 2), (2, 0), (1, 2), (2, 1)])
def test_directed_voltage_difference_uses_all_samples(first, second):
    angle = np.arange(200) * 2 * np.pi / 40
    phases = np.sin(angle[:, None] - np.arange(3) * 2 * np.pi / 3)
    phases += 0.2 * np.cos(angle[:, None])  # common component cancels
    line = phases[:, first] - phases[:, second]
    v = np.column_stack([line, phases])
    result = voltage_evidence(v, 1, (2, 3, 4))
    direction = "ABC"[first] + "ABC"[second]
    assert result["errors"][direction] == 0
    assert result["errors"][direction[::-1]] == pytest.approx(2)
    v[:, 0] *= 2
    assert voltage_evidence(v, 1, (2, 3, 4))["errors"][direction] == pytest.approx(.5)


def test_invalid_voltage_comparisons_are_not_evidence():
    v = np.arange(32.).reshape(8, 4)
    for positions in [(1, 3, 4), (0, 3, 4), (2, 3, 5)]:
        with pytest.raises(ValueError):
            voltage_evidence(v, 1, positions)
    for value in (0, np.nan, np.inf):
        v[:, 0] = value
        with pytest.raises(ValueError):
            voltage_evidence(v, 1, (2, 3, 4))



def block(phases, section=1):
    return [(f"U | BusBar-{section} | phase: {p}", p, "", "V") for p in phases]


@pytest.mark.parametrize("before,after", [
    ("A", "AB"), ("AB", "AB BC"), ("AAA", "AB BC CA"), ("ABC", "A B C"),
    ("AABC", "AB A B C"), ("ABCA", "A B C AB"), ("AABCA", "AB A B C BC"),
    ("ABCABC", "A B C A B C"), ("ABCN", "A B C N"), ("ACB", "A C B"),
    ("AAAA", "A A A A"), (["A", "AB"], "A AB"), (["N", "N"], "N N"),
    (["CA", "CA"], "CA CA"), (["BA", "BA"], "AB AB"),
])
def test_complete_analog_order(before, after):
    plan = plan_analogs(block(before), {})
    assert [r.phase for r in plan] == after.split()
    assert [r.name for r in plan] == [x[0] for x in block(after.split())]
    assert all(r.name == r.source[0] for r in plan_analogs(block(after.split()), {}))


def test_position_projection_and_interruptions():
    assert [r.phase for r in plan_analogs(block("ABC"), {}, [1, 3])] == ["A", "C"]
    current = ("I | Bus-1 | phase: A", "A", "", "A")
    for gap in [current, block("N")[0], ("?", "", "", ""), block("A", 2)[0]]:
        rows = plan_analogs(block("A")+[gap]+block("BC"), {})
        assert rows[0].conflict == "phase_order"
    assert [r.phase for r in plan_analogs(block("AB")+block("C", 2), {})] == ["AB", "BC", "AB"]
    assert plan_analogs([("u", "", "", "A")], {"u | phase:": block("A")[0][0]})[0].name == "u"
    assert all(r.conflict == "duplicate" for r in plan_analogs([current]*2, {}))


def test_ul12_full_layout():
    source = [(name, "", "", "V" if name.startswith("Voltage") else "A") for name in
              "CurrentIL1 CurrentIL2 CurrentIL3 VoltageUL12 VoltageUL23 VoltageUL12 CurrentIo VoltageUL23".split()]
    assert set(ordered_input_voltages(source)) == {4, 5, 6, 8}
    source[0] = ("other", "", "", "A")
    assert not ordered_input_voltages(source)


@pytest.mark.parametrize("section", [0, 1, 2, 12])
def test_dictionary_to_csv(tmp_path, section):
    from osc_tools.core.comtrade_custom import Comtrade
    import csv
    names = ["Ua", "Ua", "Ub", "Uc", "ia", "ia2"]
    cfg = tmp_path / "case.cfg"
    dat = cfg.with_suffix(".dat")
    dat.write_bytes(b"unchanged")
    cfg.write_bytes(("case\r\n7,6A,1D\r\n" + "".join(
        f"{i},{n},,,{'V' if i <= 4 else 'A'},1,0\r\n" for i, n in enumerate(names, 1))
        + "1,flag,,,0\r\n").encode())
    table = tmp_path / "names.csv"
    table.write_text("Key,universal_code\n" + "".join(
        f"{n} | phase:,{code}\n" for n, code in zip(["Ua", "Ub", "Uc", "ia", "ia2"],
        [x[0] for x in block("ABC", section)] + [f"I | Bus-{section} | phase: A"]*2)), encoding="utf-8-sig")
    with pytest.warns(UserWarning):
        rename_analog_signals(tmp_path, table)
        first = cfg.read_bytes()
        rename_analog_signals(tmp_path, table)
    assert cfg.read_bytes() == first and first.endswith(b"1,flag,,,0\r\n")
    assert dat.read_bytes() == b"unchanged"
    rec = Comtrade()
    rec._analog_channel_ids = [line.split(",")[1] for line in first.decode().splitlines()[2:8]]
    assert rec.analog_channel_ids[:4] == [x[0] for x in block(["AB","A","B","C"], section)]
    assert rec.analog_channel_ids[4:] == [f"I | Bus-{section} | phase: A"]*2
    rec._total_samples, rec._time_values = 1, [0]
    rec._analog_values = [[i] for i in range(6)]
    header, data = list(csv.reader(rec.to_dataframe().write_csv().splitlines()))
    assert len(set(header)) == 7 and list(map(int, data[1:])) == list(range(6))


def test_no_cascade_from_canonical_current_and_no_current_order():
    name = "I | Bus-2 | phase: B"
    codes = {"IB | phase:B": name, "I|Bus-2|phase:B | phase:B": "I | Bus-12 | phase: B"}
    assert plan_analogs([("IB", "B", "", "A")], codes)[0].name == name
    assert plan_analogs([(name, "B", "", "A")], codes)[0].name == name
    currents = [(f"I | Bus-2 | phase: {p}", p, "", "A") for p in "CAC"]
    assert [r.name for r in plan_analogs(currents, {})] == [x[0] for x in currents]


def test_ambiguous_input_count_and_missing_phase():
    for count, expected in [(1, ["AB"]), (2, ["AB", "BC"]), (3, list("ABC"))]:
        plan = plan_analogs([("Uвв2", "", "", "V")] * count, {"Uвв2 | phase:": "?"})
        assert [r.phase for r in plan] == expected
    src = [("UВ1СШ", f" {p}", "", "V") for p in "ABC"]
    src += [("U1СШ", f" {p}", "", "V") for p in "ABC"]
    codes = {f"{name} | phase:{ph.strip()}": block(ph.strip())[0][0] for name, ph, _, _ in src}
    plan = plan_analogs(src, codes, [1, 3, 4, 5, 6])
    assert [r.name for r in plan[:2]] == [f"U | CableLine-1 | phase: {p}" for p in "AC"]


def test_cp1251_cfg_keeps_bytes_and_does_not_import_next_code(tmp_path):
    cfg = tmp_path / "input.cfg"
    before = "Замер,1,1999\r\n2,1A,1D\r\n1,Ввод,A,цепь,В,1,0\r\n1,Контакт,,,0\r\n"
    cfg.write_bytes(before.encode("cp1251"))
    table = tmp_path / "codes.csv"
    table.write_text("Key;universal_code;next_code\nВвод | phase:A;U | BusBar-12 | phase: A;?\n",
                     encoding="utf-8-sig")
    with pytest.warns(UserWarning, match="residual"):
        rename_analog_signals(tmp_path, table, delimiter=";")
    assert cfg.read_bytes() == before.replace("Ввод,A", "U | BusBar-12 | phase: AB,AB").encode("cp1251")
