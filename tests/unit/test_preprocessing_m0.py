"""M0 contracts. Legacy corruption is evidence, never a target for new code."""
import ast
import json
from pathlib import Path
import subprocess
import sys

import pytest

from osc_tools.data_management import processing, renaming
from osc_tools.data_management.channel_names import replace_channel_name
from osc_tools.data_management.comtrade_processing import ReadComtrade
from scripts.benchmark_preprocessing import ROW, pair

ROOT = Path(__file__).resolve().parents[2]


def notebook_rules():
    notebook = ROOT / "notebooks/002_run_processing_oscillograms_guide.ipynb"
    cell = json.loads(notebook.read_text(encoding="utf8"))["cells"][20]
    tree = ast.parse("".join(cell["source"]))
    return next(ast.literal_eval(node.value) for node in tree.body
                if isinstance(node, ast.Assign)
                and ast.unparse(node.targets[0]) == "replacement_rules")


def test_cell21_cascade(tmp_path):
    cfg = pair(tmp_path)
    dat = cfg.with_suffix(".dat")
    original = cfg.read_bytes(), dat.read_bytes()
    rules = notebook_rules()

    def apply(rules, expected, count):
        result = renaming.find_and_fix_russian_chars_in_cfg(tmp_path, replacement_rules=rules)
        assert result["errors"] == []
        assert list(result["replacements_made"].values()) == ([count] if count else [])
        lines = cfg.read_text(encoding="utf8").splitlines()
        assert lines[1:3] == ["1,1A,0D", expected]
        assert dat.read_bytes() == original[1]

    apply(None, ROW, 0)
    assert cfg.read_bytes() == original[0]
    apply([r for r in rules if r != ("Nк", "N")], ROW.replace("н-к", "Nк"), 2)
    apply(rules, ROW.replace("н-к", "N"), 2)
    cfg.write_bytes(original[0])
    apply(rules, ROW.replace("н-к", "N"), 4)
    apply(rules, ROW.replace("н-к", "N"), 0)


@pytest.mark.parametrize("rename", ["cell21", "cell26"])
def test_global_vs_exact(tmp_path, rename):
    rows = [ROW.replace(",A,", ",н-к,"), "2,Xн-к,N,н-к,н-к,1,0,0,-1,1,1,1,S"]
    cfg = pair(tmp_path, rows=rows)
    data = cfg.with_suffix(".dat").read_bytes()
    if rename == "cell21":
        renaming.find_and_fix_russian_chars_in_cfg(tmp_path, replacement_rules=notebook_rules())
    else:
        assert renaming.rename_one_signals(tmp_path, "н-к", "N") is None
    lines = cfg.read_text(encoding="utf8").splitlines()
    assert lines[1:4] == ["2,2A,0D", *(r.replace("н-к", "N") for r in rows)]
    assert cfg.with_suffix(".dat").read_bytes() == data
    for row in [ROW, *rows]:
        actual = replace_channel_name(row, "н-к", "N")
        expected = row.split(",")
        if expected[1] == "н-к":
            expected[1] = "N"
        assert actual.split(",") == expected
        assert replace_channel_name(actual, "н-к", "N") == actual


@pytest.mark.parametrize("bad", ["", "a,b", "a\nb", "a\rb"])
def test_invalid_target(bad):
    with pytest.raises(ValueError):
        replace_channel_name(ROW, "н-к", bad)


def test_cell15_map(tmp_path):
    rows = [ROW.replace("н-к", key) for key in "abcd"]
    cfg = pair(tmp_path, rows=rows)
    table = tmp_path / "names.csv"
    table.write_text("Key;universal_code\na | phase:N;I | phase:A\nb | phase:N;I | phase:A\n"
                     "c | phase:N;?\nd | phase:N;-\n", encoding="utf8")
    with pytest.raises(KeyError, match="Key"):
        renaming.rename_analog_signals(tmp_path, table)
    renaming.rename_analog_signals(tmp_path, table, delimiter=";")
    lines = cfg.read_text(encoding="utf8").splitlines()
    assert [r.split(",")[1:3] for r in lines[2:4]] == [["I | phase:A", "A"]] * 2
    assert lines[4:6] == rows[2:]


def test_cells27_28(tmp_path):
    old, new, out = (tmp_path / f"{i}.csv" for i in range(3))
    for path, value in [(old, "A,2"), (new, "B,3")]:
        path.write_text("Key,universal_code,Value\nx," + value + "\n", encoding="utf8")
    for expected in (5, 8):
        renaming.combining_databases_of_unique_codes(old, new, out)
        assert out.read_text(encoding="utf8").splitlines()[1] == f"x,A,{expected}"
        old, out = out, old
    (tmp_path / "other.json").write_text('{"unrelated": 1}', encoding="utf8")
    processing.combining_json_hash_table(tmp_path)
    assert json.loads((tmp_path / "combine_hash_table.json").read_text()) == {"unrelated": 1}


def test_missing_input(tmp_path):
    missing = str(tmp_path / "missing.cfg")
    assert processing.extract_frequencies(missing) == (0, 0)
    assert ReadComtrade().read_comtrade(missing) == (None, None)


def test_clean_import(tmp_path):
    code = """
import sys
sys.path.insert(0, sys.argv[1])
import preprocessing_comtrade
from osc_tools.io.comtrade_parser import ComtradeParser
from osc_tools.data_management.channel_names import replace_channel_name
assert replace_channel_name('1,X,,C,0', 'X', 'Y') == '1,Y,,C,0'
assert sys.argv[2] not in sys.path
"""
    subprocess.run([sys.executable, "-E", "-P", "-B", "-c", code, str(ROOT), str(ROOT / "osc_tools")],
                   cwd=tmp_path, check=True)
    assert not list(tmp_path.iterdir())
