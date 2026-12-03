"""Разбор справок и отчётов Word и PDF из годового архива фазы 6."""

import argparse
import json
import os
from pathlib import Path
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from osc_tools.corpus.word_reports import (  # noqa: E402
    add_case_summary, corpus_output, print_case_summary, run_word_reports,
)


EXAMPLE_ROOT = PROJECT / "Вордовские файлы, примеры"
# SOURCE_ROOT = EXAMPLE_ROOT
SOURCE_ROOT = SOURCE_ROOT = Path(r"D:\DataSet\_ALL_OSC_110+kV v2\110_")
# YEARS = ()  # Например ("2025",). Пустой кортеж означает все годы.
YEARS = ("2007", "2019")  # Например ("2025",). Пустой кортеж означает все годы.
OUTPUT_ROOT = PROJECT / "private/phase6/word_reports"

INDUSTRY_PROJECT = PROJECT.parent / "ml_industry_project_private"
VENV_PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
INDUSTRY_PYTHON = INDUSTRY_PROJECT / VENV_PYTHON
RUN_QWEN = False
REVIEW_LIMIT = 10
REPORT_DECISIONS = {}  # Относительный путь с разделителем / и значение "report" или "other".


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--summary", nargs="?", const="", metavar="INVENTORY_JSON",
                     help="Показать сводку из готового реестра без повторного обхода.")
    args = cli.parse_args()
    if args.summary is not None:
        inventory_path = Path(args.summary) if args.summary else corpus_output(SOURCE_ROOT, OUTPUT_ROOT) / "inventory.json"
        if not inventory_path.is_file():
            cli.error(f"Реестр ещё не сохранён: {inventory_path}")
        inventory = json.loads(inventory_path.read_text(encoding="utf-8-sig"))
        if args.summary == "" and set(inventory.get("years", [])) != set(YEARS):
            print(f"В реестре сохранены годы {inventory.get('years') or 'все'}, "
                  f"текущая настройка YEARS — {YEARS or 'все'}.")
        print(f"Реестр {inventory_path}")
        print_case_summary(add_case_summary(inventory))
        raise SystemExit(0)

    seed = (
        PROJECT / "docs/phase_discription/phase_6/case_registry.json"
        if SOURCE_ROOT.resolve() == EXAMPLE_ROOT.resolve()
        else None
    )
    run_word_reports(
        SOURCE_ROOT, OUTPUT_ROOT, years=YEARS, seed_registry=seed, overrides=REPORT_DECISIONS,
        run_qwen=RUN_QWEN, industry_project=INDUSTRY_PROJECT,
        industry_python=INDUSTRY_PYTHON, review_limit=REVIEW_LIMIT,
    )
