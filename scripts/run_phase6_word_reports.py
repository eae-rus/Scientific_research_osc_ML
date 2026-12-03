"""Разбор справок и отчётов Word и PDF из годового архива фазы 6."""

from pathlib import Path
import os
import sys

PROJECT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT))

from osc_tools.corpus.word_reports import run_word_reports  # noqa: E402


EXAMPLE_ROOT = PROJECT / "Вордовские файлы, примеры"
SOURCE_ROOT = EXAMPLE_ROOT
YEARS = ()  # Например ("2025",). Пустой кортеж означает все годы.
OUTPUT_ROOT = PROJECT / "private/phase6/word_reports"

INDUSTRY_PROJECT = PROJECT.parent / "ml_industry_project_private"
VENV_PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
INDUSTRY_PYTHON = INDUSTRY_PROJECT / VENV_PYTHON
RUN_QWEN = False
REVIEW_LIMIT = 4
REPORT_DECISIONS = {}  # Относительный путь с разделителем / и значение "report" или "other".


if __name__ == "__main__":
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
