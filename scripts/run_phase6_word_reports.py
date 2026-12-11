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
from osc_tools.corpus.word_report_log import report_statistics  # noqa: E402


EXAMPLE_ROOT = PROJECT / "Вордовские файлы, примеры"
# SOURCE_ROOT = EXAMPLE_ROOT
SOURCE_ROOT = SOURCE_ROOT = Path(r"D:\DataSet\_ALL_OSC_110+kV v2\110_")
YEARS = ()  # Например ("2025",). Пустой кортеж означает все годы.
# YEARS = ("2007", "2019")  # Например ("2007", "2019"). Пустой кортеж означает все годы.
OUTPUT_ROOT = PROJECT / "private/phase6/word_reports"

INDUSTRY_PROJECT = PROJECT.parent / "ml_industry_project_private"
VENV_PYTHON = ".venv/Scripts/python.exe" if os.name == "nt" else ".venv/bin/python"
INDUSTRY_PYTHON = INDUSTRY_PROJECT / VENV_PYTHON
RUN_QWEN = True
RESUME_FROM_INVENTORY = True  # F5: продолжить по сохранённому реестру. False — заново обойти архив.
REVIEW_LIMIT = None  # Новые уточнения роли за запуск. None — без лимита, 0 — только разбор отчётов.
REPORT_LIMIT = None  # Например 30 новых разборов за запуск. None означает без лимита.
REPORT_DECISIONS = {}  # Относительный путь с разделителем / и значение "report" или "other".


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--summary", nargs="?", const="", metavar="INVENTORY_JSON",
                     help="Показать сводку из готового реестра без повторного обхода.")
    mode.add_argument("--resume", action="store_true", help="Продолжить разбор по сохранённому реестру.")
    mode.add_argument("--stop", action="store_true", help="Попросить прогон остановиться после текущего документа.")
    mode.add_argument("--stats", nargs="?", const="", metavar="CORPUS_DIRECTORY",
                      help="Вывести статистику запусков в JSON без вызова Qwen.")
    args = cli.parse_args()
    output = corpus_output(SOURCE_ROOT, OUTPUT_ROOT)
    if args.stats is not None:
        if args.stats:
            output = Path(args.stats)
        if not (output / "inventory.json").is_file() and not (output / "runs").is_dir():
            cli.error(f"Реестр и каталог прогонов не найдены в {output}.")
        print(json.dumps(report_statistics(output, INDUSTRY_PROJECT, INDUSTRY_PYTHON), ensure_ascii=False, indent=2))
        raise SystemExit(0)
    if args.stop:
        if not output.is_dir():
            cli.error(f"Каталог прогона ещё не создан: {output}")
        (output / "STOP").touch()
        print(f"Запрошена остановка между документами. Каталог {output}")
        raise SystemExit(0)
    if args.summary is not None:
        inventory_path = Path(args.summary) if args.summary else output / "inventory.json"
        if not inventory_path.is_file():
            cli.error(f"Реестр ещё не сохранён: {inventory_path}")
        inventory = json.loads(inventory_path.read_text(encoding="utf-8-sig"))
        if args.summary == "" and set(inventory.get("years", [])) != set(YEARS):
            print(f"В реестре сохранены годы {inventory.get('years') or 'все'}, "
                  f"текущая настройка YEARS — {YEARS or 'все'}.")
        print(f"Реестр {inventory_path}")
        print_case_summary(add_case_summary(inventory))
        raise SystemExit(0)
    resume_inventory = args.resume or RESUME_FROM_INVENTORY
    if resume_inventory:
        if not RUN_QWEN:
            cli.error("Для продолжения разбора установи RUN_QWEN = True.")

    seed = (
        PROJECT / "docs/phase_discription/phase_6/case_registry.json"
        if SOURCE_ROOT.resolve() == EXAMPLE_ROOT.resolve()
        else None
    )
    run_word_reports(
        SOURCE_ROOT, OUTPUT_ROOT, years=YEARS, seed_registry=seed, overrides=REPORT_DECISIONS,
        run_qwen=RUN_QWEN, industry_project=INDUSTRY_PROJECT,
        industry_python=INDUSTRY_PYTHON, review_limit=REVIEW_LIMIT,
        report_limit=REPORT_LIMIT, resume_inventory=resume_inventory,
    )
