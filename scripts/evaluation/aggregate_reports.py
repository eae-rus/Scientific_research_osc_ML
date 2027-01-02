"""
Агрегация отчётов экспериментов.

Тонкий оркестратор: вся логика вынесена в подмодули ``_core/``.
Этот файл содержит только:
- реэкспорт публичных символов (обратная совместимость),
- функцию ``aggregate_reports()`` (основной цикл),
- ``run_physics_baseline_if_enabled()``,
- CLI-блок ``__main__``.
"""
import json
from functools import cache
import pandas as pd
from pathlib import Path
import argparse
from typing import List, Dict, Any, Optional, Tuple
import sys
import matplotlib.pyplot as plt
import seaborn as sns
import torch
import torch.nn as nn
from torch.utils.data import DataLoader
import time
import numpy as np
from sklearn.metrics import accuracy_score, f1_score, balanced_accuracy_score, roc_auc_score, confusion_matrix
from tqdm import tqdm
import re
import logging

# Добавляем корень проекта в путь импорта
ROOT_DIR_PROJECT = Path(__file__).parent.parent.parent
sys.path.append(str(ROOT_DIR_PROJECT))

# ============================================================
# Реэкспорт из _core для обратной совместимости
# ============================================================
from scripts.evaluation._core.constants import (
    ENGINEERING_CLASS_MAP,
    ENGINEERING_CLASS_MAP_OZZ,
    OZZ_MULTILABEL_TRUE_COLS,
    OZZ_MULTILABEL_PRED_COLS,
    OZZ_MULTILABEL_ALL_COLS,
    get_engineering_class_map,
    PLOT_SWITCHES_DEFAULT,
    ENGINEERING_PLOTS_SUBDIR_DEFAULT,
    MAX_MODELS_FOR_COMBINED_DEFAULT,
    PREDICTION_FILE_PATTERNS,
    FULL_EVAL_SPLIT_DEFAULT,
)

from osc_tools.data_management.dataset_manager import DatasetManager
from osc_tools.data_management.feature_cache import digest
from osc_tools.data_management.label_coverage import SUBTYPE_POLICY
from scripts.evaluation._core.cache_and_data import (
    evaluation_inputs,
    subtype_summary,
    load_existing_summary,
    needs_full_eval_recalc,
    needs_benchmark_recalc,
    get_existing_row,
    load_metrics,
    load_history_as_metrics,
    load_config,
)

from scripts.evaluation._core.config_resolvers import (
    parse_experiment_info,
    extract_base_exp_id,
    _coerce_per_class_f1_values,
)

from scripts.evaluation._core.model_utils import (
    _create_model_from_config,
    _normalize_state_dict_keys,
    _load_state_dict_safe,
    _get_eval_batch_size,
    benchmark_model_cpu,
    set_eval_logger,
    get_eval_logger,
)

from scripts.evaluation._core.predictions import (
    _is_multilabel_pred_df,
    _ensure_multilabel_ozz,
    _normalize_prediction_columns,
    _load_prediction_file_safe,
    load_best_final_predictions,
    _compute_f1_for_pred_df,
    select_best_final_by_test_f1,
    add_best_final_selection_columns,
    _save_predictions_csv,
)

from scripts.evaluation._core.full_evaluation import (
    _test_data_cache,
    _get_test_data_cached,
    _evaluate_with_batch_fallback,
    _evaluate_hierarchical_with_batch_fallback,
    evaluate_model_full,
    EvaluationInputError,
    evaluate_full_test_dataset,
)

from scripts.evaluation._core.engineering_stats import (
    build_engineering_stats,
    build_engineering_stats_multilabel,
    choose_selected_predictions_per_experiment,
    collapse_selected_to_model_level,
)

from scripts.evaluation._core.engineering_plots import (
    plot_engineering_bidirectional_bars,
    build_error_severity_matrix,
    plot_custom_confusion_matrix,
    plot_multilabel_confusion_matrices,
    plot_engineering_bars_combined,
    generate_engineering_plot_pack,
)

from scripts.evaluation._core.report_visualizer import (
    plot_learning_curves,
    plot_comparison,
    combine_training_histories,
    ReportVisualizer,
)

# Импорт расширенного визуализатора
try:
    from scripts.visualization.advanced_plots import AdvancedVisualizer
    ADVANCED_VIZ_AVAILABLE = True
except ImportError:
    ADVANCED_VIZ_AVAILABLE = False
    print("[Warning] advanced_plots.py не найден - расширенная визуализация недоступна")

# Глобальный логгер (обёрнут через set_eval_logger / get_eval_logger в _core.model_utils)
_eval_logger: Optional[logging.Logger] = None

def aggregate_by_fold_seed(df: pd.DataFrame) -> Optional[pd.DataFrame]:
    """
    Агрегирует результаты по fold/seed: вычисляет mean ± std для числовых метрик.
    
    Группировка по: Model, Complexity, Features, Sampling, TargetLevel, ExpID.
    Возвращает None если в данных нет fold/seed информации.
    """
    if 'Fold' not in df.columns or 'SeedIdx' not in df.columns:
        return None
    
    # Фильтруем только строки с fold/seed (Фаза 2.7+)
    has_fold = df['Fold'].notna()
    if not has_fold.any():
        return None
    
    fold_df = df[has_fold].copy()
    
    # Колонки для группировки (идентифицируют конфигурацию эксперимента)
    group_cols = ['ExpID', 'Model', 'Complexity', 'Features', 'Sampling', 'TargetLevel']
    group_cols.extend(["Full Subtype Policy", "Full Eval Split"])
    group_cols = [c for c in group_cols if c in fold_df.columns]
    
    # Числовые метрики для агрегации
    metric_cols = ['Val F1', 'Val Loss', 'Val Acc', 'Params', 'Epochs']
    # Добавляем full_eval метрики если они есть (исключаем строковые колонки)
    metric_cols.extend(
        col for col in fold_df.select_dtypes(include="number")
        if col not in group_cols and (col.startswith(("Full ", "Class_")) or col == "CPU Inf (ms)")
    )
    metric_cols = [c for c in metric_cols if c in fold_df.columns]

    grouped = fold_df.groupby(group_cols, dropna=False)[metric_cols].agg(['mean', 'std', 'count'])
    
    # Расплющиваем мультииндексные колонки
    result_rows = []
    for group_key, row in grouped.iterrows():
        if not isinstance(group_key, tuple):
            group_key = (group_key,)
        result = dict(zip(group_cols, group_key))
        
        for col in metric_cols:
            mean_val = row.get((col, 'mean'), None)
            std_val = row.get((col, 'std'), None)
            count_val = row.get((col, 'count'), None)
            
            if mean_val is not None and not pd.isna(mean_val):
                result[col] = round(float(mean_val), 4)
                if std_val is not None and not pd.isna(std_val):
                    result[f'{col} std'] = round(float(std_val), 4)
            if col == metric_cols[0] and count_val is not None:
                result['N_runs'] = int(count_val)
        
        result_rows.append(result)
    
    if not result_rows:
        return None
    
    agg_result = pd.DataFrame(result_rows)
    
    # Сортировка
    sort_col = 'Val F1'
    if 'Full Best F1' in agg_result.columns:
        sort_col = 'Full Best F1'
    if sort_col in agg_result.columns:
        agg_result = agg_result.sort_values(sort_col, ascending=False)
    
    return agg_result


def _save_csv_with_retry(df: pd.DataFrame, path: Path, max_retries: int = 3, wait_sec: float = 2.0):
    """Сохраняет DataFrame в CSV с повторными попытками при PermissionError (файл занят)."""
    for attempt in range(max_retries):
        try:
            df.to_csv(path, index=False)
            return
        except PermissionError:
            if attempt < max_retries - 1:
                print(f"[!] Файл занят: {path}")
                print(f"    Закройте его (Excel/VS Code) — повтор через {wait_sec} сек (попытка {attempt + 2}/{max_retries})...")
                time.sleep(wait_sec)
            else:
                # Последняя попытка — сохраняем рядом с суффиксом
                fallback = path.with_suffix('.new.csv')
                df.to_csv(fallback, index=False)
                print(f"[!] Не удалось записать {path} (файл заблокирован).")
                print(f"    Отчёт сохранён как: {fallback}")
                print(f"    Переименуйте вручную после закрытия файла.")


def _class_metric_columns(df: pd.DataFrame, suffix: str) -> List[str]:
    pattern = re.compile(rf'^Class_\d+_{re.escape(suffix)}$')
    cols = [c for c in df.columns if pattern.match(str(c))]
    return sorted(cols, key=lambda c: int(str(c).split('_')[1]))


def _selected_model_rows(
    selected_by_model: Dict[str, Dict[str, Any]],
    selection_df: pd.DataFrame,
    summary_df: pd.DataFrame,
    exp_dirs_by_name: Dict[str, Path],
) -> pd.DataFrame:
    rows: List[Dict[str, Any]] = []
    if not selected_by_model:
        return pd.DataFrame(rows)

    selection_by_exp = {}
    if selection_df is not None and not selection_df.empty and 'Experiment' in selection_df.columns:
        selection_by_exp = selection_df.set_index('Experiment').to_dict(orient='index')

    summary_by_exp = {}
    if summary_df is not None and not summary_df.empty and 'Experiment' in summary_df.columns:
        summary_by_exp = summary_df.drop_duplicates('Experiment').set_index('Experiment').to_dict(orient='index')

    for model_name, model_info in selected_by_model.items():
        exp_name = str(model_info.get('experiment', ''))
        summary_row = summary_by_exp.get(exp_name, {})
        selection_row = selection_by_exp.get(exp_name, {})
        rows.append({
            'Model': model_name,
            'Experiment': exp_name,
            'SourceDir': str(exp_dirs_by_name.get(exp_name, '')),
            'Complexity': summary_row.get('Complexity', ''),
            'Features': summary_row.get('Features', ''),
            'Sampling': summary_row.get('Sampling', ''),
            'TargetLevel': model_info.get('target_level', summary_row.get('TargetLevel', 'base')),
            'Selected Weights': selection_row.get('Selected Weights', summary_row.get('Selected Weights', '')),
            'Selected Test F1': selection_row.get('Selected Test F1', summary_row.get('Selected Test F1', np.nan)),
            'Full Best F1': summary_row.get('Full Best F1', np.nan),
            'Full Final F1': summary_row.get('Full Final F1', np.nan),
            'Params': summary_row.get('Params', np.nan),
            'CPU Inf (ms)': summary_row.get('CPU Inf (ms)', np.nan),
        })
    return pd.DataFrame(rows)


def export_article_plot_data(
    out_path: Path,
    summary_df: pd.DataFrame,
    prediction_selection_df: pd.DataFrame,
    selected_by_model: Dict[str, Dict[str, Any]],
    exp_dirs_by_name: Dict[str, Path],
    full_eval_split: str,
) -> None:
    """Сохраняет табличные данные для ручного построения журнальных графиков."""
    if out_path is None:
        return

    article_dir = out_path / 'article_plot_data'
    article_dir.mkdir(parents=True, exist_ok=True)

    class_f1_cols = _class_metric_columns(summary_df, 'F1')
    class_roc_cols = _class_metric_columns(summary_df, 'ROC-AUC')

    selected_rows = _selected_model_rows(
        selected_by_model=selected_by_model,
        selection_df=prediction_selection_df,
        summary_df=summary_df,
        exp_dirs_by_name=exp_dirs_by_name,
    )
    if not selected_rows.empty:
        selected_rows.to_csv(article_dir / 'selected_models_manifest.csv', index=False)

        selected_exps = selected_rows['Experiment'].dropna().astype(str).tolist()
        selected_metrics = summary_df[summary_df['Experiment'].astype(str).isin(selected_exps)].copy()
        order_map = {exp: idx for idx, exp in enumerate(selected_exps)}
        selected_metrics['_article_order'] = selected_metrics['Experiment'].astype(str).map(order_map)
        selected_metrics = selected_metrics.sort_values('_article_order').drop(columns=['_article_order'])
        selected_metrics.to_csv(article_dir / 'selected_models_metrics.csv', index=False)

        radar_cols = ['Model', 'Experiment', 'Complexity', 'Features', 'Sampling', 'TargetLevel']
        radar_cols += [c for c in class_f1_cols if c in selected_metrics.columns]
        if class_f1_cols:
            selected_metrics[radar_cols].to_csv(article_dir / 'radar_selected_models_class_f1.csv', index=False)

    if class_f1_cols:
        grouped = summary_df.groupby('Model', dropna=False)[class_f1_cols].mean().reset_index()
        grouped.to_csv(article_dir / 'radar_model_type_mean_class_f1.csv', index=False)

    if class_roc_cols:
        grouped_roc = summary_df.groupby('Model', dropna=False)[class_roc_cols].mean().reset_index()
        grouped_roc.to_csv(article_dir / 'radar_model_type_mean_class_roc_auc.csv', index=False)

    if selected_by_model:
        stats_rows: List[Dict[str, Any]] = []
        for model_name, model_info in selected_by_model.items():
            pred_df = model_info['pred_df']
            target_level = model_info.get('target_level', 'base')
            class_map = get_engineering_class_map(target_level)
            if _is_multilabel_pred_df(pred_df):
                stats_df = build_engineering_stats_multilabel(pred_df, class_map)
            else:
                stats_df = build_engineering_stats(
                    pred_df['y_true'].to_numpy(),
                    pred_df['y_pred'].to_numpy(),
                    class_map
                )
            exp_name = str(model_info.get('experiment', ''))
            for _, row in stats_df.iterrows():
                gt = float(row.get('gt', 0) or 0)
                tp = float(row.get('tp', 0) or 0)
                errors = float(row.get('errors', 0) or 0)
                stats_rows.append({
                    'Model': model_name,
                    'Experiment': exp_name,
                    'TargetLevel': target_level,
                    'class_id': row.get('class_id'),
                    'class_name': row.get('class_name'),
                    'tp': int(row.get('tp', 0)),
                    'fp': int(row.get('fp', 0)),
                    'fn': int(row.get('fn', 0)),
                    'errors': int(row.get('errors', 0)),
                    'gt': int(row.get('gt', 0)),
                    'tp_pct_of_gt': (tp / gt * 100.0) if gt > 0 else np.nan,
                    'errors_pct_of_gt': (errors / gt * 100.0) if gt > 0 else np.nan,
                })
        if stats_rows:
            pd.DataFrame(stats_rows).to_csv(article_dir / 'engineering_stats_selected_models.csv', index=False)

    if prediction_selection_df is not None and not prediction_selection_df.empty:
        prediction_selection_df.to_csv(article_dir / 'best_final_selection_all_experiments.csv', index=False)

    readme = article_dir / 'README.md'
    readme.write_text(
        "\n".join([
            "# Данные для журнальных графиков",
            "",
            f"Сформировано `scripts/evaluation/aggregate_reports.py`, split полной оценки: `{full_eval_split}`.",
            "",
            "## Основные файлы",
            "",
            "- `selected_models_manifest.csv` - какие эксперименты выбраны как представители типов моделей.",
            "- `selected_models_metrics.csv` - строки `summary_report.csv` для выбранных представителей.",
            "- `radar_selected_models_class_f1.csv` - F1 по классам для радара выбранных моделей.",
            "- `radar_model_type_mean_class_f1.csv` - средний F1 по классам внутри типа модели.",
            "- `engineering_stats_selected_models.csv` - TP/FP/FN/errors/GT и проценты от GT для инженерных столбцов.",
            "- `best_final_selection_all_experiments.csv` - выбор Best/Final по сохранённым CSV предсказаний.",
            "",
            "## Важное",
            "",
            "Если перед запуском отчёта в `ROOT_DIR` оставлены только нужные версии моделей,",
            "то `selected_models_manifest.csv` фиксирует именно эти версии. Это удобно для статей:",
            "оформительские скрипты могут читать CSV из этой папки и не искать исходные эксперименты.",
            "",
            "Для рисунков статьи 1 сейчас нужны: Парето из `summary_report.csv`/`summary_aggregated.csv`,",
            "радар из `radar_selected_models_class_f1.csv` или `radar_model_type_mean_class_f1.csv`,",
            "инженерные столбцы из `engineering_stats_selected_models.csv`.",
        ]),
        encoding='utf-8'
    )
    print(f"Данные для журнальных графиков сохранены: {article_dir}")


def aggregate_reports(
    root_dir: str, 
    output_dir: str = None, 
    plot: bool = False, 
    benchmark: bool = False, 
    full_eval: bool = False, 
    data_dir: str = None, 
    lang: str = 'ru',
    advanced_plots: bool = False,
    plot_switches: Optional[Dict[str, bool]] = None,
    engineering_subdir: str = ENGINEERING_PLOTS_SUBDIR_DEFAULT,
    max_models_for_combined: int = MAX_MODELS_FOR_COMBINED_DEFAULT,
    extra_experiment_roots: Optional[List[str]] = None,
    full_eval_split: str = FULL_EVAL_SPLIT_DEFAULT,
):
    """
    Агрегирует отчеты обучения из всех поддиректорий.
    
    Args:
        root_dir: Корневая директория, содержащая папки экспериментов.
        output_dir: Опциональный путь к папке для сохранения всех отчетов и графиков.
        plot: Генерировать ли графики обучения для каждого эксперимента.
        benchmark: Выполнять ли глубокий бенчмарк на CPU.
        full_eval: Выполнять ли полную оценку на тестовом датасете (GPU, все точки).
        data_dir: Путь к директории с датасетами (для full_eval).
        lang: Язык графиков ('ru' или 'en').
        advanced_plots: Генерировать ли расширенные графики (Парето, heatmaps и др.).
        plot_switches: Словарь включения/выключения инженерных графиков.
        engineering_subdir: Подпапка в report для инженерных графиков.
        max_models_for_combined: Порог количества моделей для единого общего графика.
        full_eval_split: На каком split выполнять full_eval ('test' или 'train').
    """
    root_path = Path(root_dir)
    full_eval_split = str(full_eval_split or FULL_EVAL_SPLIT_DEFAULT).strip().lower()
    if full_eval_split not in ('test', 'train'):
        raise ValueError(f"Неподдерживаемый full_eval_split: {full_eval_split}. Ожидается 'test' или 'train'.")

    experiments = []
    all_histories = {}
    effective_plot_switches = PLOT_SWITCHES_DEFAULT.copy()
    if plot_switches:
        effective_plot_switches.update(plot_switches)

    # Здесь храним найденные предсказания для выбора Best/Final по тесту.
    exp_predictions: Dict[str, Dict[str, Optional[pd.DataFrame]]] = {}
    
    # --- Подготовка путей вывода ---
    if output_dir:
        out_path = Path(output_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        figures_path = out_path / "figures"
        csv_path = out_path / "summary_report.csv"
        history_path = out_path / "combined_metrics_history.txt"
        error_log_path = out_path / "processing_errors.log"
        eval_log_path = out_path / "eval_log.txt"
        for p in (error_log_path, eval_log_path):
            if p.exists():
                try:
                    p.unlink()
                except PermissionError:
                    print(f"[!] Не удалось очистить {p} (файл занят). Продолжаем без очистки.")
    else:
        out_path = None
        figures_path = root_path / "figures"
        csv_path = None
        history_path = None
        error_log_path = None
        eval_log_path = None

    # Инициализация логгера для оценки
    global _eval_logger
    if eval_log_path:
        _eval_logger = logging.getLogger('eval_logger')
        _eval_logger.setLevel(logging.DEBUG)
        _eval_logger.handlers.clear()
        fh = logging.FileHandler(eval_log_path, encoding='utf-8')
        fh.setLevel(logging.DEBUG)
        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        fh.setFormatter(formatter)
        _eval_logger.addHandler(fh)
        print(f"[Log] Оценка будет логироваться в: {eval_log_path}")
    else:
        _eval_logger = None
    set_eval_logger(_eval_logger)

    # Путь к датасетам по умолчанию
    if data_dir is None:
        data_dir = str(ROOT_DIR_PROJECT / 'data' / 'ml_datasets')

    # Загружаем существующий отчёт для пропуска уже посчитанных моделей
    existing_df = load_existing_summary(csv_path) if csv_path else None
    source_coverage = None

    @cache
    def verified_inputs(
        norm_path: str | None, with_coverage: bool, sources: tuple[tuple[str, str], ...]
    ) -> dict:
        # One verification per shared dataset and normalization within this report.
        manager = DatasetManager(data_dir, norm_coef_path=norm_path, voltage_sources=dict(sources))
        with manager.open_precomputed(full_eval_split, harmonics=9, h1_only=False) as (path, sha, _):
            result = {"features": sha, "manifest": digest(path.with_name(path.name + ".manifest.json"))}
        if with_coverage:
            other = manager.TRAIN_CSV if full_eval_split == "test" else manager.TEST_CSV
            source = manager.data_dir / other
            result["other_split"] = digest(source) if source.is_file() else None
        return result
    
    # Счётчики для статистики пропусков
    skip_stats = {
        'full_eval_skipped': 0, 'full_eval_recalc': 0,
        'benchmark_skipped': 0, 'benchmark_recalc': 0,
        'plots_skipped': 0, 'plots_generated': 0,
    }

    # --- Сбор корневых директорий ---
    all_roots: List[Path] = [root_path]
    if extra_experiment_roots:
        for extra_root in extra_experiment_roots:
            if not extra_root:
                continue
            extra_path = Path(extra_root)
            if extra_path.exists():
                all_roots.append(extra_path)
            else:
                print(f"[!] Дополнительная директория не найдена и будет пропущена: {extra_path}")
    all_roots = list(dict.fromkeys(all_roots))
    roots_str = ", ".join(str(p) for p in all_roots)
    print(f"Сканирование: {roots_str} (Язык: {lang}, full_eval_split: {full_eval_split})...")
    
    # Собираем все эксперименты
    all_exp_dirs_set = set()
    for scan_root in all_roots:
        for metrics_file in scan_root.rglob("metrics.jsonl"):
            all_exp_dirs_set.add(metrics_file.parent)
        for history_file in scan_root.rglob("history.json"):
            if (history_file.parent / "config.json").exists():
                all_exp_dirs_set.add(history_file.parent)
    all_exp_dirs = sorted(all_exp_dirs_set)
    exp_dirs_by_name = {p.name: p for p in all_exp_dirs}
    print(f"Найдено {len(all_exp_dirs)} экспериментов")

    # --- Основной цикл по экспериментам ---
    for exp_idx, exp_dir in enumerate(tqdm(all_exp_dirs, desc="Сбор логов")):
        try:
            metrics_file = exp_dir / "metrics.jsonl"
            history_file = exp_dir / "history.json"
            config_file = exp_dir / "config.json"
            
            metrics = load_metrics(metrics_file)
            if not metrics:
                metrics = load_history_as_metrics(history_file)
            config = load_config(config_file) if config_file.exists() else {}

            
            if not metrics:
                continue
                
            all_histories[exp_dir.name] = metrics
            info = parse_experiment_info(exp_dir.name)
            existing_row = get_existing_row(existing_df, exp_dir.name)

            current_target_level = info.get("target_level", "base")

            # Генерация графиков (пропускаем если файл уже существует)
            if plot:
                plot_path = exp_dir / "learning_curves.png"
                if plot_path.exists():
                    skip_stats['plots_skipped'] += 1
                else:
                    plot_learning_curves(metrics, plot_path)
                    skip_stats['plots_generated'] += 1

            # Лучшая эпоха (min val_loss)
            if any('val_loss' in m for m in metrics):
                best_epoch = min(metrics, key=lambda x: x.get('val_loss', 999.0))
            else:
                best_epoch = metrics[-1]

            num_params = config.get('model_info', {}).get('num_params', best_epoch.get('num_params', 0))
            cpu_inf = best_epoch.get('cpu_inf_time_ms', 0.0)
            
            # Benchmark
            if benchmark:
                if needs_benchmark_recalc(existing_row):
                    cpu_inf = benchmark_model_cpu(exp_dir, config, iterations=1000)
                    skip_stats['benchmark_recalc'] += 1
                else:
                    cpu_inf = existing_row['CPU Inf (ms)']
                    skip_stats['benchmark_skipped'] += 1

            # Формируем данные (приоритет кэшированной строке)
            base_fields = {
                "ExpID": info["exp_id"], "Experiment": exp_dir.name,
                "Model": info["model_family"], "Complexity": info["complexity"],
                "Features": info["feature_mode"], "Sampling": info["sampling"],
                "TargetLevel": info["target_level"], "Balancing": info["balancing"],
                "Aug": info["is_aug"], "arch_type": info["arch_type"],
                "Fold": info.get("fold"), "SeedIdx": info.get("seed_idx"),
            }
            if existing_row is not None:
                for k in ("ExpID", "Model", "Complexity", "Features", "Sampling",
                          "TargetLevel", "Balancing", "Aug", "arch_type",
                          "Fold", "SeedIdx"):
                    base_fields[k] = existing_row.get(k, base_fields[k])

            exp_data = {
                **base_fields,
                "Val F1": best_epoch.get('val_f1', 0.0),
                "Val Loss": best_epoch.get('val_loss', 0.0),
                "Val Acc": best_epoch.get('val_acc', 0.0),
                "CPU Inf (ms)": cpu_inf,
                "Params": num_params,
                "Epochs": len(metrics),
                "Best Epoch": best_epoch.get('epoch'),
                "Path": exp_dir.name,
            }
            
            if 'data' in config:
                exp_data['Window'] = config['data'].get('window_size')
                exp_data['Batch'] = config['data'].get('batch_size')

            # Per-class F1 из history
            per_class_vals = _coerce_per_class_f1_values(best_epoch.get('val_f1_per_class', {}))
            for idx_cls, cls_f1 in enumerate(per_class_vals):
                exp_data[f'Class_{idx_cls}_F1'] = cls_f1

            # Полная оценка на тестовом датасете (GPU)
            if full_eval:
                data_options = config.get("data", {})
                level = str(data_options.get("target_level") or current_target_level).lower()
                exp_data["TargetLevel"] = level
                require_hier = level in ("full", "full_by_levels")
                subtype_policy = None
                if require_hier or level == "level2":
                    subtype_policy = "historical" if data_options.get("historical_precompute", False) else SUBTYPE_POLICY
                model_name_cfg = str(config.get('model', {}).get('name', ''))
                is_physics_baseline = (model_name_cfg == 'PhysicsBaseline')

                inputs = None
                historical = data_options.get("historical_precompute", False)
                if not is_physics_baseline and not historical:
                    try:
                        data = verified_inputs(
                            data_options.get("norm_coef_path"), subtype_policy == SUBTYPE_POLICY,
                            tuple(sorted((data_options.get("voltage_sources") or {}).items())),
                        )
                        inputs = evaluation_inputs(exp_dir, config, data)
                    except (OSError, ValueError, TypeError) as exc:
                        raise EvaluationInputError(f"Invalid {full_eval_split} inputs: {exc}") from exc
                    exp_data["Full Eval Inputs"] = inputs
                elif historical and existing_row is not None and pd.notna(existing_row.get("Full Eval Inputs")):
                    # Checked results cannot stand in for a historical replay.
                    existing_row = None

                if is_physics_baseline:
                    # Для формульной модели: чекпоинтов нет, метрики уже записаны
                    row_split = str(existing_row.get('Full Eval Split', 'test')).strip().lower() if existing_row is not None else ''
                    if existing_row is not None and row_split == full_eval_split:
                        for k in ('Full Best Acc', 'Full Best F1', 'Full Final Acc',
                                  'Full Final F1', 'Full Best ROC-AUC', 'Full Final ROC-AUC',
                                  'Full Eval Time (s)'):
                            exp_data[k] = existing_row.get(k, 0.0)
                        exp_data['Full Eval Samples'] = existing_row.get('Full Eval Samples', 0)
                        exp_data['Num Classes'] = existing_row.get(
                            'Num Classes',
                            config.get('model', {}).get('params', {}).get('num_classes', 0)
                        )
                    else:
                        exp_data['Full Best Acc'] = float(best_epoch.get('val_acc', 0.0))
                        exp_data['Full Best F1'] = float(best_epoch.get('val_f1', 0.0))
                        exp_data['Full Final Acc'] = float(best_epoch.get('val_acc', 0.0))
                        exp_data['Full Final F1'] = float(best_epoch.get('val_f1', 0.0))
                        exp_data['Full Best ROC-AUC'] = 0.0
                        exp_data['Full Final ROC-AUC'] = 0.0
                        exp_data['Full Eval Time (s)'] = 0.0
                        exp_data['Full Eval Samples'] = 0
                        exp_data['Num Classes'] = config.get('model', {}).get('params', {}).get('num_classes', 0)
                    exp_data['Full Eval Split'] = full_eval_split
                    skip_stats['full_eval_skipped'] += 1

                elif needs_full_eval_recalc(
                    existing_row, require_hierarchical=require_hier,
                    eval_split=full_eval_split, subtype_policy=subtype_policy, inputs=inputs,
                ):
                    full_metrics = evaluate_full_test_dataset(exp_dir, config, data_dir, eval_split=full_eval_split)
                    if subtype_policy:
                        exp_data["Full Subtype Policy"] = subtype_policy
                    exp_data['Full Best Acc'] = full_metrics['full_best_acc']
                    exp_data['Full Best F1'] = full_metrics['full_best_f1']
                    exp_data['Full Final Acc'] = full_metrics['full_final_acc']
                    exp_data['Full Final F1'] = full_metrics['full_final_f1']
                    exp_data['Full Best ROC-AUC'] = full_metrics.get('full_best_roc_auc', 0.0)
                    exp_data['Full Final ROC-AUC'] = full_metrics.get('full_final_roc_auc', 0.0)
                    exp_data['Full Eval Time (s)'] = full_metrics['full_eval_time_s']
                    exp_data['Full Eval Samples'] = full_metrics['full_eval_samples']
                    exp_data['Full Eval Split'] = full_eval_split
                    exp_data['Num Classes'] = full_metrics.get('num_classes', 0)
                    exp_data['Full Per Class F1 Count'] = full_metrics.get('full_per_class_f1_count', 0)
                    exp_data['Full Per Class Support Count'] = full_metrics.get('full_per_class_support_count', 0)

                    if require_hier:
                        for suffix in ('Best', 'Final'):
                            for metric in ('F1', 'Acc', 'Exact'):
                                key = f'Hier Base {metric} ({suffix})'
                                exp_data[key] = full_metrics.get(
                                    f'hier_base_{metric.lower()}_{suffix.lower()}', 0.0
                                )
                        for map_key in ('full_best_per_class_f1_map', 'full_final_per_class_f1_map',
                                        'full_best_per_class_support_map', 'full_final_per_class_support_map'):
                            prefix_map = {
                                'full_best_per_class_f1_map': 'Full F1 {} (Best)',
                                'full_final_per_class_f1_map': 'Full F1 {} (Final)',
                                'full_best_per_class_support_map': 'Full Support {} (Best)',
                                'full_final_per_class_support_map': 'Full Support {} (Final)',
                            }
                            for cls_name, val in full_metrics.get(map_key, {}).items():
                                exp_data[prefix_map[map_key].format(cls_name)] = val

                    if subtype_policy == SUBTYPE_POLICY:
                        if source_coverage is None:
                            manager = DatasetManager(data_dir)
                            if all((manager.data_dir / name).is_file() for name in (manager.TRAIN_CSV, manager.TEST_CSV)):
                                source_coverage = manager.split_coverage()
                        exp_data.update(subtype_summary(full_metrics, source_coverage))

                    # Per-class F1 для radar charts
                    for idx_cls, val in enumerate(full_metrics.get('full_best_per_class_f1', [])):
                        exp_data[f'Class_{idx_cls}_F1'] = val
                    for idx_cls, val in enumerate(full_metrics.get('full_best_per_class_roc_auc', [])):
                        exp_data[f'Class_{idx_cls}_ROC-AUC'] = val
                    
                    skip_stats['full_eval_recalc'] += 1

                else:
                    if subtype_policy:
                        exp_data["Full Subtype Policy"] = subtype_policy
                    if subtype_policy == SUBTYPE_POLICY:
                        for column in existing_row.index:
                            if column.endswith((" F1 Denominator", " FP", " Subtypes", " Subtype Coverage")):
                                exp_data[column] = existing_row[column]
                    # Используем существующие данные из кэша
                    for k in ('Full Best Acc', 'Full Best F1', 'Full Final Acc',
                              'Full Final F1', 'Full Best ROC-AUC', 'Full Final ROC-AUC',
                              'Full Eval Time (s)'):
                        exp_data[k] = existing_row.get(k, 0.0)
                    exp_data['Full Eval Samples'] = existing_row.get('Full Eval Samples', 0)
                    exp_data['Full Eval Split'] = full_eval_split
                    exp_data['Num Classes'] = existing_row.get('Num Classes', 0)
                    exp_data['Full Per Class F1 Count'] = existing_row.get('Full Per Class F1 Count', 0)
                    exp_data['Full Per Class Support Count'] = existing_row.get('Full Per Class Support Count', 0)

                    if require_hier:
                        for suffix in ('Best', 'Final'):
                            for metric in ('F1', 'Acc', 'Exact'):
                                key = f'Hier Base {metric} ({suffix})'
                                exp_data[key] = existing_row.get(key, 0.0)
                        for col_name in existing_row.index:
                            if col_name.startswith('Full F1 ') or col_name.startswith('Full Support '):
                                exp_data[col_name] = existing_row.get(col_name, 0)
                    
                    for col_name in existing_row.index:
                        if re.match(r'^Class_\d+_F1$', str(col_name)) or re.match(r'^Class_\d+_ROC-AUC$', str(col_name)):
                            exp_data[col_name] = existing_row.get(col_name, None)
                    
                    skip_stats['full_eval_skipped'] += 1

            experiments.append(exp_data)
        except EvaluationInputError:
            raise
            
        except Exception as e:
            error_msg = f"Ошибка при обработке опыта {exp_dir.name}: {str(e)}"
            print(f"\n[!] {error_msg}")
            if output_dir:
                try:
                    error_log = Path(output_dir) / "processing_errors.log"
                    with open(error_log, 'a', encoding='utf-8') as f:
                        f.write(f"=== {exp_dir.name} ===\n{error_msg}\n")
                        import traceback
                        f.write(traceback.format_exc())
                        f.write("-" * 50 + "\n\n")
                except Exception:
                    pass
            continue
    
    if not experiments:
        print("Эксперименты не найдены.")
        return

    df = pd.DataFrame(experiments)
    # Missing subtype scores, including an empty denominator, must survive CSV export.
    fill = {c: 0 for c in df if c not in ("Fold", "SeedIdx") and not c.startswith(("Full ", "Class_"))}
    df = df.fillna(fill)
    df = add_best_final_selection_columns(df)

    # New subtype runs already have verified scores. The single-class engineering
    # plots cannot represent simultaneous ML outputs. Read other CSVs once.
    protected = set()
    if "Full Subtype Policy" in df:
        protected = set(df.loc[df["Full Subtype Policy"] == SUBTYPE_POLICY, "Experiment"])
    for exp_dir in all_exp_dirs:
        if exp_dir.name not in protected:
            exp_predictions[exp_dir.name] = load_best_final_predictions(
                exp_dir, eval_split=full_eval_split
            )
    prediction_selection_df, selected_by_experiment = choose_selected_predictions_per_experiment(exp_predictions)
    # The engineering plots use one class per example, except the separate OZZ profile.
    for name, selected in list(selected_by_experiment.items()):
        if any(c.startswith("y_true_ML_") for c in selected):
            protected.add(name)
            del selected_by_experiment[name]
    if not prediction_selection_df.empty:
        df = df.merge(prediction_selection_df, how='left', on='Experiment', suffixes=('', '_pred'))
        if 'Selected Weights_pred' in df.columns:
            df['Selected Weights'] = df['Selected Weights_pred'].where(
                df['Selected Weights_pred'].notna(), df.get('Selected Weights', 'N/A'))
            df = df.drop(columns=['Selected Weights_pred'])
        if 'Selected Test F1_pred' in df.columns:
            df['Selected Test F1'] = df['Selected Test F1_pred'].where(
                df['Selected Test F1_pred'].notna(), df.get('Selected Test F1', np.nan))
            df = df.drop(columns=['Selected Test F1_pred'])

    selected_by_model: Dict[str, Dict[str, Any]] = {}

    # Генерация инженерных графиков
    if out_path and selected_by_experiment:
        selected_by_model = collapse_selected_to_model_level(
            selected_by_experiment=selected_by_experiment,
            selection_df=prediction_selection_df,
            summary_df=df,
        )
        if selected_by_model:
            eng_dir = out_path / engineering_subdir
            print(f"\n=== Генерация инженерных графиков ({len(selected_by_model)} моделей) -> {eng_dir} ===")
            generate_engineering_plot_pack(
                selected_by_model=selected_by_model,
                output_dir=eng_dir,
                plot_switches=effective_plot_switches,
                max_models_for_combined=max_models_for_combined,
            )
        else:
            print("[!] Не удалось сопоставить предсказания с моделями для инженерных графиков.")
    elif out_path and not protected:
        print(f"[!] CSV-файлы предсказаний ({full_eval_split}_predictions_best/final.csv) не найдены.")
        print("    Запустите с --full-eval чтобы пересчитать и создать файлы предсказаний.")

    if out_path:
        export_article_plot_data(
            out_path=out_path,
            summary_df=df,
            prediction_selection_df=prediction_selection_df,
            selected_by_model=selected_by_model,
            exp_dirs_by_name=exp_dirs_by_name,
            full_eval_split=full_eval_split,
        )

    # --- ВИЗУАЛИЗАЦИЯ (Report Engine 2.0) ---
    if plot:
        viz = ReportVisualizer(figures_path, lang=lang)
        
        group_cols = [
            'Complexity', 'Features', 'Sampling', 'TargetLevel',
            'Balancing', 'Aug', 'arch_type'
        ]
        grouped = df.groupby(group_cols, dropna=False)
        for idx, (group_keys, group_df) in enumerate(tqdm(grouped, desc=viz.t['groups_desc'])):
            base_ids = sorted({extract_base_exp_id(str(x)) for x in group_df['Experiment'].tolist()})
            base_ids = [x for x in base_ids if x != "Unknown"]

            if len(base_ids) == 1:
                group_label = base_ids[0]
                file_prefix = f"exp_{base_ids[0]}"
            elif len(base_ids) > 1:
                group_label = ", ".join(base_ids)
                file_prefix = f"exp_multi_{idx:03d}"
            else:
                group_label = f"Group {idx:03d}"
                file_prefix = f"group_{idx:03d}"

            params_suffix = "_".join([str(k) for k in group_keys])
            params_suffix = re.sub(r'[^a-zA-Z0-9._-]+', '_', params_suffix)[:80]
            group_file_id = f"{file_prefix}_{params_suffix}" if params_suffix else file_prefix

            group_plot_path = figures_path / "groups" / f"{group_file_id}_comparison_{lang}.png"
            if group_plot_path.exists():
                skip_stats['plots_skipped'] += 1
                continue

            exp_folders = group_df['Path'].tolist()
            group_histories = {f: all_histories[f] for f in exp_folders if f in all_histories}
            viz.plot_group_curves(group_label, group_df, group_histories, group_file_id)
            skip_stats['plots_generated'] += 1
            
        # Парето (ВСЕГДА обновляем)
        viz.plot_pareto(df)

    # Сортировка
    if 'Selected Test F1' in df.columns:
        df = df.sort_values(['ExpID', 'Selected Test F1'], ascending=[True, False])
    elif full_eval and 'Full Best F1' in df.columns:
        df = df.sort_values(['ExpID', 'Full Best F1'], ascending=[True, False])
    else:
        df = df.sort_values(['ExpID', 'Val F1'], ascending=[True, False])

    # Отобразить топ-результаты
    print("\nАгрегированный отчет (Топ-20):")
    cols_to_show = ['ExpID', 'Model', 'Complexity', 'Val F1', 'CPU Inf (ms)']
    if 'Selected Weights' in df.columns:
        cols_to_show.extend(['Selected Weights', 'Selected Test F1'])
    if full_eval:
        cols_to_show.extend(['Full Best F1', 'Full Best ROC-AUC'])
    cols_to_show = [c for c in cols_to_show if c in df.columns]
    print(df[cols_to_show].head(20).to_markdown(index=False, floatfmt=".4f"))

    # Сохранение файлов
    if out_path:
        _save_csv_with_retry(df, csv_path)
        print(f"\nCSV-отчет сохранен: {csv_path}")

        # Агрегация по fold/seed (mean ± std) для экспериментов Фазы 2.7+
        agg_df = aggregate_by_fold_seed(df)
        if agg_df is not None:
            agg_path = out_path / "summary_aggregated.csv"
            agg_df.to_csv(agg_path, index=False)
            print(f"Агрегированный отчёт (mean±std по fold/seed): {agg_path}")

        if not prediction_selection_df.empty:
            pred_select_path = out_path / 'selected_best_final_by_predictions.csv'
            prediction_selection_df.to_csv(pred_select_path, index=False)
            print(f"Таблица выбора Best/Final по предсказаниям сохранена: {pred_select_path}")
        
        combine_training_histories(root_path, history_path)
        print(f"История обучения объединена: {history_path}")

    if plot:
        plot_comparison(all_histories, out_path if out_path else root_path)
    
    # --- РАСШИРЕННАЯ ВИЗУАЛИЗАЦИЯ ---
    if advanced_plots and ADVANCED_VIZ_AVAILABLE and out_path:
        print("\n=== Генерация расширенных графиков ===")
        advanced_figures_path = out_path / "figures_advanced"
        adv_viz = AdvancedVisualizer(advanced_figures_path, lang=lang)
        adv_viz.generate_all_plots(df, histories=all_histories)
    elif advanced_plots and not ADVANCED_VIZ_AVAILABLE:
        print("[!] Расширенная визуализация недоступна (модуль не найден)")
    
    # Статистика оптимизации
    print(f"\n=== Статистика оптимизации ===")
    if full_eval:
        print(f"  Full Eval: пересчитано {skip_stats['full_eval_recalc']}, пропущено {skip_stats['full_eval_skipped']}")
    if benchmark:
        print(f"  Benchmark: пересчитано {skip_stats['benchmark_recalc']}, пропущено {skip_stats['benchmark_skipped']}")
    if plot:
        print(f"  Графики: сгенерировано {skip_stats['plots_generated']}, пропущено {skip_stats['plots_skipped']}")


def run_physics_baseline_if_enabled(enabled: bool, eval_split: str = FULL_EVAL_SPLIT_DEFAULT) -> None:
    """Опционально запускает deterministic PhysicsBaseline_OZZ перед агрегацией."""
    if not enabled:
        return
    try:
        print(f"[PhysicsBaseline] Запуск детерминированной baseline-модели (split='{eval_split}')...")
        from scripts.evaluation.evaluate_physics_baseline import main as physics_baseline_main
        physics_baseline_main(eval_split=eval_split)
        print("[PhysicsBaseline] Готово: результаты baseline обновлены.")
    except Exception as exc:
        print(f"[!] Ошибка запуска PhysicsBaseline: {exc}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Агрегация отчетов экспериментов.")
    parser.add_argument("--root", type=str, default=None, help="Корневая директория экспериментов")
    parser.add_argument("--out-dir", type=str, default=None, help="Путь к папке для сохранения всех отчетов")
    parser.add_argument("--plot", action="store_true", help="Генерировать графики обучения")
    parser.add_argument("--benchmark", action="store_true", help="Выполнить глубокий бенчмарк на CPU")
    parser.add_argument("--full-eval", action="store_true", help="Выполнить полную оценку на тестовом датасете (GPU)")
    parser.add_argument("--advanced-plots", action="store_true", help="Генерировать расширенные графики (Парето, heatmaps)")
    parser.add_argument("--data-dir", type=str, default=None, help="Путь к директории с датасетами")
    parser.add_argument("--extra-root", action="append", default=None, help="Дополнительная директория с экспериментами")
    parser.add_argument("--run-physics-baseline", action="store_true", help="Перед агрегацией запустить PhysicsBaseline_OZZ")
    parser.add_argument("--lang", type=str, default="ru", choices=["ru", "en"], help="Язык графиков (ru/en)")
    
    args, unknown = parser.parse_known_args()

    MANUAL_RUN = True
    
    if MANUAL_RUN or len(sys.argv) <= 1 or args.root is None:
        # Корневая директория, где ищем эксперименты для агрегации.
        ROOT_DIR = "experiments/Для_запуска_стат"
        # Папка, куда сохраняются сводный CSV, графики и служебные логи.
        OUTPUT_DIR = "reports/Exp_2_5_and_start_Exp_2_6"
        # Генерировать базовые графики обучения и сравнительные фигуры.
        GENERATE_PLOTS = True
        # Пересчитывать CPU benchmark инференса (если не закэширован).
        RUN_BENCHMARK = True
        # Запускать полную оценку (best/final) на выбранном сплите.
        RUN_FULL_EVAL = True
        # Выбранный сплит для full_eval: 'test' (по умолчанию) или 'train'.
        FULL_EVAL_SPLIT = "test"
        # Строить расширенные графики (heatmap, Pareto и т.д.).
        ADVANCED_PLOTS = True
        # Язык подписей на графиках и в визуализациях.
        LANG = "ru"
        # Подпапка инженерных графиков внутри OUTPUT_DIR.
        ENGINEERING_SUBDIR = ENGINEERING_PLOTS_SUBDIR_DEFAULT
        # Ограничение на число моделей в объединённых инженерных графиках.
        MAX_MODELS_FOR_COMBINED = MAX_MODELS_FOR_COMBINED_DEFAULT
        # Перед агрегацией запустить формульный PhysicsBaseline.
        ENABLE_PHYSICS_BASELINE = False
        # Дополнительные папки экспериментов, которые надо включить в сканирование.
        # ADDITIONAL_EXPERIMENT_ROOTS = [
        #     "experiments/phase2_6/PhysicsBaseline_OZZ"
        # ]
        ADDITIONAL_EXPERIMENT_ROOTS = []
        # Тонкая настройка инженерных графиков (можно отключать отдельные виды).
        PLOT_SWITCHES = {
            'engineering_bars_per_model_absolute': True,
            'engineering_bars_per_model_relative': True,
            'engineering_bars_combined_absolute': True,
            'engineering_bars_combined_relative': True,
            'custom_cm_per_model_absolute': True,
            'custom_cm_per_model_relative': True,
        }
        print(f"[!] Запуск в ручном режиме (MANUAL_RUN)")
    else:
        ROOT_DIR = args.root
        OUTPUT_DIR = args.out_dir
        GENERATE_PLOTS = args.plot
        RUN_BENCHMARK = args.benchmark
        RUN_FULL_EVAL = args.full_eval
        FULL_EVAL_SPLIT = 'test'
        ADVANCED_PLOTS = args.advanced_plots
        LANG = args.lang
        ENGINEERING_SUBDIR = ENGINEERING_PLOTS_SUBDIR_DEFAULT
        MAX_MODELS_FOR_COMBINED = MAX_MODELS_FOR_COMBINED_DEFAULT
        ENABLE_PHYSICS_BASELINE = bool(args.run_physics_baseline)
        ADDITIONAL_EXPERIMENT_ROOTS = args.extra_root or []
        PLOT_SWITCHES = PLOT_SWITCHES_DEFAULT.copy()

    if ROOT_DIR:
        run_physics_baseline_if_enabled(ENABLE_PHYSICS_BASELINE, eval_split=FULL_EVAL_SPLIT)
        aggregate_reports(
            ROOT_DIR, 
            OUTPUT_DIR, 
            GENERATE_PLOTS, 
            RUN_BENCHMARK,
            full_eval=RUN_FULL_EVAL,
            lang=LANG,
            data_dir=args.data_dir,
            advanced_plots=ADVANCED_PLOTS,
            plot_switches=PLOT_SWITCHES,
            engineering_subdir=ENGINEERING_SUBDIR,
            max_models_for_combined=MAX_MODELS_FOR_COMBINED,
            extra_experiment_roots=ADDITIONAL_EXPERIMENT_ROOTS,
            full_eval_split=FULL_EVAL_SPLIT,
        )
