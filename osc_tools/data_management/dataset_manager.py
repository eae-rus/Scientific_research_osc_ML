"""
DatasetManager - Модуль для управления датасетами.

Функционал:
1. Разделение исходного датасета на train.csv и test.csv (80/20 по группам записей)
2. Создание предрассчитанного CSV для тестовой выборки с:
   - 8 аналоговыми сигналами (IA, IB, IC, IN, UA, UB, UC, UN)
   - Расчётными признаками (FFT начиная с точки 32)
   - Метками

Использование:
    from osc_tools.data_management.dataset_manager import DatasetManager
    
    dm = DatasetManager('data/ml_datasets')
    dm.ensure_train_test_split()  # Создаёт train.csv/test.csv если их нет
    dm.create_precomputed_test_csv()  # Создаёт test_precomputed.csv
"""

import csv

import polars as pl
import numpy as np
from pathlib import Path
from typing import List, Optional, Dict, Tuple
from collections.abc import Iterator, Callable
from contextlib import contextmanager
from . import feature_cache as cache
from .label_coverage import PRESENT, coverage, prepare_targets, summarize_files
from .source_splits import SplitLinks, identity
from osc_tools.io.sample_table import check_sample_step, numeric_samples
from tqdm import tqdm

from osc_tools.ml.labels import clean_labels, add_base_labels, get_ml_columns
from osc_tools.features.phasor import sliding_window_fft
from osc_tools.features import feature_frame as features


class DatasetManager:
    """
    Менеджер датасетов для проекта Scientific Research OSC ML.
    
    Управляет:
    - Разделением на train/test
    - Предварительным расчётом признаков для ускорения валидации
    """
    
    # Стандартные имена файлов
    MAIN_CSV = "labeled_2025_12_03.csv"
    TRAIN_CSV = "train.csv"
    TEST_CSV = "test.csv"
    PRECOMPUTED_TRAIN_CSV = "train_precomputed.csv"
    PRECOMPUTED_TEST_CSV = "test_precomputed.csv"
    NORM_COEF_CSV = "norm_coef_all_v1.4.csv"
    
    # Параметры FFT
    FFT_WINDOW = features.FFT_WINDOW  # 20мс при 1600 Гц (1 период 50 Гц)
    SAMPLING_RATE = features.SAMPLING_RATE
    
    # Аналоговые колонки (стандартизированные имена)
    ANALOG_COLS_RAW = list(features.RAW_CHANNELS)
    
    def __init__(self, data_dir: str, norm_coef_path: Optional[str] = None, *, historical: bool = False) -> None:
        """
        Args:
            data_dir: Путь к директории с датасетами (обычно 'data/ml_datasets')
            norm_coef_path: Путь к файлу коэффициентов нормализации.
            historical: Чтение непроверенного CSV и прежние эвристики по всей
                записи. Только для явного воспроизведения прежних результатов.
        """
        if type(historical) is not bool:
            raise TypeError("expected boolean historical flag")
        self.historical = historical
        self.data_dir = Path(data_dir)
        self.custom_norm_path = Path(norm_coef_path) if norm_coef_path else None
        
        # Пути к файлам в родительской директории (для norm_coef)
        self.project_root = self.data_dir.parent.parent
        
    def _get_norm_coef_path(self) -> Path:
        """Возвращает путь к файлу коэффициентов нормализации."""
        if self.custom_norm_path and self.custom_norm_path.exists():
            return self.custom_norm_path
            
        # Пробуем несколько стандартных мест
        candidates = [
            self.data_dir / self.NORM_COEF_CSV,
            self.data_dir.parent / self.NORM_COEF_CSV,
            self.project_root / 'data' / self.NORM_COEF_CSV,
        ]
        for p in candidates:
            if p.exists():
                return p
        return candidates[0]  # Вернём первый вариант даже если не найден
    
    @staticmethod
    def _split_header(path: Path) -> list[str]:
        with path.open(encoding="utf-8-sig", newline="") as stream:
            header = next(csv.reader(stream, strict=True), [])
        if header.count("file_name") != 1 or header.count("sample") > 1:
            raise ValueError("missing or ambiguous split keys")
        return header

    def _read_source(self, path: Path, *, require_sample: bool = False) -> pl.DataFrame:
        """Read raw rows identically for training, folds and feature calculation."""
        overrides = None
        if not self.historical:
            header = self._split_header(path)
            overrides = {"file_name": pl.String}
            if "sample" in header:
                overrides["sample"] = pl.String
            elif require_sample:
                raise ValueError("missing sample")
        frame = pl.read_csv(
            path, infer_schema_length=50000, schema_overrides=overrides,
            null_values=["NA", "nan", "null", ""],
        )
        if not self.historical:
            if frame.is_empty() or frame["file_name"].null_count():
                raise ValueError("empty source or missing file_name")
            if "sample" in frame.columns:
                frame = numeric_samples(frame)
            return prepare_targets(frame)
        return add_base_labels(clean_labels(frame))

    @staticmethod
    def _split_groups(names: list[str], links: SplitLinks | None) -> list[int]:
        """Stable group IDs in sorted name order, independent of external labels."""
        links = links or SplitLinks({}, {})
        ids: dict[str, int] = {}
        groups = []
        for name in names:
            if not name:
                raise ValueError("missing file_name")
            key = links.group_key(identity(name)[0])
            groups.append(ids.setdefault(key, len(ids)))
        return groups

    def ensure_train_test_split(
        self, 
        test_size: float = 0.2, 
        random_state: int = 42,
        force: bool = False,
        *,
        links: SplitLinks | None = None,
    ) -> Tuple[Path, Path]:
        """
        Гарантирует существование разделенных файлов train.csv и test.csv.
        
        Для новых выборок доля задаётся по независимым группам H.
        В historical=True единицей остаётся полное имя файла.
        
        Args:
            test_size: Доля тестовой выборки (по умолчанию 0.2 = 20%)
            links: Подтверждённые связи версий и событий для нового разбиения.
            random_state: Seed для воспроизводимости
            force: Принудительно пересоздать файлы, даже если они существуют
            
        Returns:
            Кортеж путей (train_path, test_path)
        """
        train_path = self.data_dir / self.TRAIN_CSV
        test_path = self.data_dir / self.TEST_CSV
        
        if not force and (train_path.exists() or test_path.exists()):
            if not (train_path.exists() and test_path.exists()):
                raise ValueError("incomplete train/test pair, refusing to overwrite")
            if links is not None:
                raise ValueError("existing split: verify links with audit_release")
            print(f"[DatasetManager] Найдены существующие файлы: {train_path.name}, {test_path.name}")
            return train_path, test_path

        print(f"[DatasetManager] Создание разбиения из {self.MAIN_CSV}...")
        main_path = self.data_dir / self.MAIN_CSV
        
        if not main_path.exists():
            raise FileNotFoundError(f"Основной файл датасета не найден: {main_path}")

        if self.historical:
            from sklearn.model_selection import train_test_split

            if links is not None:
                raise ValueError("historical split does not support links")
            df = pl.read_csv(main_path, infer_schema_length=50000, null_values=["NA", "nan", "null", ""])
            train_files, test_files = train_test_split(
                df["file_name"].unique().to_list(), test_size=test_size, random_state=random_state
            )
        else:
            from sklearn.model_selection import GroupShuffleSplit

            header = self._split_header(main_path)
            # Copy original cell values without inferring numeric IDs or replacing NaN.
            df = pl.read_csv(main_path, infer_schema=False)
            names = df["file_name"].unique().sort().to_list()
            groups = self._split_groups(names, links)
            if len(set(groups)) < 2:
                raise ValueError("need at least two independent groups")
            splitter = GroupShuffleSplit(n_splits=1, test_size=test_size, random_state=random_state)
            train_idx, test_idx = next(splitter.split(names, groups=groups))
            train_files = [names[i] for i in train_idx]
            test_files = [names[i] for i in test_idx]

        train_df = df.filter(pl.col("file_name").is_in(train_files))
        test_df = df.filter(pl.col("file_name").is_in(test_files))
        for part, path in ((train_df, train_path), (test_df, test_path)):
            if self.historical:
                part.write_csv(path)
            else:
                # Polars disambiguates repeated signal names internally.
                with path.open("w", encoding="utf-8", newline="") as stream:
                    csv.writer(stream, lineterminator="\n").writerow(header)
                    part.write_csv(stream, include_header=False)

        print("[DatasetManager] Разбиение завершено:")
        print(f"  Train: {len(train_df):,} строк ({len(train_files)} файлов)")
        print(f"  Test:  {len(test_df):,} строк ({len(test_files)} файлов)")
        
        return train_path, test_path
    
    # === Имя файла для хранения CV-разбиений ===
    CV_SPLITS_JSON = "cv_splits.json"
    
    def _label_summary(self, path: Path) -> pl.DataFrame:
        fields = [c for c in self._split_header(path) if c.startswith("ML_")]
        if len(fields) != len(set(fields)):
            raise ValueError("ambiguous ML fields")
        return summarize_files(pl.read_csv(
            path, columns=["file_name", *fields], infer_schema_length=50000,
            null_values=["NA", "nan", "null", ""],
        ))

    def split_coverage(self, *, links: SplitLinks | None = None) -> dict:
        """Read both existing parts without creating splits or loading features."""
        train = self._label_summary(self.data_dir / self.TRAIN_CSV)
        test = self._label_summary(self.data_dir / self.TEST_CSV)
        return coverage(train, test, links)

    def generate_cv_splits(
        self,
        n_splits: int = 5,
        random_state: int = 42,
        force: bool = False,
        *,
        links: SplitLinks | None = None,
    ) -> Path:
        """
        Генерирует стратифицированное K-Fold разбиение по осциллограммам.
        
        Стратификация по базовым целям с подтипами. В historical только прямые ML_1/2/3.
        Вне historical=True шины и окна связанных H остаются в одном фолде.
        Каждый fold определяет множество тестовых файлов; остальные — обучающие.
        Результат сохраняется в JSON для воспроизводимости.
        
        Args:
            n_splits: Количество фолдов (по умолчанию 5)
            links: Подтверждённые связи версий и событий для нового разбиения.
            random_state: Seed для воспроизводимости
            force: Принудительно пересоздать файл, даже если он существует
            
        Returns:
            Путь к JSON файлу с разбиениями
        """
        import json as _json
        
        output_path = self.data_dir / self.CV_SPLITS_JSON
        
        if output_path.exists() and not force:
            if links is not None:
                raise ValueError("existing CV split: verify links with audit_release")
            print(f"[DatasetManager] CV-разбиение уже существует: {output_path.name}")
            return output_path
        
        print(f"[DatasetManager] Генерация {n_splits}-fold CV разбиения...")
        main_path = self.data_dir / self.MAIN_CSV
        
        if not main_path.exists():
            raise FileNotFoundError(f"Основной файл датасета не найден: {main_path}")
        
        if self.historical:
            labels = ["ML_1", "ML_2", "ML_3"]
            df = pl.read_csv(
                main_path, columns=["file_name", *labels],
                infer_schema_length=50000, null_values=["NA", "nan", "null", ""],
            )
            files_info = df.group_by("file_name").agg(
                *(pl.col(c).max().fill_null(0).cast(pl.Int8).alias(f"has_ML{i}")
                  for i, c in enumerate(labels, 1)),
                pl.len().alias("n_rows"),
            ).sort("file_name")
        else:
            files_info = self._label_summary(main_path)

        # Формируем стратификационный ключ как строку "ML1_ML2_ML3"
        files_info = files_info.with_columns(
            (pl.col('has_ML1').cast(pl.Utf8) + "_" + 
             pl.col('has_ML2').cast(pl.Utf8) + "_" + 
             pl.col('has_ML3').cast(pl.Utf8)).alias('stratum')
        )
        
        file_names = files_info['file_name'].to_list()
        strata = files_info['stratum'].to_list()
        
        if self.historical:
            from sklearn.model_selection import StratifiedKFold

            if links is not None:
                raise ValueError("historical split does not support links")
            splitter = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=random_state)
            indices = splitter.split(file_names, strata)
        else:
            from sklearn.model_selection import StratifiedGroupKFold

            groups = self._split_groups(file_names, links)
            group_count = len(set(groups))
            if group_count < n_splits:
                raise ValueError("fewer independent groups than folds")
            # Shuffle group IDs, keeping class counts attached to their groups.
            # sklearn 1.7.2 shuffle=True permutes only the count matrix.
            order = np.random.default_rng(random_state).permutation(group_count)
            splitter = StratifiedGroupKFold(n_splits=n_splits)
            indices = splitter.split(file_names, strata, order[groups])

        folds = []
        for fold_idx, (train_idx, test_idx) in enumerate(indices):
            if not len(train_idx) or not len(test_idx):
                raise ValueError("empty CV partition")
            train_files = [file_names[i] for i in train_idx]
            test_files = [file_names[i] for i in test_idx]
            
            # Статистика по фолду
            test_info = files_info.filter(pl.col('file_name').is_in(test_files))
            train_info = files_info.filter(pl.col('file_name').is_in(train_files))
            
            fold_data = {
                "fold": fold_idx + 1,
                "train_files": sorted(train_files),
                "test_files": sorted(test_files),
                "stats": {
                    "train_n_files": len(train_files),
                    "test_n_files": len(test_files),
                    "train_n_rows": int(train_info['n_rows'].sum()),
                    "test_n_rows": int(test_info['n_rows'].sum()),
                    "test_class_counts": {
                        "ML1": int(test_info['has_ML1'].sum()),
                        "ML2": int(test_info['has_ML2'].sum()),
                        "ML3": int(test_info['has_ML3'].sum()),
                    }
                }
            }
            if not self.historical:
                fold_data["stats"].update(
                    coverage=coverage(train_info, test_info, links),
                    unannotated={"train": int(train_info["unannotated"].sum()),
                                 "test": int(test_info["unannotated"].sum())},
                )
            folds.append(fold_data)
        
        # Формируем итоговый JSON
        result = {
            "n_splits": n_splits,
            "random_state": random_state,
            "total_files": len(file_names),
            "stratification": "by_label_combination_ML1_ML2_ML3",
            "folds": folds
        }
        
        if not self.historical:
            result["stratification"] = "Target_ML_1/2/3"
            result["grouping"] = "H+confirmed_links" if links is not None else "H"

        with open(output_path, 'w', encoding='utf-8') as f:
            _json.dump(result, f, ensure_ascii=False, indent=2)
        
        # Вывод статистики
        print(f"[DatasetManager] CV-разбиение сохранено: {output_path.name}")
        print(f"  Всего файлов: {len(file_names)}, Фолдов: {n_splits}")
        for fold_data in folds:
            s = fold_data['stats']
            cc = s['test_class_counts']
            print(f"  Fold {fold_data['fold']}: train={s['train_n_files']} files, "
                  f"test={s['test_n_files']} files "
                  f"(ML1={cc['ML1']}, ML2={cc['ML2']}, ML3={cc['ML3']})")
        
        return output_path
    
    def load_cv_splits(self) -> Dict:
        """
        Загружает предварительно сгенерированные CV-разбиения из JSON.
        
        Returns:
            Словарь с разбиениями (ключи: n_splits, folds, ...)
        """
        import json as _json
        
        cv_path = self.data_dir / self.CV_SPLITS_JSON
        if not cv_path.exists():
            raise FileNotFoundError(
                f"CV-разбиение не найдено: {cv_path}. "
                f"Вызовите generate_cv_splits() для создания."
            )
        
        with open(cv_path, 'r', encoding='utf-8') as f:
            return _json.load(f)
    
    def load_fold_data(
        self, 
        fold: int, 
        cv_splits: Optional[Dict] = None
    ) -> Tuple[pl.DataFrame, pl.DataFrame]:
        """
        Загружает train и test DataFrames для указанного fold-а.
        
        Args:
            fold: Номер фолда (1-based)
            cv_splits: Предзагруженные CV-разбиения (опционально, иначе загрузит из файла)
            
        Returns:
            Кортеж (train_df, test_df) — Polars DataFrames с обработанными метками
        """
        if cv_splits is None:
            cv_splits = self.load_cv_splits()
        
        fold_data = cv_splits['folds'][fold - 1]
        assert fold_data['fold'] == fold, f"Несоответствие номера fold: ожидался {fold}, получен {fold_data['fold']}"
        
        train_files = fold_data['train_files']
        test_files = fold_data['test_files']
        
        df = self._read_source(self.data_dir / self.MAIN_CSV)
        train_df = df.filter(pl.col("file_name").is_in(train_files))
        test_df = df.filter(pl.col("file_name").is_in(test_files))
        return train_df, test_df

    def _get_standardized_columns(self, df: pl.DataFrame) -> List[str]:
        """
        Определяет доступные аналоговые колонки в DataFrame.
        Возвращает список из 8 колонок в стандартном порядке.
        """
        available = set(df.columns)
        
        # Токи (всегда одинаковые)
        i_cols = ['IA', 'IB', 'IC', 'IN']
        
        # Напряжения (зависят от датасета)
        if 'UA BB' in available:
            u_cols = ['UA BB', 'UB BB', 'UC BB', 'UN BB']
        elif 'UA CL' in available:
            u_cols = ['UA CL', 'UB CL', 'UC CL', 'UN CL']
        elif 'UA' in available:
            u_cols = ['UA', 'UB', 'UC', 'UN']
        else:
            # Fallback на BB
            u_cols = ['UA BB', 'UB BB', 'UC BB', 'UN BB']
        
        return i_cols + u_cols
    
    def _compute_fft_phasors(self, signal: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
        """
        Вычисляет комплексные фазоры первой гармоники (50 Гц) методом скользящего окна.
        
        ВАЖНО: Использует окно Ханнинга для согласованности с 
        pdr_calculator.sliding_window_fft, который применяется в OscillogramDataset.
        
        Args:
            signal: 1D массив сигнала (Time,)
            
        Returns:
            (real, imag) - Re и Im части фазора для каждой точки.
            Первые FFT_WINDOW точек содержат 0 (warmup).
        """
        phasors = sliding_window_fft(signal, self.FFT_WINDOW, num_harmonics=1)
        phasors = np.nan_to_num(phasors, nan=0.0, posinf=0.0, neginf=0.0)
        real = phasors[:, 0].real.astype(np.float32)
        imag = phasors[:, 0].imag.astype(np.float32)
        return real, imag

    def _harmonic_suffix(self, harmonic_idx: int) -> str:
        """Возвращает суффикс для гармоники (h=1 без суффикса)."""
        return features.harmonic_suffix(harmonic_idx)
    
    def _compute_symmetric_components(
        self, 
        phasors_a: complex, 
        phasors_b: complex, 
        phasors_c: complex
    ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        """
        Вычисляет симметричные составляющие (прямая, обратная, нулевая).
        
        Args:
            phasors_a, phasors_b, phasors_c: Комплексные фазоры фаз (Time,)
            
        Returns:
            (s1, s2, s0) - комплексные массивы симм. составляющих
        """
        a = np.exp(1j * 2 * np.pi / 3)
        a2 = a * a
        
        s0 = (phasors_a + phasors_b + phasors_c) / 3.0
        s1 = (phasors_a + a * phasors_b + a2 * phasors_c) / 3.0
        s2 = (phasors_a + a2 * phasors_b + a * phasors_c) / 3.0
        
        return s1, s2, s0
    
    def create_precomputed_test_csv(
        self,
        force: bool = False,
        num_harmonics: int = 9,
        output_filename: Optional[str] = None,
        source_split: str = 'test',
        phase_polar_h1_angle_only: bool = False,
    ) -> Path:
        """
        Создает CSV файл с предрассчитанными признаками для тестовой выборки.

        Структура колонок:
        1. Метаданные: sample, file_name
        2. Raw аналоговые (8): IA, IB, IC, IN, UA, UB, UC, UN
        3. Phase Polar (16 * H): IA_mag/angle для h1, IA_h2_mag/angle для h2 и т.д.
        4. Symmetric Rect (12 * H): I1_re/im для h1, I1_h2_re/im для h2 и т.д.
        5. Symmetric Polar (12 * H): I1_mag/angle для h1, I1_h2_mag/angle для h2 и т.д.
        6. Phase Complex (16 * H): IA_re/im для h1, IA_h2_re/im для h2 и т.д.
        7. Power (8): P/Q для IA/IB/IC/IN
        8. Alpha-Beta (6): I_alpha/I_beta/I_zero, U_alpha/U_beta/U_zero
        9. Метки ML_*

        Первые 31 точка в расчётных колонках содержат 0 (warmup FFT).
        Валидные данные начинаются с точки 32 (индекс 31).

        Args:
            force: Повторить расчёт только для совместимого CSV с манифестом.
            num_harmonics: Количество гармоник для предрасчёта
            output_filename: Имя выходного precomputed файла
            source_split: Исходный split для предрасчёта ('train' или 'test')
            phase_polar_h1_angle_only: Если True, для phase_polar сохраняет угол только 1-й гармоники

        Returns:
            Путь к созданному файлу
        """
        with self.open_precomputed(
            source_split,
            output_filename,
            num_harmonics,
            phase_polar_h1_angle_only,
            force=force,
        ) as (path, _, _):
            return path

    @contextmanager
    def open_precomputed(
        self,
        split: str,
        filename: str | None = None,
        harmonics: int | None = None,
        h1_only: bool | None = None,
        *,
        force: bool = False,
    ) -> Iterator[tuple[Path, str, Callable[[], pl.DataFrame]]]:
        """Validate before reuse. The returned reader is valid only inside the context."""
        split = str(split or "test").strip().lower()
        if split not in ("train", "test"):
            raise ValueError(f"unsupported source_split: {split}")
        test = split == "test"
        source = self.data_dir / (self.TEST_CSV if test else self.TRAIN_CSV)
        default = self.PRECOMPUTED_TEST_CSV if test else self.PRECOMPUTED_TRAIN_CSV
        output = self.data_dir / (filename or default)
        manifest = output.with_name(output.name + ".manifest.json")
        exists = (
            output.exists()
            or output.is_symlink()
            or manifest.exists()
            or manifest.is_symlink()
        )
        if self.historical:
            if manifest.exists() or manifest.is_symlink():
                raise ValueError("historical mode requires a separate legacy CSV")
            if not output.exists() or force:
                if exists:
                    raise ValueError("use a new filename for historical reproduction")
                frame = self._calculate_csv(source, harmonics or 9, bool(h1_only))
                with output.open("xb") as stream:
                    frame.write_csv(stream)
            yield (
                output,
                cache.digest(output),
                lambda: pl.read_csv(output, infer_schema_length=50000),
            )
            return

        info = cache.read_manifest(manifest) if exists else {}
        stored = info.get("inputs", {})
        if harmonics is None:
            harmonics = stored.get("harmonics", 9)
        if h1_only is None:
            h1_only = stored.get("h1_only", False)
        if (
            type(harmonics) is not int
            or not 1 <= harmonics <= self.FFT_WINDOW // 2
            or type(h1_only) is not bool
        ):
            raise ValueError("invalid CSV feature options")

        def signature() -> dict:
            norm = self.custom_norm_path or self._get_norm_coef_path()
            return {
                "schema": "dataset-manager-csv-3",
                **cache.calculation_inputs(
                    source,
                    norm if self.custom_norm_path or norm.exists() else None,
                    split,
                    harmonics,
                    h1_only,
                    self.FFT_WINDOW,
                    self.SAMPLING_RATE,
                ),
            }

        expected = signature()
        if exists and force:
            # Even force must not replace a different split, calculation or damaged output.
            with cache.verified_payload(output, info, expected):
                pass
        if not exists or force:
            frame = self._calculate_csv(source, harmonics, h1_only)
            info = cache.publish_csv(
                output, manifest, frame, expected, signature, replace=exists
            )
            del frame
        with cache.verified_payload(output, info, expected) as stream:

            def load() -> pl.DataFrame:
                stream.seek(0)
                return pl.read_csv(
                    stream,
                    schema_overrides={"file_name": pl.String, "sample": pl.Int64},
                    infer_schema_length=50000,
                )

            yield output, info["sha256"], load

    def _calculate_csv(
        self, source_path: Path, num_harmonics: int, phase_polar_h1_angle_only: bool
    ) -> pl.DataFrame:
        test_df = self._read_source(source_path, require_sample=True)

        # Определяем колонки
        analog_cols = self._get_standardized_columns(test_df)
        ml_cols = get_ml_columns(test_df)
        if not self.historical:
            ml_cols.append(PRESENT)
        # Загружаем коэффициенты нормализации
        norm_coef_path = self._get_norm_coef_path()
        norm_df = None
        if norm_coef_path.exists():
            try:
                norm_df = pl.read_csv(norm_coef_path, infer_schema_length=0)
                print(f"  Коэффициенты нормализации: {norm_coef_path.name}")
            except Exception as e:
                if not self.historical:
                    raise
                print(f"  Предупреждение: не удалось загрузить коэффициенты: {e}")

        def groups() -> Iterator[tuple[pl.DataFrame, np.ndarray, np.ndarray]]:
            if self.historical:
                frames = (
                    test_df.filter(pl.col("file_name") == name)
                    for name in test_df["file_name"].unique().to_list()
                )
            else:
                frames = test_df.partition_by("file_name", maintain_order=True)
            for file_data in tqdm(frames, desc="Предрасчёт признаков"):
                fname = file_data["file_name"][0]
                if not self.historical:
                    selected = analog_cols[4:]
                    if not any(
                        c in file_data and file_data[c].null_count() < file_data.height
                        for c in selected
                    ):
                        others = [
                            c for c in file_data.columns
                            if c.split(" ")[0] in {"UA", "UB", "UC", "UN", "UAB", "UBC", "UCA", "UAC"}
                            and c not in selected and file_data[c].null_count() < file_data.height
                        ]
                        if others:
                            raise ValueError(
                                f"{fname}: missing voltage inputs {selected}, "
                                f"other measurements {others}"
                            )
                analog = file_data.select(analog_cols)
                raw_values = analog.to_numpy().astype(np.float32)
                if self.historical:
                    raw_values = np.nan_to_num(raw_values, nan=0.0)
                    missing_ch = np.all(np.abs(raw_values) < 1e-10, axis=0)
                else:
                    # Измеренный ноль не означает отсутствия канала. Разрывы
                    # внутри измерения нельзя дополнять нулями перед БПФ.
                    check_sample_step(file_data)
                    missing_ch = np.asarray(analog.null_count().row(0)) == analog.height
                    if missing_ch.all():
                        raise ValueError(f"{fname}: no measured analog channels")
                    raw_values[:, missing_ch] = 0
                    if not np.isfinite(raw_values).all():
                        raise ValueError(
                            f"{fname}: incomplete or non-finite analog samples"
                        )
                # Применяем нормализацию (если доступна)
                if norm_df is not None:
                    raw_values = self._apply_normalization(raw_values, fname, norm_df)

                yield file_data, raw_values, missing_ch

        return features.feature_frame(
            groups(),
            ml_cols,
            num_harmonics,
            phase_polar_h1_angle_only,
            self.FFT_WINDOW,
            historical=self.historical,
        )

    def _apply_normalization(
        self, 
        raw_values: np.ndarray, 
        file_name: str, 
        norm_df: pl.DataFrame
    ) -> np.ndarray:
        """
        Применяет физическую нормализацию к сырым данным.
        
        Args:
            raw_values: Массив (Time, 8) с сырыми значениями
            file_name: Имя файла для поиска коэффициентов
            norm_df: DataFrame с коэффициентами
            
        Returns:
            Нормализованный массив
        """
        try:
            # Парсинг имени файла: hash_Bus X
            parts = file_name.split('_Bus ')
            if len(parts) != 2:
                return raw_values
                
            file_hash = parts[0]
            bus_num = int(parts[1].split('_')[0])
            
            # Поиск коэффициентов
            norm_row = norm_df.filter(pl.col("name") == file_hash)
            if norm_row.is_empty():
                return raw_values
            
            # Проверка флага
            norm_val = str(norm_row['norm'][0])
            if "YES" not in norm_val:
                return raw_values
            
            def safe_get(col_name: str) -> float:
                if col_name not in norm_row.columns:
                    return 0.0
                val = norm_row[col_name][0]
                try:
                    return float(val) if val is not None else 0.0
                except:
                    return 0.0
            
            # Применяем коэффициенты
            ip_nom = 20 * safe_get(f"{bus_num}Ip_base")
            iz_nom = 5 * safe_get(f"{bus_num}Iz_base")
            ub_nom = 3 * safe_get(f"{bus_num}Ub_base")
            
            result = raw_values.copy()
            
            if ip_nom > 0:
                result[:, 0:3] /= ip_nom  # IA, IB, IC
            if iz_nom > 0:
                result[:, 3] /= iz_nom     # IN
            if ub_nom > 0:
                result[:, 4:8] /= ub_nom   # UA, UB, UC, UN
                
            return result
            
        except Exception:
            # Если что-то пошло не так, возвращаем исходные данные
            return raw_values
    
    def get_precomputed_feature_columns(self, feature_mode: str, num_harmonics: int = 9) -> List[str]:
        """
        Возвращает имена колонок для указанного режима признаков.
        
        Args:
            feature_mode: 'raw', 'phase_polar', 'phase_polar_h1_angle', 'symmetric', 'symmetric_polar', 'phase_complex', 'power', 'alpha_beta'
            num_harmonics: Количество гармоник
            
        Returns:
            Список имён колонок
        """
        num_harmonics = max(1, int(num_harmonics))

        if feature_mode == 'raw':
            return ['IA', 'IB', 'IC', 'IN', 'UA', 'UB', 'UC', 'UN']
        
        elif feature_mode == 'phase_polar':
            cols = []
            for ch in ['IA', 'IB', 'IC', 'IN', 'UA', 'UB', 'UC', 'UN']:
                for h in range(1, num_harmonics + 1):
                    suffix = self._harmonic_suffix(h)
                    cols.extend([f'{ch}{suffix}_mag', f'{ch}{suffix}_angle'])
            return cols

        elif feature_mode == 'phase_polar_h1_angle':
            cols = []
            for ch in ['IA', 'IB', 'IC', 'IN', 'UA', 'UB', 'UC', 'UN']:
                for h in range(1, num_harmonics + 1):
                    suffix = self._harmonic_suffix(h)
                    cols.append(f'{ch}{suffix}_mag')
                    if h == 1:
                        cols.append(f'{ch}{suffix}_angle')
            return cols
        
        elif feature_mode == 'symmetric':
            cols = []
            for comp in ['I1', 'I2', 'I0', 'U1', 'U2', 'U0']:
                for h in range(1, num_harmonics + 1):
                    suffix = self._harmonic_suffix(h)
                    cols.extend([f'{comp}{suffix}_re', f'{comp}{suffix}_im'])
            return cols
        
        elif feature_mode == 'symmetric_polar':
            cols = []
            for comp in ['I1', 'I2', 'I0', 'U1', 'U2', 'U0']:
                for h in range(1, num_harmonics + 1):
                    suffix = self._harmonic_suffix(h)
                    cols.extend([f'{comp}{suffix}_mag', f'{comp}{suffix}_angle'])
            return cols
        
        elif feature_mode == 'phase_complex':
            cols = []
            for ch in ['IA', 'IB', 'IC', 'IN', 'UA', 'UB', 'UC', 'UN']:
                for h in range(1, num_harmonics + 1):
                    suffix = self._harmonic_suffix(h)
                    cols.extend([f'{ch}{suffix}_re', f'{ch}{suffix}_im'])
            return cols

        elif feature_mode == 'power':
            return ['P_IA', 'Q_IA', 'P_IB', 'Q_IB', 'P_IC', 'Q_IC', 'P_IN', 'Q_IN']

        elif feature_mode == 'alpha_beta':
            return list(features.CLARKE_CHANNELS)
        
        else:
            raise ValueError(f"Неизвестный feature_mode: {feature_mode}")
    
    def _load_split(self, split: str, precomputed: bool, filename: str | None) -> pl.DataFrame:
        if precomputed:
            with self.open_precomputed(split, filename) as (_, _, load):
                return load()
        path = self.data_dir / (self.TRAIN_CSV if split == "train" else self.TEST_CSV)
        if not path.exists():
            self.ensure_train_test_split()
        return self._read_source(path)

    def load_train_df(self, precomputed: bool = False, precomputed_filename: Optional[str] = None) -> pl.DataFrame:
        return self._load_split("train", precomputed, precomputed_filename)

    def load_test_df(self, precomputed: bool = False, precomputed_filename: Optional[str] = None) -> pl.DataFrame:
        return self._load_split("test", precomputed, precomputed_filename)


def initialize_datasets(data_dir: str = "data/ml_datasets", force: bool = False) -> DatasetManager:
    """
    Утилитная функция для инициализации всех датасетов.
    
    Вызывается в начале экспериментов для гарантии существования:
    - train.csv
    - test.csv
    - test_precomputed.csv
    
    Args:
        data_dir: Путь к директории с датасетами
        force: Принудительно пересоздать файлы
        
    Returns:
        Настроенный DatasetManager
    """
    dm = DatasetManager(data_dir)
    dm.ensure_train_test_split(force=force)
    dm.create_precomputed_test_csv(force=force)
    return dm
