import polars as pl
import numpy as np
import os
from pathlib import Path
import json
import re
from tqdm import tqdm


from osc_tools.features.normalization import NormOsc
from osc_tools.io.label_projection import LabelProfile
from osc_tools.io.sample_table import check_sample_step, classify_label, numeric_samples
from osc_tools.core.comtrade_custom import Comtrade
from osc_tools.data_management.comtrade_processing import ReadComtrade


def _pdr_signal(frame):
    """Select a complete binary source for one bus before any event cuts."""
    def complete(name):
        return (name in frame.columns and not frame[name].null_count()
                and frame[name].cast(pl.Float64, strict=False).is_in([0., 1.]).all(ignore_nulls=False))

    if frame.height and complete("rPDR PS"):
        return pl.col("rPDR PS").cast(pl.Float64) == 1
    phases = ["rPDR A", "rPDR B", "rPDR C"]
    if frame.height and all(map(complete, phases)):
        return pl.all_horizontal([pl.col(name).cast(pl.Float64) == 1 for name in phases])
    return None


def _windows(group, hits, before, after, *, number_empty):
    """Merge touching inclusive windows before slicing. Never overwrite input columns."""
    if before < 0 or after < 0:
        raise ValueError("negative window size")
    size = group.height
    if not len(hits):
        if size > before + after:
            start = max(0, size // 2 - before)
            group = group.slice(start, size // 2 + after + 1 - start)
        if not number_empty:
            return group
        return group.with_columns((pl.col("file_name") + " _event N0").alias("file_name"))

    # Polars indices may be unsigned. Subtract only after converting to signed positions.
    hits = hits.astype(np.int64, copy=False)
    gaps = np.flatnonzero(np.diff(hits) > before + after + 1) + 1
    starts = np.maximum(0, hits[np.r_[0, gaps]] - before)
    stops = np.minimum(size, hits[np.r_[gaps-1, -1]] + after + 1)
    if not len(gaps):
        result = group.slice(int(starts[0]), int(stops[0] - starts[0]))
        return result.with_columns((pl.col("file_name") + " _event N0").alias("file_name"))

    # Each start and stop is distinct because touching windows are already merged.
    changes = np.zeros(size+1, dtype=np.int8)
    changes[starts] = 1
    changes[stops] = -1
    result = group.filter(pl.Series(np.cumsum(changes[:-1], dtype=np.int8) != 0))
    numbers = pl.Series(np.repeat(np.arange(len(starts)), stops-starts))
    return result.with_columns((pl.col("file_name") + " _event N" + numbers.cast(pl.String)).alias("file_name"))


def _legacy_names(filename):
    # Preserve caller-supplied local tables. Outside the project use bundled defaults.
    local = Path(filename)
    path = local if local.is_file() else Path(__file__).resolve().parents[2] / filename
    with open(path, encoding="utf-8-sig") as stream:
        return json.load(stream)


class ComtradeParser():
    """
    Этот класс реализован для преобразования необработанных файлов comtrade в файл csv.
    """
    def __init__(self, raw_path='raw_data/', csv_path='', uses_buses = ['1', '2', '12'], *, analog_names=None, discrete_names=None):
        if not os.path.exists(raw_path):
            raise FileNotFoundError("Путь для необработанных файлов не существует")
         
        if analog_names is None:
            analog_names = _legacy_names("dict_analog_names.json")
        if discrete_names is None:
            discrete_names = _legacy_names("dict_discrete_names.json")
        self.analog_names = analog_names
        self.discrete_names = discrete_names

        self.analog_names_dict = self.get_bus_names(analog=True, discrete=False)
        self.discrete_names_dict = self.get_bus_names(analog=False, discrete=True)
        self.all_names = self.get_all_names()
        self.raw_path = raw_path
        self.csv_path = csv_path
        self.readComtrade = ReadComtrade()
        self.unread_files = set()
        self.exclusions = []
        self.uses_buses = uses_buses
        # пока все сохранено, подумайте, как их удобнее задавать
        # TODO: по используемым переменным - добавить усечение сигналов из массивов.
        self.uses_CT_B, self.uses_CT_zero = True, True
        self.uses_VT_ph, self.uses_VT_iph, self.uses_VT_zero  = True, True, True
        self.use_VT_CL, self.use_VT_BB = True, True
        # TODO: подумать о большей понятности и оптимальности, так как use_PDR нужна только сейчас, а требует проверки всех дискрет
        self.use_PDR = True
        # TODO: Добавить переменные для объединения уровней аварий (сигналы ML)
        self.number_periods = 10 # TODO: Количество выборок устанавливается сейчас. Подумайте о задаче с привязкой ко времени или чем-то подобном.
        self.ml_all, self.ml_opr_swch, self.ml_abnorm_evnt, self.ml_emerg_evnt  = self.get_short_names_ml_signals()

    def _exclude(self, name, reason):
        self.exclusions.append({"name": name, "reason": reason})

    def _iter_records(self, *, selected=None, norm=None, verbose=False):
        """One flat directory index for the three legacy selection profiles."""
        self.unread_files.clear()
        self.exclusions.clear()
        files = {}
        configs = []
        for path in Path(self.raw_path).iterdir():
            if path.suffix.lower() not in (".cfg", ".dat") or not path.is_file():
                continue
            files.setdefault(path.name.casefold(), []).append(path)
            if path.suffix.lower() == ".cfg":
                configs.append(path)
        for cfg in tqdm(sorted(configs, key=lambda p: p.name), desc="Преобразование COMTRADE в CSV"):
            if selected is not None and cfg.stem not in selected:
                self._exclude(cfg.name, "outside selection")
                continue
            dat = files.get(cfg.with_suffix(".dat").name.casefold(), ())
            if len(files[cfg.name.casefold()]) != 1 or len(dat) != 1:
                self.unread_files.add(cfg.name)
                self._exclude(cfg.name, "ambiguous or missing component")
                continue
            record, frame = self.readComtrade.read_comtrade(cfg, dat_path=dat[0])
            if record is None or frame is None or frame.is_empty():
                self.unread_files.add(cfg.name)
                self._exclude(cfg.name, "unreadable or empty pair")
                continue
            if norm is not None:
                frame = norm.normalize_bus_signals(frame, cfg.stem, yes_prase="YES", is_print_error=verbose)
                if frame is None:
                    self._exclude(cfg.name, "normalization unavailable")
                    continue
            yield cfg, record, frame

    def _window(self, record):
        return int(record.cfg.sample_rates[0][0] / record.cfg.frequency) * self.number_periods

    def _write_frames(self, frames, csv_name, *, structure=False, simple=False):
        result = pl.concat(frames, how="diagonal") if frames else pl.DataFrame()
        if structure:
            result = self.structure_columns(result)
        if simple:
            self.get_simple_dataset(result.clone())
        result.write_csv(os.path.join(self.csv_path, csv_name))
        return result

    def create_csv(self, csv_name: str="dataset.csv", is_cut_out_area: bool=False, is_simple_csv: bool=False,
                   *, label_profile: LabelProfile | None = None) -> pl.DataFrame:
        """Preserve the historical ML column selection. Use position_csv for all channels."""
        if label_profile and is_simple_csv:
            raise ValueError("simple CSV requires historical ML projection")
        frames = []
        for cfg, record, raw in self._iter_records():
            frame = self.split_buses(raw, cfg.name, record, label_profile=label_profile)
            if frame.is_empty():
                self._exclude(cfg.name, "no matching bus")
                continue
            if is_cut_out_area:
                window = self._window(record)
                frame = self.cut_out_area(frame, window, window, label_profile=label_profile)
            frames.append(frame)
        return self._write_frames(frames, csv_name, structure=label_profile is None, simple=is_simple_csv)

    def _pdr_groups(self, frame):
        for group in frame.partition_by("file_name", maintain_order=True):
            signal = _pdr_signal(group)
            if signal is None:
                self._exclude(group["file_name"][0], "incomplete PDR")
                continue
            yield group.with_columns(signal.alias("rPDR PS"))

    def create_csv_for_PDR(self, csv_name="dataset.csv", signal_check_results_path="signal_check_results.csv",
                           norm_coef_file_path="norm_coef.csv", is_check_PDR=True,
                           is_cut_out_area=False, yes_prase="YES", is_print_error=False):
        """Apply the historical PDR selection before optional event cuts."""
        selected = None
        if is_check_PDR:
            checks = pl.read_csv(signal_check_results_path, schema_overrides={"filename": pl.String})
            # Preserve the first-row rule of the old per-file filter.
            checks = checks.unique(subset="filename", keep="first")
            selected = {name for name, flag in checks.select("filename", "contains_required_signals").iter_rows()
                        if str(flag).upper() == yes_prase}
        frames = []
        norm = NormOsc(norm_coef_file_path=norm_coef_file_path)
        for cfg, record, raw in self._iter_records(selected=selected, norm=norm, verbose=is_print_error):
            frame = self.split_buses_for_PDR(raw, cfg.name, record)
            if frame is None or frame.is_empty():
                self._exclude(cfg.name, "no matching bus")
                continue
            if is_check_PDR and is_cut_out_area:
                window = self._window(record)
                frame = self.cut_out_area_for_PDR(frame, window, window)
            elif is_check_PDR:
                groups = list(self._pdr_groups(frame))
                if not groups:
                    continue
                frame = pl.concat(groups)
            if not frame.is_empty():
                frames.append(frame)
        return self._write_frames(frames, csv_name)

    def create_csv_for_SPEF(self, csv_name: str="dataset_spef.csv",
                            signal_check_results_path: str | Path="find_oscillograms_with_spef.csv",
                            norm_coef_file_path: str | Path="norm_coef.csv",
                            is_cut_out_area: bool=False, is_print_error: bool=False, *,
                            label_profile: LabelProfile | None=None) -> pl.DataFrame:
        """Select listed SPEF buses. Only the historical mode applies the 19-field filter."""
        checks = pl.read_csv(signal_check_results_path, schema_overrides={"filename": pl.String})
        selected = {}
        for name, bus in checks.select("filename", "file_name_bus").iter_rows():
            if label_profile and bus not in {f"{name}_Bus {b}" for b in self.uses_buses}:
                raise ValueError(f"SPEF group outside uses_buses: {bus}")
            selected.setdefault(name, set()).add(bus)
        pending = {bus for buses in selected.values() for bus in buses} if label_profile else set()
        frames = []
        norm = NormOsc(norm_coef_file_path=norm_coef_file_path)
        for cfg, record, raw in self._iter_records(selected=selected, norm=norm, verbose=is_print_error):
            if label_profile:
                frame = self._split_sections(raw, cfg.name, record, pdr=False,
                                             label_profile=label_profile, selected=selected[cfg.stem])
            else:
                frame = self.split_buses(raw, cfg.name, record)
                if not frame.is_empty():
                    frame = frame.filter(pl.col("file_name").is_in(sorted(selected[cfg.stem])))
            if frame.is_empty():
                self._exclude(cfg.name, "no matching SPEF bus")
                continue
            if label_profile:
                pending.difference_update(frame["file_name"].unique())
            frames.append(frame if label_profile else self._process_signals_for_SPEF(frame))
        if pending:
            raise ValueError(f"missing selected SPEF groups: {sorted(pending)}")
        return self._write_frames(frames, csv_name)

    def _process_signals_for_PDR(self, buses_df, is_print_error = False, is_check_PDR = True):
        """Обработка аналоговых сигналов: выбор шинных сборок или кабельных линий, расчет Ib."""
        
        u_bb_names = {"UA BB", "UB BB", "UC BB"}
        u_cl_names = {"UA CL", "UB CL", "UC CL"}
        # i_names = {"IA", "IB", "IC"}
        # pdr_PS_names = {"PDR PS"}
        
        # Список для накопления обработанных групп
        processed_groups = []
        
        # Группировка по имени файла
        for group_df in buses_df.partition_by("file_name", maintain_order=True):
            file_name = group_df["file_name"][0]
            
            # 1. Определяем источник напряжения из первой строки группы
            row0 = group_df.row(0, named=True)
            
            has_bb = all(col in group_df.columns for col in u_bb_names)
            has_cl = all(col in group_df.columns for col in u_cl_names)
            
            use_bb = has_bb and all(row0.get(col) is not None for col in u_bb_names)
            use_cl = has_cl and all(row0.get(col) is not None for col in u_cl_names)

            if use_bb:
                # Используем шинные сборки
                group_df = group_df.with_columns([
                    pl.col("UA BB").alias("UA"),
                    pl.col("UB BB").alias("UB"),
                    pl.col("UC BB").alias("UC")
                ])
            elif use_cl:
                # Используем кабельные линии
                group_df = group_df.with_columns([
                    pl.col("UA CL").alias("UA"),
                    pl.col("UB CL").alias("UB"),
                    pl.col("UC CL").alias("UC")
                ])
            else:
                if is_print_error:
                    print(f"Предупреждение: фазные напряжения A/B/C не найдены в {file_name}.")
                return None

            # 2. Фазные токи: IA и IC копируются напрямую, если столбцы присутствуют
            if row0.get("IA") is None or row0.get("IC") is None:
                if is_print_error:
                    print(f"Предупреждение: фазные токи A/C не найдены в {file_name}.")
                return None

            # 3. Фазный ток B: если столбец "IB" существует и значение не NaN, используем его,
            # иначе вычисляем как -(IA + IC), если IA и IC заданы.
            if "IB" in group_df.columns:
                group_df = group_df.with_columns(
                    pl.when(pl.col("IB").is_null())
                    .then(-(pl.col("IA") + pl.col("IC")))
                    .otherwise(pl.col("IB"))
                    .alias("IB_proc")
                )
            else:
                group_df = group_df.with_columns(
                    (-(pl.col("IA") + pl.col("IC"))).alias("IB_proc")
                )

            if is_check_PDR:
                signal = _pdr_signal(group_df)
                if signal is None:
                    continue
                group_df = group_df.with_columns(signal.cast(pl.Int32).alias("PDR_proc"))

                # Выбираем необходимые столбцы и переименовываем временные столбцы
                processed_group = group_df.select(["file_name", "UA", "UB", "UC", "IA", "IB_proc", "IC", "PDR_proc"]).rename(
                    {"IB_proc": "IB", "PDR_proc": "rPDR PS"}
                )
            else: # Без сигналов PDR
                processed_group = group_df.select(["file_name", "UA", "UB", "UC", "IA", "IB_proc", "IC"]).rename(
                    {"IB_proc": "IB"}
                )
            processed_groups.append(processed_group)
        
        # Объединяем все группы в итоговый DataFrame
        if len(processed_groups) > 0:
            signal_for_PDR_df = pl.concat(processed_groups, how="diagonal")
            return signal_for_PDR_df
        else:
            return None
        
    # TODO: подумать об унификации данной вещи, пока это локальная реализация
    def _process_signals_for_SPEF(
        self, buses_df: pl.DataFrame, is_print_error: bool = False
    ) -> pl.DataFrame:
        """Сохранить исторический набор SPEF в порядке столбцов входной таблицы."""
        signals = {"file_name", *self.ml_all}
        for phase in "ABCN":
            signals.update((f"I{phase}", f"U{phase} BB", f"U{phase} CL"))
        return buses_df.select([col for col in buses_df.columns if col in signals])

    def create_one_df(self, file_path, file_name) -> pl.DataFrame:
        """
        Функция преобразования одного файла Comtrade в pd.DataFrame().

        Аргументы:
            file_path (str): путь к файлу comtrade.
            file_name (str): имя файла comtrade.
            
        Возвращает:
            pd.DataFrame: DataFrame файла comtrade.
        """
        record, frame = self.readComtrade.read_comtrade(file_path)
        if record is None or frame is None or frame.is_empty():
            self.unread_files.add(file_name)
            self._exclude(file_name, "unreadable or empty pair")
            return pl.DataFrame()
        return self.split_buses(frame, file_name, record)

    def split_buses(self, raw_df: pl.DataFrame, file_name: str, record: Comtrade | None=None,
                    *, label_profile: LabelProfile | None=None) -> pl.DataFrame:
        return self._split_sections(raw_df, file_name, record, pdr=False, label_profile=label_profile)

    def split_buses_for_PDR(self, raw_df, file_name, record=None):
        return self._split_sections(raw_df, file_name, record, pdr=True)

    def _split_sections(self, raw_df: pl.DataFrame, file_name: str, record: Comtrade | None,
                        *, pdr: bool, label_profile: LabelProfile | None=None,
                        selected: set[str] | None=None) -> pl.DataFrame:
        """Keep physical analog duplicates using the reader's position map only."""
        groups = dict(self.analog_names_dict)
        if label_profile:
            if (record is None or record.total_samples != raw_df.height or "Time" not in raw_df.columns
                    or not np.array_equal(raw_df["Time"].to_numpy(),record.time)):
                raise ValueError("ML projection requires a complete aligned record")
            indexed = label_profile.index(record)
            for number in indexed:
                group = f"{file_name[:-4]}_Bus {number}"
                if selected is not None and group not in selected:
                    continue
                if number not in self.uses_buses:
                    raise ValueError(f"ML group outside uses_buses: {group}")
                groups.setdefault(f"Bus {number}", set())
        digital_columns = set()
        aliases = {column: column for column in raw_df.columns}
        if hasattr(record, "dataframe_channel_map"):
            for (kind, pos), column in record.dataframe_channel_map().items():
                if kind == "A" and column in aliases:
                    aliases[column] = record.analog_channel_ids[pos-1]
                elif label_profile and kind=="D":
                    digital_columns.add(column)
        # Normalize separators for lookup only. Never run the raw dictionary again.
        for column, name in aliases.items():
            if re.fullmatch(r"\s*[IU]\s*\|\s*(?:Bus|BusBar|CableLine)-\d+\s*\|\s*phase:\s*[ABCN]{1,2}\s*", name):
                aliases[column] = re.sub(r"\s*:\s*", ": ", re.sub(r"\s*\|\s*", " | ", name.strip()))
        # The distributed JSON has no common section. Keep it separate from 1 and 2.
        common = {name for name in aliases.values() if re.fullmatch(
            r"(?:I \| Bus-0 \| phase: [ABCN]|U \| (?:CableLine|BusBar)-0 \| phase: (?:AB|BC|CA|[ABCN]))", name)}
        if common:
            groups["Bus 0"] = common.union(groups.get("Bus 0", ()))
        frames = []
        for bus, names in groups.items():
            labels = set()
            match = re.fullmatch(r"Bus (\d+)", bus)
            group = file_name[:-4] + "_" + bus
            projected = None
            if label_profile:
                if selected is not None and group not in selected:
                    continue
                if not match or match[1] not in self.uses_buses:
                    continue
                projected = label_profile._selection(record,group,indexed.get(match[1],{})).project()
            elif match and match[1] in self.uses_buses:
                labels = self.get_PDR_signals(match[1]) if pdr else self.get_ml_signals(match[1])
            columns = [c for c in raw_df.columns if c not in digital_columns and (aliases.get(c,c) in names or c in labels)]
            if not columns and (projected is None or not projected.width):
                continue
            lookup = {}
            occupied = set(columns)
            for c in columns:
                if aliases[c] in names and aliases[c] not in occupied:
                    lookup[c] = aliases[c]
                    occupied.add(aliases[c])
            section = raw_df.select(columns).rename(lookup)
            if projected is not None and projected.width:
                section = section.hstack(projected) if columns else projected
            if label_profile:
                # Индекс в полном массиве ридера до выделения событий, начиная с нуля.
                section = section.with_columns(pl.int_range(0, pl.len(),dtype=pl.Int64).alias("sample"))
            section = section.with_columns(pl.lit(group).alias("file_name"))
            # Extra channels retain the unique technical column from dataframe_channel_map.
            frames.append(self.rename_bus_columns(section, is_use_ML=not pdr and label_profile is None, is_use_discrete=pdr,
                                                   analog_names=names))
        return pl.concat(frames, how="diagonal") if frames else pl.DataFrame()

    def get_bus_names(self, analog=True, discrete=False):
        """
        Эта функция создает словарь аналоговых и дискретных имен
        для каждой шины.

        Аргументы:
            discrete (bool): False - только аналоговые имена.

        Возвращает:
            dict: словарь аналоговых и дискретных имен для каждой шины.
        """
        bus_names = dict()
        if analog:
            for bus in self.analog_names.keys():
                bus_names[bus] = set()
                for v in self.analog_names[bus].values():
                    bus_names[bus] = bus_names[bus].union(v)
        if discrete:
            for bus in self.discrete_names.keys():
                if bus not in bus_names:
                    bus_names[bus] = set()
                for v in self.discrete_names[bus].values():
                    bus_names[bus] = bus_names[bus].union(v)
        return bus_names

    def get_all_names(self,):
        """
        Эта функция создает набор всех аналоговых и дискретных имен.

        Возвращает:
            set: набор всех аналоговых и дискретных имен.
        """
        all_names = set()
        buses_names = self.get_bus_names(discrete=True)
        for bus, names in buses_names.items():
            all_names = all_names.union(names)
        return all_names

    def rename_raw_columns(self, raw_df):
        # TODO: вероятно, устарело в текущей реализации. Проверьте, будет ли вызываться хотя бы один раз.
        """
        Эта функция переименовывает столбцы в необработанном DataFrame.

        Аргументы:
            raw_df (pandas.DataFrame): DataFrame необработанного файла comtrade.

        Возвращает:
            pandas.DataFrame: DataFrame с переименованными столбцами.
        """
        raw_columns_to_rename = {'Mlsignal_2_2_1_1': 'MLsignal_2_2_1_1',
                                 'Mlsignal_12_2_1_1': 'MLsignal_12_2_1_1',
                                 'Mlsignal_2_3': 'MLsignal_2_3'}
        return raw_df.rename(raw_columns_to_rename)

    def rename_bus_columns(self, bus_df, is_use_ML=True, is_use_discrete=False, analog_names=None):
        """
        Эта функция переименовывает столбцы в DataFrame шины.

        Аргументы:
            buses_df (pandas.DataFrame): DataFrame с одной шиной.

        Возвращает:
            pandas.DataFrame: DataFrame с переименованными столбцами.
        """
        bus_columns_to_rename = {}

        # Генерируем переименование для сигналов ML
        if is_use_ML:
            for i_bus in self.uses_buses:
                ml_signals = self.get_ml_signals(i_bus)
                for signal in ml_signals:
                    new_name = signal.replace(f'MLsignal_{i_bus}_', 'ML_')
                    bus_columns_to_rename[signal] = new_name
        
        # Генерируем переименование для аналоговых сигналов
        groups = self.analog_names_dict.values() if analog_names is None else (analog_names,)
        for names in groups:
            for name in names:
                if 'I | Bus' in name:
                    phase = name.split(': ')[-1]
                    if (phase == 'B' and not self.uses_CT_B) or (phase == 'N' and not self.uses_CT_zero):
                        continue
                    bus_columns_to_rename[name] = f'I{phase}'
                    
                elif self.use_VT_BB and 'U | BusBar' in name:
                    phase = name.split(': ')[-1]
                    if (((phase == 'A' or phase == 'B' or phase == 'C') and not self.uses_VT_ph) or 
                        ((phase == 'AB' or phase == 'BC' or phase == 'CA') and not self.uses_VT_iph) or
                         (phase == 'N' and not self.uses_VT_zero)):
                        continue
                    bus_columns_to_rename[name] = f'U{phase} BB'
                    
                elif self.use_VT_CL and 'U | CableLine' in name:
                    phase = name.split(': ')[-1]
                    if (((phase == 'A' or phase == 'B' or phase == 'C') and not self.uses_VT_ph) or 
                        ((phase == 'AB' or phase == 'BC' or phase == 'CA') and not self.uses_VT_iph) or
                         (phase == 'N' and not self.uses_VT_zero)):
                        continue 
                    bus_columns_to_rename[name] = f'U{phase} CL'
        
        # Генерируем переименование для дискретных сигналов
        if is_use_discrete:
            for bus, names in self.discrete_names_dict.items():
                for name in names:
                    if self.use_PDR and 'PDR | Bus' in name:
                        phase = name.split(': ')[-1]
                        bus_columns_to_rename[name] = f'rPDR {phase}'
                    elif self.use_PDR and 'PDR_ideal | Bus' in name:
                        phase = name.split(': ')[-1]
                        bus_columns_to_rename[name] = f'iPDR {phase}' 
                   
        # TODO: сигналы I_raw, U_raw, I|dif-1, I | braking-1 не учитываются

        return bus_df.rename({c: bus_columns_to_rename[c] for c in bus_df.columns if c in bus_columns_to_rename})
    
    def check_columns(self, raw_df):
        """проверка на наличие неизвестных столбцов (только логирование, без выброса исключений)"""
        ml_signals = set()
        for i_bus in self.uses_buses:
            ml_signals.update(self.get_ml_signals(i_bus))

        all_names = self.all_names.union(ml_signals)
        columns = raw_df.columns
        unknown_columns = []
        for c in columns:
            if c not in all_names:
                unknown_columns.append(c)
        
        # Просто логируем неизвестные столбцы без выброса исключения
        if unknown_columns:
            pass  # Молча пропускаем неизвестные столбцы (например, 'Time' при построении графиков)

    def get_ml_signals(
        self,
        i_bus: str | int,
        use_operational_switching: bool = True,
        use_abnormal_event: bool = True,
        use_emergency_event: bool = True,
    ) -> set[str]:
        """Развернуть короткие имена из общего перечня для одной конкретной шины."""
        # FIXME: переписать так, чтобы он записывался в самом начале и считался 1 раз, а не при каждом запросе
        categories = (
            (use_operational_switching, self.ml_opr_swch),
            (use_abnormal_event, self.ml_abnorm_evnt),
            (use_emergency_event, self.ml_emerg_evnt),
        )
        return {
            f"MLsignal_{i_bus}_{name.removeprefix('ML_')}"
            for enabled, names in categories if enabled
            for name in names
        }

    def get_PDR_signals(self, i_bus):
        """
        Эта функция возвращает набор сигналов ML для данной шины.

        Аргументы:
            i_bus (str): номер шины.

        Возвращает:
            set: набор PDR для сигналов ML для данной шины.
        """

        ml_signals = {
            #--- Рабочие переключения ---
            f'PDR | Bus-{i_bus} | phase: A',
            f'PDR | Bus-{i_bus} | phase: B',
            f'PDR | Bus-{i_bus} | phase: C',
            f'PDR | Bus-{i_bus} | phase: PS',
            f'PDR_ideal | Bus-{i_bus} | phase: A',
            f'PDR_ideal | Bus-{i_bus} | phase: B',
            f'PDR_ideal | Bus-{i_bus} | phase: C',
            f'PDR_ideal | Bus-{i_bus} | phase: PS',
        }

        return ml_signals
    
    def get_short_names_ml_signals(self, use_operational_switching: bool =True, use_abnormal_event: bool = True, use_emergency_event: bool = True) -> list:
        """
        Эта функция возвращает набор коротких имен сигналов ML для (без i_bus).

        Аргументы:
            use_operational_switching (bool): включать сигналы оперативного переключения.
            use_abnormal_event (bool): включать сигналы анормальных событий.
            use_emergency_event (bool): включать сигналы аварийных событий.

        Возвращает:
            list: список сигналов ML для данной шины.
        """
        # FIXME: переписать так, чтобы он записывался в самом начале и считался 1 раз, а не при каждом запросе

        ml_operational_switching = [
            #--- Рабочие переключения ---
            'ML_1',      # Рабочее переключение, без уточнения
            'ML_1_1',    # Оперативное включение, без уточнения
            'ML_1_1_1',  # Пуск двигателя, пуск двигателя
            'ML_1_2'    # Оперативное отключение, без уточнения
        ]
        ml_abnormal_event = [
            # --- Анормальные события
            'ML_2',      # Аномалия, без уточнения
            'ML_2_1',    # Однофазное замыкание на землю, без уточнения
            'ML_2_1_1',  # Устойчивое однофазное замыкание на землю
            'ML_2_1_2',  # Устойчивое затухающее однофазное замыкание на землю с редкими пробоями
            'ML_2_1_3',  # Дуговое прерывистое однофазное замыкание на землю
            'ML_2_2',    # Затухающие колебания от аварийных процессов
            'ML_2_3',    # Просадка напряжения
            'ML_2_3_1',  # Просадка напряжения при пуске двигателя
            'ML_2_4',    # Колебания тока, без уточнения
            'ML_2_4_1',  # Колебания тока при пуске двигателя
            'ML_2_4_2'  # Колебания тока от частотно-регулируемых двигателей
            ]

        ml_emergency_event = [
            # --- Аварийные события ----
            'ML_3',      # Аварийные события, без уточнения
            'ML_3_1',    # Авария из-за неправильной работы устройства, без уточнения
            'ML_3_2',    # Неисправность терминала
            'ML_3_3'     # Замыкание на землю без уточнения фаз. Двухфазное — ML_3_3_2 (v2.6).
        ]
        
        ml_signals = []
        if use_operational_switching:
            ml_signals.extend(ml_operational_switching)
        if use_abnormal_event:
            ml_signals.extend(ml_abnormal_event)
        if use_emergency_event:
            ml_signals.extend(ml_emergency_event)
        
        return ml_signals, ml_operational_switching, ml_abnormal_event, ml_emergency_event


    def get_short_names_ml_analog_signals(self) -> list:
        """
        Эта функция возвращает набор коротких имен аналоговых сигналов ML для (без i_bus).

        Аргументы:

        Возвращает:
            list: набор сигналов ML для данной шины.
        """

        ml_current = [
            'IA', 'IB', 'IC', 'IN'
        ]
        ml_votage_BB = [
             'UA BB', 'UB BB', 'UC BB', 'UN BB', 'UAB BB', 'UBC BB', 'UCA BB',
        ]
        ml_votage_CL = [
             'UA CL', 'UB CL', 'UC CL', 'UN CL', 'UAB CL', 'UBC CL', 'UCA CL',
        ]  
        # TODO: сигналы I_raw, U_raw, I|dif-1, I | braking-1 не учитываются
        
        ml_signals = []
        ml_signals.extend(ml_current)
        ml_signals.extend(ml_votage_BB)
        ml_signals.extend(ml_votage_CL)
        
        return ml_signals

    def cut_out_area(self, buses_df: pl.DataFrame, samples_before: int, samples_after: int,
                     *, label_profile: LabelProfile | None=None) -> pl.DataFrame:
        """Keep windows around active ML labels, or the unnumbered centre slice."""
        if label_profile:
            label_profile.check_columns(buses_df.columns)
            if "sample" in buses_df.columns:
                buses_df = numeric_samples(buses_df)
        fields = label_profile.fields if label_profile else self.ml_all
        labels = [pl.col(name) == 1 for name in fields if name in buses_df.columns]
        groups = []
        for group in buses_df.partition_by("file_name", maintain_order=True):
            if label_profile:
                if "sample" in group.columns:
                    check_sample_step(group)
                active = np.zeros(group.height,dtype=bool)
                observed = False
                for name in fields:
                    if name not in group.columns:
                        continue
                    values = classify_label(group[name]).to_numpy()
                    if (values == -2).any():
                        raise ValueError(f"{group['file_name'][0]}: invalid ML values in {name}")
                    observed |= bool((values >= 0).any())
                    active |= values == 1
                if not observed:
                    raise ValueError(f"{group['file_name'][0]}: no observed ML fields for window selection")
                hits = np.flatnonzero(active)
            else:
                hits = (group.select(pl.any_horizontal(labels).fill_null(False)).to_series().arg_true().to_numpy()
                        if labels else np.empty(0, dtype=np.int64))
            groups.append(_windows(group, hits, samples_before, samples_after, number_empty=False))
        return pl.concat(groups) if groups else pl.DataFrame()

    def cut_out_area_for_PDR(self, buses_df: pl.DataFrame, samples_before: int, samples_after: int) -> pl.DataFrame:
        """Keep both PDR edges. A complete source with no edges retains event zero."""
        groups = []
        for group in self._pdr_groups(buses_df):
            signal = group["rPDR PS"]
            hits = (signal != signal.shift(1, fill_value=False)).arg_true().to_numpy()
            group = group.drop(["rPDR A", "rPDR B", "rPDR C"], strict=False)
            groups.append(_windows(group, hits, samples_before, samples_after, number_empty=True))
        return pl.concat(groups) if groups else pl.DataFrame()

    def get_simple_dataset(self, dataset_df: pl.DataFrame, csv_name='dataset_simpl.csv'):
        """ 
        Создание новых столбцов для упрощенной версии. Формируется только 4 группы сигналов:
        1) Оперативные переключения
        2) Анормальные события
        3) Аварийные события
        4) Нормальные (без событий)
        """
        column_names = set(dataset_df.columns)
        ml_opr_swch = set(self.ml_opr_swch).intersection(column_names)
        ml_abnorm_evnt = set(self.ml_abnorm_evnt).intersection(column_names)
        ml_emerg_evnt = set(self.ml_emerg_evnt).intersection(column_names)
        ml_all = ml_opr_swch.union(ml_abnorm_evnt).union(ml_emerg_evnt)
        
        if ml_emerg_evnt:
            dataset_df = dataset_df.with_columns(
                pl.when(pl.any_horizontal(list(ml_emerg_evnt)))
                .then(pl.lit("1"))
                .otherwise(pl.lit(""))
                .alias("emerg_evnt")
            )
        else:
            dataset_df = dataset_df.with_columns(pl.lit("").alias("emerg_evnt"))

        if ml_abnorm_evnt:
            dataset_df = dataset_df.with_columns(
                pl.when(pl.any_horizontal(list(ml_abnorm_evnt)))
                .then(pl.lit("1"))
                .otherwise(pl.lit(""))
                .alias("abnorm_evnt")
            )
        else:
            dataset_df = dataset_df.with_columns(pl.lit("").alias("abnorm_evnt"))
            
        dataset_df = dataset_df.with_columns(
            pl.when(pl.col("emerg_evnt") == "1")
            .then(pl.lit(""))
            .otherwise(pl.col("abnorm_evnt"))
            .alias("abnorm_evnt")
        )
        
        if ml_all:
            dataset_df = dataset_df.with_columns(
                pl.when(pl.any_horizontal(list(ml_all)))
                .then(pl.lit(""))
                .otherwise(pl.lit(1))
                .alias("normal")
            )
        else:
            dataset_df = dataset_df.with_columns(pl.lit(1).alias("normal"))

        dataset_df = dataset_df.with_columns(
            pl.when((pl.col("abnorm_evnt") == "1") | (pl.col("emerg_evnt") == "1"))
            .then(pl.lit(""))
            .otherwise(pl.lit(1))
            .alias("no_event")
        )
        
        # Удаляем сигналы ML
        dataset_df = dataset_df.drop(list(ml_all))
        
        dataset_df.write_csv(os.path.join(self.csv_path, csv_name))

    def structure_columns(self, dataset_df: pl.DataFrame) -> pl.DataFrame:
        """
        Эта функция переструктурирует столбцы набора данных для более простого анализа.
        """
        # TODO: некоторые имена могут отсутствовать, поэтому подумайте об их обработке.
        # Укажите желаемый порядок столбцов
        desired_order = ["file_name"]
        desired_order.extend(self.get_short_names_ml_analog_signals())
        desired_order.extend(self.get_short_names_ml_signals()[0])
        desired_order.extend(["opr_swch", "abnorm_evnt", "emerg_evnt", "normal"])
        
        # Проверяем, существует ли каждый столбец в желаемом порядке в DataFrame
        existing_columns = [col for col in desired_order if col in dataset_df.columns]

        # Переупорядочиваем столбцы DataFrame на основе существующих столбцов
        dataset_df = dataset_df.select(existing_columns)
        
        return dataset_df
