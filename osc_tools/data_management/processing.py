import os
from pathlib import Path
import hashlib
import datetime
import json
import csv
from tqdm import tqdm

from osc_tools.io.comtrade_pair import pair_paths, parse_cfg, prepare_one
from osc_tools.io.inventory import inventory, inspect_file, system_path

# Этот файл содержит функции для общей обработки файлов осциллограмм,
# такие как удаление конфиденциальной информации и группировка.

def deleting_confidential_information_in_all_files(source_dir: str) -> None:
    """
    Выявляет и обрабатывает конфиденциальную информацию в файлах ".cfg" в указанном исходном каталоге,
    а также переименовывает файлы с расширением .cfg в .data.

    Функция ищет файлы ".cfg" в заданном каталоге, пытается определить их кодировку (utf-8, windows-1251 или ОЕМ 866)
    и собирает пути к файлам с потенциальной конфиденциальной информацией.
    Она сохраняет список защищенных файлов и любых ошибок обработки в файл 'protected_files.txt' в исходном каталоге.

    Args:
        source_dir (str): каталог, содержащий файлы .cfg для проверки конфиденциальной информации.

    Returns:
        None
    """
    protected_files = []
    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Удаление конфиденциальной информации") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                if file.endswith(".cfg"):
                    file_path = os.path.join(root, file)
                    # TODO: для определения кодировки и пересохранения файла в utf-8 нужно создать отдельную функцию
                    try:
                        _deleting_confidential_information_in_one_file(file_path, root, 'utf-8')
                    except Exception as e:
                        try:
                            _deleting_confidential_information_in_one_file(file_path, root, 'windows-1251')
                        except Exception as e:
                            try:
                                _deleting_confidential_information_in_one_file(file_path, root, 'ОЕМ 866') # ОЕМ - русский
                            except Exception as e:
                                protected_files.append(file_path)
                                protected_files.append(f"Произошла ошибка при обработке файла cfg: {e}")
    with open(os.path.join(source_dir, 'protected_files.txt'), 'w') as file:
        file.write('\n'.join(protected_files))

def _deleting_confidential_information_in_one_file(file_path: str, root: str, encoding_name: str) -> None:
    """
    Функция считывает содержимое файла. cfg выполняет коррекцию кодировки,
    удаляет локальную информацию, обновляет определенные строки, вычисляет хеш данных и
    переименовывает файлы .cfg и соответствующие файлы .dat на основе вычисленного хеша.

    Args:
        file_path (str): путь к файлу .cfg.
        root (str): путь к корневому каталогу.
        encoding_name (str): формат кодировки, используемый для чтения файла.

    Returns:
        None
    """
    with open(file_path, 'r', encoding=encoding_name) as file:
        lines = file.readlines()
        # Удаление информации о локальной информации в файле cfg
        parts = lines[0].split(',')
        if len(parts) >= 2:
            lines[0] = ",," + parts[-1].strip() + "\n"
        # чтение количества сигналов
        signals, analog_signals, digital_signals = lines[1].split(',')
        signals = int(signals)
        new_date = '01/01/0001, 01:01:01.000000\n'
        # FIXME: Неправильно определяется точка при наличии нескольких частот дискретизации.
        if len(lines) > signals + 5:
            lines[signals + 5] = new_date
        if len(lines) > signals + 6:
            lines[signals + 6] = new_date

    with open(file_path, 'w', encoding='utf-8') as file:
        for line in lines:
            file.write(line)
    dat_file_path = file_path[:-4] + ".dat"
    with open(dat_file_path, 'rb') as file:
        file_hash = hashlib.md5(file.read()).hexdigest()
    os.rename(file_path, os.path.join(root, file_hash + '.cfg'))
    os.rename(dat_file_path, os.path.join(root, file_hash + '.dat'))


def date_of_change_replacement(source_dir: str) -> None:
    """
    Функция проходит по всем файлам в этом каталоге и устанавливает время модификации каждого файла на текущую дату и время.

    Args:
        source_dir (str): каталог, содержащий файлы для обновления.

    Returns:
        None
    """
    current_date = datetime.datetime.now()

    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Удаление конфиденциальной информации") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for filename in files:
                pbar.update(1)
                file_path = os.path.join(root, filename)
                file_stat = os.stat(file_path)
                os.utime(file_path, times=(file_stat.st_atime, current_date.timestamp()))


def _frequencies(cfg, threshold):
    if cfg.sections != 1 or not 0 <= threshold <= 0.5:
        return (0, 0)
    values = cfg.network, cfg.rates[0][0]
    if any(round(v) <= 0 or (v != round(v) and abs(v-round(v)) >= threshold) for v in values):
        return (0, 0)
    return tuple(round(v) for v in values)


def extract_frequencies(file_path: str, threshold: float = 0.1, isPrintMessege: bool = False) -> tuple:
    """Return a positive integer pair or the legacy missing-input sentinel (0, 0)."""
    try:
        return _frequencies(parse_cfg(Path(file_path).read_bytes()), threshold)
    except (OSError, ValueError) as exc:
        if isPrintMessege:
            print(type(exc).__name__)
        return (0, 0)


def frequency_inventory(source_dir, threshold=0.1, *, hashes=False, allow_cp1251=False):
    """Yield private per-occurrence decisions. Never infer frequencies from directories."""
    root = system_path(source_dir)
    for event in inventory(root, {"hashes": hashes}, hash_kinds={"pair"}):
        if event["event"] == "error":
            yield dict(status=event["error"], path=event["path"])
            continue
        if event["event"] != "group" or event["kind"] != "pair":
            continue
        parts = event["components"]
        if not event["complete"]:
            yield dict(status=event["status"], path=parts[0]["path"])
            continue
        roles = {part["role"]: part for part in parts}
        cfg, dat = roles[".cfg"], roles[".dat"]
        item = dict(path=cfg["path"], dat=dat["path"], status="ready")
        try:
            raw = (root / cfg["path"]).read_bytes()
            if hashes and hashlib.sha256(raw).hexdigest() != cfg["sha256"]:
                yield dict(item, status="changed")
                continue
            try:
                info = parse_cfg(raw)
            except UnicodeDecodeError:
                if not allow_cp1251 or raw.startswith(b"\xef\xbb\xbf"):
                    raise
                info = parse_cfg(raw, "cp1251")
                item["encoding"] = "cp1251"
        except UnicodeDecodeError:
            item["status"] = "encoding"
        except ValueError:
            item["status"] = "structure"
        except OSError:
            item["status"] = "io"
        else:
            network, rate = _frequencies(info, threshold)
            item.update(network=network, rate=rate, sections=info.sections)
            if not info.sections:
                item["status"] = "zero_rates"
            elif info.sections > 1:
                item["status"] = "multiple_rates"
            elif not rate:
                item["status"] = "non_integer"
            if hashes:
                item["md5"] = dat["md5"]
        yield item


def grouping_by_sampling_rate_and_network(source_dir: str, threshold: float = 0.1,
                                          isPrintMessege: bool = False, *, destination=None, allow_cp1251=False):
    """Plan by default. An explicit disjoint destination stages closed copies only."""
    source = system_path(source_dir).resolve(strict=True)
    if destination is not None:
        target = system_path(destination).resolve()
        if target.is_relative_to(source) or source.is_relative_to(target):
            raise ValueError("overlapping roots")
        target.mkdir(parents=True, exist_ok=False)
    decisions = []
    for row in frequency_inventory(source, threshold, allow_cp1251=allow_cp1251):
        if destination is not None and row["status"] == "ready":
            folder = target / f"f_network = {row['network']} and f_rate = {row['rate']}"
            folder.mkdir(exist_ok=True)
            try:
                report = prepare_one(source / row["path"], "closed", folder,
                                     encoding=row.get("encoding", "utf-8-sig"))
                row.update(status="copied", output=str(report["output"].relative_to(target)))
            except FileExistsError:
                row["status"] = "collision"
            except (ValueError, OSError) as exc:
                row["status"] = type(exc).__name__
        if isPrintMessege:
            print(row["status"])
        decisions.append(row)
    return decisions


def combining_json_hash_table(source_dir: str, encoding: str = 'utf-8') -> None:
    """
    !!ВНИМАНИЕ!!
    Стоит использовать "hash_table" только для объединения файлов. Функция объединяет json-файлы с уникальными именами осциллограмм

    Args:
        source_dir (str): каталог, содержащий файлы для обновления.

    Returns:
        None
    """
    combine_hash_table = {}
    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Объединение хеш-таблицы json") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                if file.lower().endswith(".json"):
                    try:
                        path = os.path.join(root, file)
                        with open(path, 'r', encoding=encoding) as f:
                            hash_table = json.load(f)
                            for key, value in hash_table.items():
                                if key not in combine_hash_table:
                                    combine_hash_table[key] = value
                    except:
                        print("Не удалось прочитать hash_table из файла JSON")

    try:
        combine_hash_table_file_path = os.path.join(source_dir, 'combine_hash_table.json')
        with open(combine_hash_table_file_path, 'w') as f:
            json.dump(combine_hash_table, f)
    except:
        print("Не удалось сохранить new_hash_table в файл JSON")

def detect_date(file_path: str, root: str, encoding_name: str, dict_all_dates=None):
    """Read start and trigger separately. Keep conflicting CFG dates out of a flat MD5 index."""
    path = Path(file_path)
    if root and not path.resolve().is_relative_to(Path(root).resolve()):
        raise ValueError("outside root")
    cfg_path, dat_path = pair_paths(path)
    cfg = parse_cfg(cfg_path.read_bytes(), encoding_name)
    dates = {"delay_ns": cfg.delay_ns}
    for offset, key in enumerate(("start_date", "trigger_date")):
        date, time = cfg.lines[cfg.start_row+offset].strip().split(",")
        day, month, year = date.strip().split("/")
        if cfg.revision == "1991":
            day, month = month, day
        hour, minute, second = time.strip().split(":")
        dates[key] = dict(year=year, month=month, day=day, hour=hour, minute=minute, second=second)
    if dict_all_dates is not None:
        item = inspect_file(dat_path, hashes=True)
        if "error" in item:
            raise OSError("unstable or unreadable DAT")
        key = item["md5"]
        if key in dict_all_dates and dict_all_dates[key] != dates:
            raise ValueError("conflicting dates under one DAT key")
        dict_all_dates[key] = dates
    return dates


def process_dat_files(root_dir, output_csv):
    """Write the legacy five-column private CSV from complete local inventory pairs."""
    if Path(output_csv).suffix.lower() != ".csv":
        raise ValueError("expected CSV output")
    rejected = []
    number = 0
    with open(output_csv, "x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(["Номер", "Частота сети", "Частота дискретизации", "Имя файла", "Хеш"])
        for row in frequency_inventory(root_dir, hashes=True):
            if row["status"] != "ready":
                rejected.append(row)
                continue
            number += 1
            writer.writerow([number, row["network"], row["rate"], Path(row["dat"]).name, row["md5"]])
    return rejected
