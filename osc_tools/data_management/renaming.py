import os
import csv
import re
import warnings
from collections import Counter
from tqdm import tqdm

from osc_tools.data_management.channel_phases import phase_field_from_name, phase_from_name
from osc_tools.data_management.voltage_review import (
    LINE_PHASES, incomplete_voltages, ordered_input_voltages, voltage_name,
)


def audit_analog_templates(rows):
    """Yield CSV record number and review flags. Never infer edits from flags."""
    rows = list(rows)
    counts = Counter(row["Key"] for row in rows)
    equivalents = {}
    letters = str.maketrans("АВС", "ABC")
    for row in rows:
        key = row["Key"].upper().translate(letters).replace(" ", "")
        equivalents.setdefault(key, set()).add(row["universal_code"])
    for number, row in enumerate(rows, 2):
        key, code = row["Key"], row["universal_code"]
        name, sep, field = key.partition(" | phase:")
        flags = []
        if not sep or not name or " " in name or " " in field:
            flags.append("key_format")
        if counts[key] > 1:
            flags.append("duplicate_key")
        if len(equivalents[key.upper().translate(letters).replace(" ", "")]) > 1:
            flags.append("similar_keys")
        if code in ("-", "?"):
            yield number, flags
            continue
        phase = phase_from_name(code)
        parts = [s.strip() for s in code.split("|")]
        if len(parts) != 3 or not phase:
            flags.append("code_format")
        else:
            given = field.upper().translate(letters)
            if given in ("A", "B", "C", "N", *LINE_PHASES) and given != phase:
                flags.append("phase_field")
            explicit = re.search(r"(?:UL(12|23|31)|L([123])-N|3U0)$", name, re.I)
            if explicit:
                expected = {"12": "AB", "23": "BC", "31": "CA", "1": "A",
                            "2": "B", "3": "C", None: "N"}[explicit[1] or explicit[2]]
                if phase != expected:
                    flags.append("explicit_voltage")
            if (re.match(r"^[UI](?:[ABCАВС0]|вв|\d)", name, re.I)
                    and name[0].upper() != parts[0].removesuffix("_raw")):
                flags.append("quantity")
            location = re.search(r"(?:вв|сш)(\d+)$", name, re.I)
            if location and not re.search(r"\.в\d+\.СШ", name, re.I) and parts[1].rsplit("-", 1)[-1] != location[1]:
                flags.append("section")
            if phase in ("BA", "CB", "AC"):
                flags.append("line_order")
        yield number, flags


def _warn_voltage_groups(names, path):
    names = [name.strip() for name in names]
    for name, count in Counter(names).items():
        if count > 1 and name.startswith("U") and phase_from_name(name) in LINE_PHASES:
            warnings.warn(f"{path}: проверьте повтор линейного напряжения {name}",
                          UserWarning, stacklevel=3)
    issues = incomplete_voltages(names)
    if issues:
        warnings.warn(f"{path}: проверьте фазные напряжения {issues}",
                      UserWarning, stacklevel=3)

# Этот файл будет содержать функции для работы с именами сигналов в файлах осциллограмм,
# включая поиск, переименование и разрешение конфликтов.

def find_all_name_analog_signals(source_dir: str) -> None:
    """
    Функция ищет все имена аналоговых сигналов в файле comtrade и сортирует их по частоте использования.

    Args:
        source_dir (str): каталог, содержащий файлы для обновления.

    Returns:
        None
    """
    analog_signals_name = {}
    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Поиск всех имен аналоговых сигналов") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                try:
                    if file.lower().endswith(".cfg"):
                        file_path = os.path.join(root, file)
                        with open(file_path, 'r', encoding='utf-8') as file_content:
                            # FIXME: Нет защиты от защищенных и/или ошибочных файлов
                            lines = file_content.readlines()
                            if len(lines) >= 2:
                                count_all_signals_str, count_analog_signals_str, count_digital_signals_str = lines[1].split(',')
                                count_analog_signals = int(count_analog_signals_str[:-1])
                                for i in range(count_analog_signals):
                                    analog_signal = lines[2 + i].split(',') # получение аналогового сигнала
                                    # TODO: добавить единую функцию для генерации комбинированного имени сигнала
                                    name, phase = analog_signal[1], analog_signal[2] # получаем имя, фазу и единицу измерения
                                    name, phase = name.replace(' ', ''), phase.replace(' ', '')
                                    signal_name = name + ' | phase:' + phase # создание комбинированного имени сигнала
                                    if signal_name not in analog_signals_name:
                                        analog_signals_name[signal_name] = 1
                                    else:
                                        analog_signals_name[signal_name] += 1
                except Exception as e:
                    print(e)
                    print("Произошла ошибка при обработке файла: ", file_path)

    sorted_analog_signals_name = {k: v for k, v in sorted(analog_signals_name.items(), key=lambda item: item[1], reverse=True)}
    csv_file = os.path.join(source_dir, 'sorted_analog_signals_name.csv')
    with open(csv_file, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['Key', "universal_code", 'Value'])  # Запись заголовка
        for key, value in sorted_analog_signals_name.items():
            writer.writerow([key, "-", value])

def find_all_name_digital_signals(source_dir: str) -> None:
    """
    Функция ищет все имена дискретных сигналов в файле comtrade и сортирует их по частоте использования.

    Args:
        source_dir (str): каталог, содержащий файлы для обновления.

    Returns:
        None
    """
    digital_signals_name = {}
    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Поиск всех имен цифровых сигналов") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                try:
                    if file.lower().endswith(".cfg"):
                        file_path = os.path.join(root, file)
                        with open(file_path, 'r', encoding='utf-8') as file_content:
                            # FIXME: Нет защиты от защищенных и/или ошибочных файлов
                            lines = file_content.readlines()
                            if len(lines) >= 2:
                                count_all_signals_str, count_analog_signals_str, count_digital_signals_str = lines[1].split(',')
                                count_analog_signals = int(count_analog_signals_str[:-1])
                                count_digital_signals = int(count_digital_signals_str[:-2])
                                for i in range(count_digital_signals):
                                    digital_signal = lines[2 + count_analog_signals + i].split(',') # получение аналогового сигнала
                                    if len(digital_signal) == 1:# защита от неверного количества сигналов
                                        break
                                    signal_name = digital_signal[1] # получение имени
                                    if signal_name not in digital_signals_name:
                                        digital_signals_name[signal_name] = 1
                                    else:
                                        digital_signals_name[signal_name] += 1
                except Exception as e:
                    print(e)
                    print("Произошла ошибка при обработке файла: ", file_path)

    sorted_digital_signals_name = {k: v for k, v in sorted(digital_signals_name.items(), key=lambda item: item[1], reverse=True)}
    csv_file = os.path.join(source_dir, 'sorted_digital_signals_name.csv')
    with open(csv_file, 'w', newline='', encoding='utf-8') as file:
        writer = csv.writer(file)
        writer.writerow(['Key', "universal_code", 'Value'])  # Запись заголовка
        for key, value in sorted_digital_signals_name.items():
            writer.writerow([key, "-", value])


def rename_analog_signals(source_dir: str, csv_dir: str, encoding: str = 'utf8', delimiter: str = ',') -> None:
    """
    Функция ищет все имена аналоговых сигналов, которые присутствуют в базе данных, и переименовывает их в стандартные коды.

    Args:
        source_dir (str): каталог, содержащий файлы для обновления.
        csv_dir (str): адрес CSV-файла.
        encoding (str, optional): кодировка CSV-файла. По умолчанию 'utf8'.
        delimiter (str, optional): разделитель в CSV-файле. По умолчанию ','.

    Returns:
        None
    """
    code_map = {}
    review_keys = set()
    with open(csv_dir, mode='r', encoding=encoding) as file:
        reader = csv.DictReader(file, delimiter=delimiter)
        for row in reader:
            key = row['Key']
            universal_code = row['universal_code']
            if universal_code == "?":
                review_keys.add(key)
            is_name_determined = universal_code != '-' and universal_code != '?'
            if is_name_determined:
                code_map[key] = universal_code

    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Переименование аналоговых сигналов") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                if file.lower().endswith(".cfg"):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as file_content:
                        # FIXME: Нет защиты от защищенных и/или ошибочных файлов
                        lines = file_content.readlines()
                        if len(lines) >= 2:
                            count_all_signals_str, count_analog_signals_str, count_digital_signals_str = lines[1].split(',')
                            count_analog_signals = int(count_analog_signals_str[:-1])
                            source = [line.split(',')[1:5] for line in lines[2:2 + count_analog_signals]]
                            ordered = ordered_input_voltages(source) if all(len(row) == 4 for row in source) else {}
                            for i in range(count_analog_signals):
                                analog_signal = lines[2 + i].split(',') # получение аналогового сигнала
                                # TODO: добавить единую функцию для генерации комбинированного имени сигнала
                                name, phase = analog_signal[1], analog_signal[2] # получаем имя, фазу и единицу измерения
                                name, phase = name.replace(' ', ''), phase.replace(' ', ''),
                                signal_name = name + ' | phase:' + phase # создание комбинированного имени сигнала
                                code = code_map.get(signal_name)
                                if i + 1 in ordered and (signal_name in review_keys or code in (
                                    "U | CableLine-1 | phase: B", "U | CableLine-1 | phase: C",
                                    "U | BusBar-1 | phase: A", "U | BusBar-1 | phase: B",
                                    "U | BusBar-1 | phase: AB", "U | BusBar-1 | phase: BC",
                                )):
                                    code = ordered[i + 1]
                                if code:
                                    analog_signal[1] = voltage_name(code)
                                    analog_signal[2] = phase_field_from_name(
                                        analog_signal[1], analog_signal[2]
                                    )
                                    lines[2 + i] = ','.join(analog_signal)
                            _warn_voltage_groups(
                                (line.split(',')[1] for line in lines[2:2 + count_analog_signals]),
                                file_path,
                            )

                    with open(file_path, 'w', encoding='utf-8') as file_content:
                        file_content.writelines(lines)

def rename_digital_signals(source_dir: str, csv_dir: str, encoding: str = 'utf8', delimiter: str = ',') -> None:
    """
    Функция ищет все имена дискретных сигналов, которые присутствуют в базе данных, и переименовывает их в стандартные коды.

    Args:
        source_dir (str): каталог, содержащий файлы для обновления.
        csv_dir (str): адрес CSV-файла.
        encoding (str, optional): кодировка CSV-файла. По умолчанию 'utf8'.
        delimiter (str, optional): разделитель в CSV-файле. По умолчанию ','.

    Returns:
        None
    """
    code_map = {}
    with open(csv_dir, mode='r', encoding=encoding) as file:
        reader = csv.DictReader(file, delimiter=delimiter)
        for row in reader:
            key = row['Key']
            universal_code = row['universal_code']
            is_name_determined = universal_code != '-' and universal_code != '?'
            if is_name_determined:
                code_map[key] = universal_code

    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Переименование цифровых сигналов") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                if file.lower().endswith(".cfg"):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as file_content:
                        # FIXME: Нет защиты от защищенных и/или ошибочных файлов
                        lines = file_content.readlines()
                        if len(lines) >= 2:
                            count_all_signals_str, count_analog_signals_str, count_digital_signals_str = lines[1].split(',')
                            count_analog_signals = int(count_analog_signals_str[:-1])
                            count_digital_signals = int(count_digital_signals_str[:-2])
                            for i in range(count_digital_signals):
                                digital_signal = lines[2 + count_analog_signals + i].split(',') # получение аналогового сигнала
                                if len(digital_signal) == 1: # защита от неверного количества сигналов
                                    break
                                signal_name = digital_signal[1] # получение имени
                                if signal_name in code_map:
                                    digital_signal[1] = code_map[signal_name]
                                    if len(digital_signal) >= 5:
                                        digital_signal[2] = phase_field_from_name(
                                            digital_signal[1], digital_signal[2]
                                        )
                                    lines[2 + count_analog_signals + i] = ','.join(digital_signal)

                    with open(file_path, 'w', encoding='utf-8') as file_content:
                        file_content.writelines(lines)

def rename_one_signals(source_dir: str, old_name: str, new_name: str) -> None:
    """
    Функция ищет все сигналы с одним именем и заменяет его на новое.

    Args:
        source_dir (str): каталог, содержащий файлы для обновления.
        old_name (str): старое имя сигнала.
        new_name (str): новое имя сигнала.

    Returns:
        None
    """
    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Общее количество файлов: {total_files}, начинаем обработку...")
    with tqdm(total=total_files, desc="Переименование сигнала") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                if file.lower().endswith(".cfg"):
                    file_path = os.path.join(root, file)
                    with open(file_path, 'r', encoding='utf-8') as file_content:
                        # FIXME: Нет защиты от защищенных и/или ошибочных файлов
                        lines = file_content.readlines()
                        if len(lines) >= 2:
                            for i in range(len(lines)):
                                if old_name in lines[i]:
                                    lines[i] = lines[i].replace(old_name, new_name)

                    with open(file_path, 'w', encoding='utf-8') as file_content:
                        file_content.writelines(lines)

def combining_databases_of_unique_codes(old_csv_file_path: str, new_csv_file_path: str, merged_csv_file_path: str,
                                        encoding_old_csv: str = 'utf-8', encoding_new_csv: str = 'utf-8',
                                        deelimed_old_csv_file: str = ',', deelimed_new_csv_file: str = ',', is_merge_files: bool = True) -> None:
    """
    Функция объединяет csv-файлы с уникальными кодами сигналов

    Args:
        old_csv_file_path (str): адрес csv-файла с уникальными кодами сигналов.
        new_csv_file_path (str): адрес csv-файла с уникальными кодами сигналов.
        encoding_old_csv (str): кодировка старого csv-файла.
        encoding_new_csv (str): кодировка нового csv-файла.
        deelimed_old_csv_file (str): разделитель старого csv-файла.
        deelimed_new_csv_file (str): разделитель нового csv-файла.

    Returns:
        None
    """
    old_code_map = {}
    with open(old_csv_file_path, mode='r', encoding=encoding_old_csv) as file:
        reader = csv.DictReader(file, delimiter=deelimed_old_csv_file)
        for row in reader:
            key = row['Key']
            universal_code = row['universal_code']
            value = row['Value']
            is_name_determined = universal_code != '-' and universal_code != '?'
            if is_name_determined or is_merge_files:
                old_code_map[key] = (universal_code, value)

    new_code_map = {}
    with open(new_csv_file_path, mode='r', encoding=encoding_new_csv) as file:
        reader = csv.DictReader(file, delimiter=deelimed_new_csv_file)
        for row in reader:
            key = row['Key']
            universal_code = row['universal_code']
            value = row['Value']
            new_code_map[key] = (universal_code, value)


    # Если is_merge_files имеет значение True, объединить массив с суммированными значениями в поле value
    merged_code_map = dict()
    if is_merge_files:
        merged_code_map = old_code_map.copy()

    for key, value in new_code_map.items():
        if is_merge_files:
            if key not in merged_code_map:
                merged_code_map[key] = value
            else:
                old_value = merged_code_map[key][1]
                new_value = value[1]
                merged_value = int(old_value) + int(new_value)
                merged_code_map[key] = (merged_code_map[key][0], str(merged_value))
        else:
            if key in old_code_map:
                merged_code_map[key] = (old_code_map[key][0] , value[1])
            else:
                merged_code_map[key] = value

    sorted_code_map = dict(sorted(merged_code_map.items(), key=lambda item: int(item[1][1]), reverse=True))
    with open(merged_csv_file_path, mode='w', encoding='utf-8', newline='') as new_file:
        writer = csv.writer(new_file, delimiter=deelimed_new_csv_file)
        writer.writerow(['Key', 'universal_code', 'Value'])
        for key, (universal_code, value) in sorted_code_map.items():
            writer.writerow([key, universal_code, value])


def _extract_signal_names_from_cfg_lines(lines: list[str], file_path_for_error_msg: str, include_digital_signals: bool = True) -> tuple[list[str], str | None]:
    """
    Извлекает все имена сигналов из строк файла CFG.

    Args:
        lines (list[str]): содержимое файла CFG в виде списка строк.
        file_path_for_error_msg (str): путь к файлу, используемый для сообщений об ошибках.

    Returns:
        tuple[list[str], str | None]: кортеж, содержащий список имен сигналов
                                       и строку с сообщением об ошибке, если произошла ошибка, в противном случае None.
    """
    signal_names = []

    if len(lines) < 2:
        return [], f"Файл {file_path_for_error_msg} имеет менее 2 строк."

    # Разбор второй строки для подсчета сигналов
    try:
        parts = lines[1].split(',')
        if len(parts) < 3:
            return [], f"Вторая строка в {file_path_for_error_msg} имеет неверный формат: {lines[1].strip()}"

        # total_signals_str = parts[0].strip() # Не используется напрямую для извлечения имен

        analog_signals_str = parts[1].strip().upper()
        digital_signals_str = parts[2].strip().upper()

        # Извлекаем числа, удаляя нечисловые символы (например, 'A' или 'D')
        count_analog_signals = int(re.sub(r'\D', '', analog_signals_str))
        count_digital_signals = int(re.sub(r'\D', '', digital_signals_str))

    except ValueError:
        return [], f"Не удалось разобрать количество сигналов из второй строки в {file_path_for_error_msg}: {lines[1].strip()}"
    except Exception as e:
        return [], f"Неожиданная ошибка при разборе количества сигналов в {file_path_for_error_msg}: {e}"

    # Проверяем, достаточно ли у нас строк для аналоговых сигналов
    if len(lines) < 2 + count_analog_signals:
        return [], f"Файл {file_path_for_error_msg} не содержит достаточного количества строк для заявленных аналоговых сигналов ({count_analog_signals}). Содержит {len(lines)} строк."

    # Извлечение имен аналоговых сигналов
    for i in range(count_analog_signals):
        line_index = 2 + i
        signal_line_parts = lines[line_index].split(',')
        if len(signal_line_parts) > 1:
            signal_names.append(signal_line_parts[1].strip())
        else:
            return [], f"Неверно сформированная строка аналогового сигнала {line_index+1} в {file_path_for_error_msg}: {lines[line_index].strip()}"

    # Проверяем, достаточно ли у нас строк для цифровых сигналов
    if len(lines) < 2 + count_analog_signals + count_digital_signals:
        return [], f"Файл {file_path_for_error_msg} не содержит достаточного количества строк для заявленных цифровых сигналов ({count_digital_signals})."

    # Извлечение имен цифровых сигналов
    if include_digital_signals:
        # Проверяем, достаточно ли у нас строк для цифровых сигналов
        if len(lines) < 2 + count_analog_signals + count_digital_signals:
            # Если include_digital_signals=True, но строк не хватает, это ошибка.
            # Если include_digital_signals=False, эта проверка и извлечение не нужны.
            return [], f"Файл {file_path_for_error_msg} не содержит достаточного количества строк для заявленных цифровых сигналов ({count_digital_signals})."

        for i in range(count_digital_signals):
            line_index = 2 + count_analog_signals + i
            signal_line_parts = lines[line_index].split(',')
            if len(signal_line_parts) > 1:
                signal_names.append(signal_line_parts[1].strip())
            else:
                return [], f"Неверно сформированная строка цифрового сигнала {line_index+1} в {file_path_for_error_msg}: {lines[line_index].strip()}"

    return signal_names, None

def _parse_analog_signal_name_for_section(signal_name: str) -> dict | None:
        """
        Разбирает имя аналогового сигнала для извлечения его компонентов, уделяя особое внимание номеру секции.
        Пример: "U | BusBar-1 | phase: A" -> {'prefix': "U | BusBar-", 'section': "1", 'suffix': " | phase: A"}
        Пример: "I | Bus-12" -> {'prefix': "I | Bus-", 'section': "12", 'suffix': ""}
        Args:
            signal_name (str): полное имя аналогового сигнала.
        Returns:
            dict | None: словарь с 'prefix', 'section', 'suffix', если его можно разобрать, иначе None.
        """
        parts = signal_name.split('|')
        if len(parts) < 2:
            return None

        signal_type_part = parts[0].strip()
        location_section_part = parts[1].strip()

        # Регулярное выражение для поиска 'LocationType-Number' в конце location_section_part
        # Оно захватывает (все, что до)-(цифры)
        match = re.search(r"^(.*?)-(\d+)$", location_section_part)
        if not match:
            # Попробуйте другой шаблон, если сам тип местоположения содержит дефисы, например, "Some-Location-Type-1"
            # Этот шаблон ищет последний дефис, за которым следуют цифры.
            match_alternative = re.match(r"^(.*[A-Za-z_])-(\d+)$", location_section_part)
            if not match_alternative:
                return None
            location_base = match_alternative.group(1)
            section_number_str = match_alternative.group(2)
        else:
            location_base = match.group(1)
            section_number_str = match.group(2)

        prefix = f"{signal_type_part} | {location_base}-"

        suffix = ""
        if len(parts) > 2:
            suffix_parts = [p.strip() for p in parts[2:]]
            suffix = " | " + " | ".join(suffix_parts)

        return {
            "prefix": prefix,
            "section": section_number_str,
            "suffix": suffix,
            "original_name": signal_name
        }

def _rename_duplicate_analog_signals_in_lines(cfg_lines: list[str], file_path_for_log: str) -> tuple[list[str], bool, list[dict]]:
    """
    Определяет дубликаты имен аналоговых сигналов в предоставленных строках CFG и переименовывает их
    путем присвоения новых, неиспользуемых номеров секций.
    Работает только с аналоговыми сигналами.

    Args:
        cfg_lines (list[str]): содержимое файла CFG в виде списка строк.
        file_path_for_log (str): путь к файлу для целей ведения журнала.

    Returns:
        tuple:
            - list[str]: измененный список строк CFG.
            - bool: True, если были внесены какие-либо изменения, иначе False.
            - list[dict]: журнал переименованных сигналов [{'file_path', 'line_index', 'old_name', 'new_name'}].
    """
    modified_lines = list(cfg_lines)
    made_changes = False
    rename_log = []

    if len(modified_lines) < 2:
        return modified_lines, False, rename_log

    try:
        parts = modified_lines[1].split(',')
        analog_signals_str = parts[1].strip().upper()
        count_analog_signals = int(re.sub(r'\D', '', analog_signals_str))
    except (ValueError, IndexError):
        return modified_lines, False, rename_log

    analog_signals_data = []
    current_used_section_numbers = set()
    all_current_analog_signal_names = set()

    for i in range(count_analog_signals):
        line_idx = 2 + i
        if line_idx >= len(modified_lines):
            break

        line_content = modified_lines[line_idx]
        line_parts = line_content.split(',')
        if len(line_parts) <= 1:
            continue

        original_name = line_parts[1].strip()
        all_current_analog_signal_names.add(original_name)
        parsed_components = _parse_analog_signal_name_for_section(original_name)

        analog_signals_data.append({
            "line_index": line_idx,
            "name": original_name,
            "parsed": parsed_components
        })
        if parsed_components and parsed_components['section'].isdigit():
            current_used_section_numbers.add(int(parsed_components['section']))

    _warn_voltage_groups((item["name"] for item in analog_signals_data), file_path_for_log)

    signals_by_name = {}
    for data in analog_signals_data:
        if not data['parsed']:
            continue
        name = data['name']
        if name not in signals_by_name:
            signals_by_name[name] = []
        signals_by_name[name].append(data)

    for name, instances in signals_by_name.items():
        if len(instances) > 1:
            if incomplete_voltages([name]) or (name.startswith("U") and phase_from_name(name) in LINE_PHASES):
                # A duplicate phase may be a line voltage. Do not invent a bus.
                continue
            instances.sort(key=lambda x: x['line_index'])

            # Сохраняем информацию о первом (оставляемом) экземпляре
            first_instance_section = int(instances[0]['parsed']['section']) if instances[0]['parsed'] and instances[0]['parsed']['section'].isdigit() else None

            for k in range(1, len(instances)):
                signal_to_rename_info = instances[k]
                parsed_parts = signal_to_rename_info['parsed']
                original_section_of_duplicate = int(parsed_parts['section']) if parsed_parts['section'].isdigit() else -1 # -1 если не число, чтобы не совпало

                chosen_section_number = None
                new_signal_name = None

                # Попытка 1: Найти существующую секцию (не оригинальную для этого дубля и не секцию первого экземпляра, если они разные)
                # где можно разместить сигнал без создания нового дубликата.
                # Сортируем номера секций для предсказуемого поведения.
                sorted_existing_sections = sorted(list(current_used_section_numbers))

                for target_section in sorted_existing_sections:
                    # Не перемещаем в ту же секцию, откуда дубликат, если это не секция первого экземпляра,
                    # и не перемещаем в секцию первого экземпляра, если это не та же самая секция, откуда дубликат.
                    # Это условие сложное, проще: не перемещать в секцию первого экземпляра, если он там и остался.
                    # И не перемещать в секцию, откуда мы "выселяем" дубликат, если это не секция первого экземпляра.
                    # Главное - не создавать конфликт с УЖЕ СУЩЕСТВУЮЩИМИ сигналами в target_section.

                    # Если мы пытаемся переназначить сигнал, который был в той же секции, что и первый (оставленный)
                    # экземпляр, то мы не можем использовать эту секцию снова для этого же типа сигнала.
                    # Пропускаем секцию, если она является секцией первого (оставленного) экземпляра *этого же имени*
                    if first_instance_section is not None and target_section == first_instance_section:
                        # Проверяем, не пытаемся ли мы создать дубликат с первым экземпляром
                        potential_check_name_against_first = f"{parsed_parts['prefix']}{target_section}{parsed_parts['suffix']}"
                        if potential_check_name_against_first == instances[0]['name']: # Сравниваем с именем первого экземпляра
                            continue # Нельзя, создаст дубликат с первым экземпляром

                    potential_new_name_in_existing_section = f"{parsed_parts['prefix']}{target_section}{parsed_parts['suffix']}"

                    # Проверяем, существует ли УЖЕ такое имя в файле (после предыдущих переименований на этом шаге)
                    # или оно было изначально. all_current_analog_signal_names содержит начальные имена.
                    # Для проверки текущего состояния нужен более динамический список, либо просто проверка по modified_lines.
                    # Проще всего будет проверять по текущему состоянию modified_lines.

                    is_slot_free = True
                    temp_all_names_in_modified_lines = set()
                    for line_idx_check in range(2, 2 + count_analog_signals):
                        if line_idx_check >= len(modified_lines): break
                        cfg_line_parts_check = modified_lines[line_idx_check].split(',')
                        if len(cfg_line_parts_check) > 1:
                            temp_all_names_in_modified_lines.add(cfg_line_parts_check[1].strip())

                    if potential_new_name_in_existing_section in temp_all_names_in_modified_lines:
                        is_slot_free = False

                    if is_slot_free:
                        chosen_section_number = target_section
                        new_signal_name = potential_new_name_in_existing_section
                        break # Нашли подходящую существующую секцию

                # Попытка 2: Если не нашли места в существующих, создаем новую секцию
                if chosen_section_number is None:
                    new_section_candidate = 1
                    while new_section_candidate in current_used_section_numbers:
                        new_section_candidate += 1
                    chosen_section_number = new_section_candidate
                    new_signal_name = f"{parsed_parts['prefix']}{chosen_section_number}{parsed_parts['suffix']}"

                # Обновляем строку и логи
                line_idx_to_change = signal_to_rename_info['line_index']
                cfg_line_parts = modified_lines[line_idx_to_change].split(',')
                cfg_line_parts[1] = new_signal_name
                modified_lines[line_idx_to_change] = ",".join(cfg_line_parts)

                made_changes = True
                current_used_section_numbers.add(chosen_section_number) # Добавляем новую или подтверждаем использование существующей
                # Если имя было изменено, его нужно обновить и в all_current_analog_signal_names для последующих проверок (если нужно)
                # Но проще пересобирать temp_all_names_in_modified_lines на каждой итерации, как сделано выше.

                rename_log.append({
                    'file_path': file_path_for_log,
                    'line_index': line_idx_to_change,
                    'old_name': signal_to_rename_info['name'],
                    'new_name': new_signal_name
                })

    return modified_lines, made_changes, rename_log

def find_duplicate_signal_names_in_cfg(
                                       source_dir: str,
                                       output_csv_duplicates_path: str,
                                       include_digital_signals: bool = True,
                                       auto_rename_analog_duplicates: bool = False,
                                       output_csv_rename_log_path: str = "rename_log.csv"
                                       ) -> None:
    """
    Сканирует файлы .cfg на наличие дублирующихся имен сигналов. При необходимости переименовывает дубликаты *аналоговых* сигналов.

    Args:
        source_dir (str): каталог, содержащий файлы .cfg.
        output_csv_duplicates_path (str): путь для сохранения CSV-файла со списком файлов с дубликатами.
        include_digital_signals (bool): включать ли цифровые сигналы в поиск дубликатов.
        auto_rename_analog_duplicates (bool): если True, автоматически переименовывает дубликаты аналоговых сигналов.
        output_csv_rename_log_path (str): путь для сохранения CSV-журнала действий по переименованию.
    """
    files_with_duplicates_overall = [] # Для CSV со списком файлов с дубликатами
    error_log_scan = []
    all_renaming_actions_log = [] # Для CSV с логом переименований

    total_cfg_files = 0
    for _, _, files_in_dir in os.walk(source_dir):
        for file_name in files_in_dir:
            if file_name.lower().endswith(".cfg"):
                total_cfg_files += 1

    print(f"Всего файлов .cfg для сканирования: {total_cfg_files}")
    encodings_to_try = ['utf-8', 'windows-1251', 'cp866']

    with tqdm(total=total_cfg_files, desc="Сканирование CFG на наличие дубликатов") as pbar:
        for root, _, files_in_dir in os.walk(source_dir):
            for file_name in files_in_dir:
                if not file_name.lower().endswith(".cfg"):
                    continue

                pbar.update(1)
                file_path = os.path.join(root, file_name)

                file_content_lines = None
                used_encoding = None

                for enc in encodings_to_try:
                    try:
                        with open(file_path, 'r', encoding=enc) as f:
                            file_content_lines = f.readlines()
                        used_encoding = enc
                        break
                    except Exception: # Более общее исключение для простоты
                        continue

                if file_content_lines is None:
                    error_log_scan.append(f"Не удалось прочитать файл {file_path} ни с одной из предпринятых кодировок.")
                    continue

                # 1. Анализ на дубликаты (как и раньше)
                # Используем include_digital_signals для определения, какие сигналы считать
                signal_names_for_duplicate_check, error_msg_extract = _extract_signal_names_from_cfg_lines(
                    file_content_lines, file_path, include_digital_signals
                )

                if error_msg_extract:
                    error_log_scan.append(error_msg_extract)
                    # Продолжаем, чтобы попытаться переименовать, если auto_rename включен
                    # т.к. _extract_signal_names_from_cfg_lines мог споткнуться на цифровых,
                    # а аналоговые еще могут быть обработаны для переименования

                has_duplicates_in_file_for_log = False
                if signal_names_for_duplicate_check: # Если извлечение имен для поиска дублей прошло успешно
                    name_counts = Counter(signal_names_for_duplicate_check)
                    for count in name_counts.values():
                        if count > 1:
                            has_duplicates_in_file_for_log = True
                            break

                if has_duplicates_in_file_for_log:
                    files_with_duplicates_overall.append({
                        'file_path': file_path,
                        'file_name': file_name
                    })

                # 2. Автоматическое переименование АНАЛОГОВЫХ дубликатов (если включено)
                if auto_rename_analog_duplicates:
                    # Важно: _rename_duplicate_analog_signals_in_lines работает с оригинальным file_content_lines
                    # и сама определяет аналоговые сигналы.
                    modified_lines, made_changes_flag, current_file_rename_log = \
                        _rename_duplicate_analog_signals_in_lines(file_content_lines, file_path)

                    if made_changes_flag:
                        try:
                            with open(file_path, 'w', encoding=used_encoding) as f_write:
                                f_write.writelines(modified_lines)
                            all_renaming_actions_log.extend(current_file_rename_log)
                        except IOError as e:
                            error_log_scan.append(f"Ошибка записи изменений в {file_path}: {e}")
                    elif current_file_rename_log: # Если были ошибки внутри переименования, но флаг false
                         error_log_scan.append(f"Функция переименования сообщила о проблемах для {file_path}, но никаких изменений не было внесено. Журнал: {current_file_rename_log}")


    # Сохранение CSV со списком файлов, где найдены дубликаты
    try:
        # Убедимся, что директория для output_csv_duplicates_path существует
        os.makedirs(os.path.dirname(output_csv_duplicates_path), exist_ok=True)
        with open(output_csv_duplicates_path, 'w', newline='', encoding='utf-8') as csvfile:
            fieldnames = ['file_path', 'file_name']
            writer = csv.DictWriter(csvfile, fieldnames=fieldnames)
            writer.writeheader()
            writer.writerows(files_with_duplicates_overall)
        print(f"Список файлов с дублирующимися именами сигналов успешно сохранен в: {output_csv_duplicates_path}")
    except IOError as e:
        error_log_scan.append(f"Ошибка записи CSV-файла с дубликатами в {output_csv_duplicates_path}: {e}")

    # Сохранение CSV с логом переименований (если были)
    if auto_rename_analog_duplicates and all_renaming_actions_log:
        try:
            # Убедимся, что директория для output_csv_rename_log_path существует
            # Если путь относительный, он будет относительно текущей рабочей директории
            # Если путь абсолютный, то все ок.
            # Если output_csv_rename_log_path это просто имя файла, он создастся в CWD.
            # Для большей предсказуемости можно передавать полный путь или путь относительно source_dir
            rename_log_full_path = output_csv_rename_log_path
            if not os.path.isabs(rename_log_full_path): # Если путь не абсолютный
                 rename_log_full_path = os.path.join(os.getcwd(), output_csv_rename_log_path) # Сохраняем в текущей рабочей папке

            os.makedirs(os.path.dirname(rename_log_full_path), exist_ok=True)

            with open(rename_log_full_path, 'w', newline='', encoding='utf-8') as csvfile_rename:
                fieldnames_rename = ['file_path', 'line_index', 'old_name', 'new_name']
                writer_rename = csv.DictWriter(csvfile_rename, fieldnames=fieldnames_rename)
                writer_rename.writeheader()
                writer_rename.writerows(all_renaming_actions_log)
            print(f"Журнал переименований успешно сохранен в: {rename_log_full_path}")
        except IOError as e:
            error_log_scan.append(f"Ошибка записи CSV-файла журнала переименований в {rename_log_full_path}: {e}")
    elif auto_rename_analog_duplicates:
         print("Автоматическое переименование было включено, но ни один сигнал не был переименован.")


    if error_log_scan:
        error_log_path = os.path.join(os.path.dirname(output_csv_duplicates_path), "scan_and_rename_errors.txt")
        try:
            with open(error_log_path, 'w', encoding='utf-8') as err_file:
                for err in error_log_scan:
                    err_file.write(f"{err}\n")
            print(f"Ошибки сканирования/переименования записаны в: {error_log_path}")
        except IOError as e:
             print(f"Не удалось записать журнал ошибок в {error_log_path}: {e}")

# === Вспомогательная функция для замены фаз ===

def _replace_russian_phases(cfg_lines: list[str], file_path_for_log: str, used_encoding: str) -> tuple[list[str], bool, list[dict]]:
    """
    Ищет и заменяет русские символы А, В, С (и их строчные эквиваленты) по всей строке CFG
    на латинские A, B, C.
    
    Args:
        cfg_lines (list[str]): содержимое файла CFG в виде списка строк.
        file_path_for_log (str): путь к файлу для ведения журнала.
        used_encoding (str): кодировка, под которой файл был прочитан.

    Returns:
        tuple: (измененные_строки, были_ли_изменения, журнал_замен)
    """
    modified_lines = list(cfg_lines)
    made_changes = False
    rename_log = []
    
    # Сопоставление: Кириллица -> Латиница
    phase_map = {
        'А': 'A', 'а': 'A',
        'В': 'B', 'в': 'B',
        'С': 'C', 'с': 'C'
    }
    
    if len(modified_lines) < 2:
        return modified_lines, False, rename_log

    try:
        # Разбираем вторую строку для определения границ
        parts = modified_lines[1].split(',')
        count_analog_signals = int(re.sub(r'\D', '', parts[1].strip().upper()))
        count_digital_signals = int(re.sub(r'\D', '', parts[2].strip().upper()))
        start_digital_idx = 2 + count_analog_signals
        
    except (ValueError, IndexError):
        start_digital_idx = len(modified_lines) 
        count_analog_signals = len(modified_lines) - 2
        count_digital_signals = 0
        
    
    # Проходим по всем строкам, начиная со строки 2 (индекс 2)
    for line_idx in range(2, len(modified_lines)):
        
        line_content = modified_lines[line_idx]
        new_line_content = line_content
        
        # Выполняем замены по всем парам в текущей строке
        for k_in, k_out in phase_map.items():
            if k_in in new_line_content:
                new_line_content = new_line_content.replace(k_in, k_out)
        
        if line_content != new_line_content:
            modified_lines[line_idx] = new_line_content
            made_changes = True
            
            # Определяем, была ли это строка сигнала (или просто строка, которую стоит логировать)
            is_signal_line = (line_idx < 2 + count_analog_signals) or \
                             (line_idx >= 2 + count_analog_signals and line_idx < start_digital_idx + count_digital_signals)
            
            if is_signal_line or (count_analog_signals <= 0 and count_digital_signals <= 0 and len(modified_lines) > 2):
                 rename_log.append({
                    'file_path': file_path_for_log,
                    'signal_line_index_in_file': line_idx,
                    # ИСПРАВЛЕНО: Ключи синхронизированы с fieldnames в основной функции
                    'old_phase_part': line_content.strip(), 
                    'new_phase_part': new_line_content.strip(), 
                    'signal_type': 'unknown/full_line_replacement'
                })

    # ВАЖНО: Если что-то изменилось, сохраняем файл
    if made_changes:
        try:
            with open(file_path_for_log, 'w', encoding=used_encoding) as f_write:
                f_write.writelines(modified_lines)
        except IOError as e:
            rename_log.append({'CRITICAL_WRITE_ERROR': f"Failed to write back changes to {file_path_for_log}: {e}"})
            made_changes = False
            
    return modified_lines, made_changes, rename_log


# === Обновленная основная функция ===

def find_cfg_files_with_russian_chars(source_dir: str, output_list_path: str) -> None:
    """
    Ищет текстовые файлы с разрешением .cfg, содержащие русские буквы (кириллицу),
    и выводит список имен этих файлов в отдельный текстовый документ.
    Предварительно пытается заменить русские фазы (А, В, С) на латинские.

    Args:
        source_dir (str): Каталог для поиска файлов.
        output_list_path (str): Путь для сохранения текстового файла со списком найденных файлов.
    """
    russian_char_pattern = re.compile(r'[А-Яа-яЁё]')
    files_with_remaining_russian_chars = []
    error_log = []
    phase_rename_log = []
    
    encodings_to_try = ['utf-8', 'windows-1251', 'cp866']

    print("Подсчитываем общее количество файлов .cfg в исходном каталоге...")
    total_cfg_files = 0
    for root, _, files in os.walk(source_dir):
        for file in files:
            if file.lower().endswith(".cfg"):
                total_cfg_files += 1
    
    print(f"Общее количество файлов .cfg: {total_cfg_files}, начинаем обработку...")

    with tqdm(total=total_cfg_files, desc="Обработка CFG на наличие русских букв") as pbar:
        for root, _, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                if not file.lower().endswith(".cfg"):
                    continue
                
                file_path = os.path.join(root, file)
                used_encoding = None
                
                # 1. Попытка открыть файл, чтобы определить кодировку
                current_lines = None
                for encoding in encodings_to_try:
                    try:
                        with open(file_path, 'r', encoding=encoding) as f:
                            current_lines = f.readlines()
                        used_encoding = encoding
                        break
                    except UnicodeDecodeError:
                        continue
                    except Exception as e:
                        error_log.append(f"Ошибка открытия файла {file_path} (для определения кодировки): {e}")
                        break
                
                if current_lines is None:
                    error_log.append(f"Не удалось прочитать файл {file_path} ни с одной из предпринятых кодировок.")
                    continue
                
                # 2. Предварительная очистка: Замена русских фаз (А, В, С)
                modified_lines, made_changes, log_entry = _replace_russian_phases(
                    current_lines, file_path, used_encoding
                )
                
                if made_changes:
                    phase_rename_log.extend(log_entry)
                
                # 3. Повторная проверка на оставшиеся русские символы в модифицированном файле
                
                # Объединяем строки обратно для проверки, если они были изменены,
                # или используем оригинальные строки, если замена фаз не проводилась/не удалась (хотя, 
                # если made_changes=False, modified_lines == current_lines).
                content_to_check = "".join(modified_lines)

                if russian_char_pattern.search(content_to_check):
                    # Кириллица осталась (не 'А', 'В', 'С' или в других полях)
                    files_with_remaining_russian_chars.append(file)
                
    # 4. Вывод результатов
    output_dir = os.path.dirname(output_list_path) or '.'
    os.makedirs(output_dir, exist_ok=True)
    
    # --- Исправление для Итогового Списка ---
    try:
        with open(output_list_path, 'w', encoding='utf-8') as out_file:
            out_file.write("Список имен файлов .cfg, содержащих русские буквы (после очистки А, В, С):\n\n")
            if not files_with_remaining_russian_chars:
                out_file.write("Русские буквы (кроме замененных А/В/С) не найдены ни в одном файле.")
            else:
                for file_name in files_with_remaining_russian_chars:
                    out_file.write(f"{file_name}\n")
        
        print(f"\nСканирование завершено. Список сохранен в: {output_list_path}")

    except IOError as e:
        # Фиксируем ошибку, если путь output_list_path оказался директорией или недоступен
        error_log.append(f"Критическая ошибка записи ИТОГОВОГО СПИСКА в {output_list_path}: {e}")
        print(f"\nКритическая ошибка: Не удалось записать итоговый файл {output_list_path}: {e}")

    # Логирование замен фаз (аналогично предыдущему требованию)
    if phase_rename_log:
        rename_log_path = os.path.join(os.path.dirname(output_list_path) or '.', "phase_replacement_log.csv")
        try:
            with open(rename_log_path, 'w', newline='', encoding='utf-8') as csvfile_rename:
                fieldnames_rename = ['file_path', 'signal_line_index_in_file', 'old_phase_part', 'new_phase_part', 'signal_type']
                writer_rename = csv.DictWriter(csvfile_rename, fieldnames=fieldnames_rename)
                writer_rename.writeheader()
                writer_rename.writerows(phase_rename_log)
            print(f"Журнал замены фаз успешно сохранен в: {rename_log_path}")
        except IOError as e:
            error_log.append(f"Ошибка записи CSV-файла журнала замены фаз в {rename_log_path}: {e}")


    if error_log:
        error_log_path = os.path.join(os.path.dirname(output_list_path) or '.', "russian_char_scan_errors.txt")
        try:
            with open(error_log_path, 'w', encoding='utf-8') as err_file:
                err_file.write("Ошибки при сканировании/замене CFG-файлов:\n\n")
                for err in error_log:
                    err_file.write(f"{err}\n")
            print(f"Журнал ошибок сохранен в: {error_log_path}")
        except IOError:
             print(f"Не удалось записать журнал ошибок в {error_log_path}.")


def find_and_fix_russian_chars_in_cfg(
    source_dir: str,
    output_report_path: str = None,
    replacement_rules: list = None,
    is_print_all_changes: bool = False
) -> dict:
    """
    Ищет все .cfg файлы с русскими буквами в имена сигналов.
    Опционально применяет пользовательские правила замены в приоритетном порядке.
    
    Args:
        source_dir (str): Путь к папке с осциллограммами (COMTRADE).
        output_report_path (str): Путь для сохранения отчёта. Если None, не сохраняется.
        replacement_rules (list): Список кортежей (старое, новое) для замены.
                                 Порядок важен — ищутся в приоритетном порядке.
                                 Пример: [('А', 'A'), (', А,', ', A,'), ...]
                                 Если None или пуст, то только поиск (без замены).
    
    Returns:
        dict: Словарь с результатами:
              {
                'files_with_russian': [list of files],
                'total_files_scanned': int,
                'replacements_made': {filename: count},
                'errors': [list of errors]
              }
    """
    # Регулярное выражение для поиска кириллицы (русские буквы)
    russian_pattern = re.compile(r'[а-яА-ЯёЁ]')
    
    files_with_russian = []
    replacements_made = {}
    error_log = []
    total_files = 0
    
    # Нормализуем replacement_rules
    if replacement_rules is None:
        replacement_rules = []
    
    print("Подсчитываем общее количество файлов в исходном каталоге...")
    total_files_count = sum([len(files) for r, d, files in os.walk(source_dir)])
    print(f"Всего файлов: {total_files_count}, начинаем сканирование...")
    
    with tqdm(total=total_files_count, desc="Поиск русских букв в .cfg") as pbar:
        for root, dirs, files in os.walk(source_dir):
            for file in files:
                pbar.update(1)
                
                if not file.lower().endswith('.cfg'):
                    continue
                
                total_files += 1
                file_path = os.path.join(root, file)
                
                try:
                    with open(file_path, 'r', encoding='utf-8') as f:
                        content = f.read()
                    
                    # Проверяем наличие русских букв
                    if russian_pattern.search(content):
                        files_with_russian.append(file_path)
                        
                        # Если есть правила замены и в файле найдены русские буквы, применяем их
                        if replacement_rules:
                            modified_content = content
                            replacement_count = 0
                            
                            # Применяем правила в приоритетном порядке
                            for old_text, new_text in replacement_rules:
                                old_count = modified_content.count(old_text)
                                if old_count > 0:
                                    modified_content = modified_content.replace(old_text, new_text)
                                    replacement_count += old_count
                            
                            # Если были сделаны замены, сохраняем файл
                            if replacement_count > 0:
                                try:
                                    with open(file_path, 'w', encoding='utf-8') as f:
                                        f.write(modified_content)
                                    replacements_made[file_path] = replacement_count
                                    if is_print_all_changes:
                                        print(f"✓ Обновлен: {file} ({replacement_count} замен)")
                                except Exception as e:
                                    error_msg = f"Ошибка записи в файл {file_path}: {e}"
                                    error_log.append(error_msg)
                                    if is_print_all_changes:
                                        print(f"✗ {error_msg}")
                
                except Exception as e:
                    error_msg = f"Ошибка чтения файла {file_path}: {e}"
                    error_log.append(error_msg)
    
    # Подготавливаем результаты
    result = {
        'files_with_russian': files_with_russian,
        'total_files_scanned': total_files,
        'replacements_made': replacements_made,
        'errors': error_log
    }
    
    # Сохраняем отчёт, если путь указан
    if output_report_path:
        try:
            os.makedirs(os.path.dirname(output_report_path) or '.', exist_ok=True)
            
            with open(output_report_path, 'w', encoding='utf-8') as report_file:
                report_file.write("=" * 80 + "\n")
                report_file.write("ОТЧЁТ: Поиск и замена русских букв в .cfg файлах\n")
                report_file.write("=" * 80 + "\n\n")
                
                report_file.write(f"Всего .cfg файлов сканировано: {total_files}\n")
                report_file.write(f"Файлов с русскими буквами: {len(files_with_russian)}\n")
                report_file.write(f"Применено замен: {len(replacements_made)}\n")
                report_file.write(f"Ошибок: {len(error_log)}\n\n")
                
                # Список файлов с русскими буквами
                report_file.write("-" * 80 + "\n")
                report_file.write("ФАЙЛЫ С РУССКИМИ БУКВАМИ:\n")
                report_file.write("-" * 80 + "\n")
                if files_with_russian:
                    for i, fpath in enumerate(files_with_russian, 1):
                        report_file.write(f"{i}. {fpath}\n")
                else:
                    report_file.write("Русские буквы не обнаружены.\n")
                
                report_file.write("\n")
                
                # Список выполненных замен
                if replacement_rules and replacements_made:
                    report_file.write("-" * 80 + "\n")
                    report_file.write("ВЫПОЛНЕННЫЕ ЗАМЕНЫ:\n")
                    report_file.write("-" * 80 + "\n")
                    for fpath, count in replacements_made.items():
                        report_file.write(f"{fpath}: {count} замен\n")
                    report_file.write("\n")
                
                # Применённые правила замены
                if replacement_rules:
                    report_file.write("-" * 80 + "\n")
                    report_file.write("ПРИМЕНЁННЫЕ ПРАВИЛА ЗАМЕНЫ (приоритет):\n")
                    report_file.write("-" * 80 + "\n")
                    for i, (old, new) in enumerate(replacement_rules, 1):
                        report_file.write(f"{i}. '{old}' → '{new}'\n")
                    report_file.write("\n")
                else:
                    report_file.write("Правила замены не применены (режим только поиска).\n\n")
                
                # Ошибки
                if error_log:
                    report_file.write("-" * 80 + "\n")
                    report_file.write("ОШИБКИ:\n")
                    report_file.write("-" * 80 + "\n")
                    for err in error_log:
                        report_file.write(f"• {err}\n")
                    report_file.write("\n")
                
                report_file.write("=" * 80 + "\n")
                report_file.write("Конец отчёта\n")
                report_file.write("=" * 80 + "\n")
            
            print(f"\n✓ Отчёт сохранён: {output_report_path}")
        except Exception as e:
            print(f"✗ Ошибка при сохранении отчёта: {e}")
    
    # Вывод результатов в консоль
    print(f"\n{'='*80}")
    print(f"Сканирование завершено!")
    print(f"Всего .cfg файлов: {total_files}")
    print(f"Файлов с русскими буквами: {len(files_with_russian)}")
    if replacement_rules:
        print(f"Успешно обновлено файлов: {len(replacements_made)}")
    print(f"Ошибок: {len(error_log)}")
    print(f"{'='*80}\n")
    
    return result
             
#source_dir = "D:\DataSet\__Open EE osc Dataset v1.2 — копия"
#output_list_path = "D:\DataSet\__Open EE osc Dataset v1.2 — копия"
#
#find_cfg_files_with_russian_chars(source_dir, output_list_path)


# --- Пример использования find_and_fix_russian_chars_in_cfg ---
#if __name__ == '__main__':
#    # Путь к папке с осциллограммами
#    comtrade_folder = "raw_data/PDR/"  # Укажите свой путь
#    
#    # Опция 1: Только поиск (без замены)
#    print("\n[ОПЦИЯ 1] Сканирование русских букв (только поиск):\n")
#    result = find_and_fix_russian_chars_in_cfg(
#        source_dir=comtrade_folder,
#        output_report_path="reports/russian_chars_report.txt"
#    )
#    print(f"Найдено файлов с русскими буквами: {len(result['files_with_russian'])}")
#    
#    # Опция 2: Поиск и замена с приоритетом
#    print("\n[ОПЦИЯ 2] Сканирование и замена с приоритетом:\n")
#    replacement_rules = [
#        (', А,', ', A,'),      # Приоритет 1: замена ", А," на ", A,"
#        (', В,', ', B,'),      # Приоритет 2: замена ", В," на ", B,"
#        (', С,', ', C,'),      # Приоритет 3: замена ", С," на ", C,"
#        ('А', 'A'),            # Приоритет 4: замена одиночной 'А'
#        ('В', 'B'),            # Приоритет 5: замена одиночной 'В'
#        ('С', 'C'),            # Приоритет 6: замена одиночной 'С'
#    ]
#    
#    result = find_and_fix_russian_chars_in_cfg(
#        source_dir=comtrade_folder,
#        output_report_path="reports/russian_chars_fixed_report.txt",
#        replacement_rules=replacement_rules
#    )
#    print(f"Найдено файлов с русскими буквами: {len(result['files_with_russian'])}")
#    print(f"Файлов обновлено: {len(result['replacements_made'])}")
#    print(f"Ошибок: {len(result['errors'])}")
