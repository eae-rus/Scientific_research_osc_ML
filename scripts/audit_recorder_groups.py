"""Проверить гипотезы об общем регистраторе в старой таблице hash -> [имя, путь].

CSV предназначен для внутренней проверки. Ключ work содержит исходный путь.
Одна строка результата на CFG. --brs-output сохраняет независимый аудит оригиналов.
"""
import argparse
import csv
import json
import os
import re
import uuid
from collections import Counter, defaultdict
from pathlib import Path, PurePosixPath


WORK = re.compile(r"work\s*([0-9]{3})(?:\s*\([^()]*\)|_[^/]+)?")
FACILITY = re.compile(r"(?:[а-яё]+\s+)?(ртп|рп|тп|гпп|пс|усн|внс)[ -]*(\d+[аб]?(?:[-_]\d+)?)")
EKRA_CODE = re.compile(r"t(?P<model>211|212|217)(?P<variant>[0-9]{4})(?P<number>[0-9]{5})")
# Названия, для которых проверен контекст в старом архиве. Полное совпадение
# защищает от сводных папок вида «проект А и проект Б, обслуживание».
PROJECTS = {
    "нижнекамскнефтехим", "танеко", "рнпк роснефть", "ннпо роснефть",
    "таифнк", "ростовводоканал", "уфа башнефть-унпз", "нижневартовск",
}


def bresler_origin(path, stem):
    """Оригинал: сила признака, причина, локальная группа, проект, объект, секция."""
    parents = list(path.parents[:4])
    if path.parent.name == "brs":
        return "unknown", "flat_brs", "не определён", "", "", ""
    work = next(((p, m[1]) for p in parents if (m := WORK.fullmatch(p.name))), None)
    project = facility = section = ""
    facility_dir = None
    for parent in reversed(parents):
        name = parent.name.removesuffix("(заменить)").strip()
        if name in PROJECTS:
            project, facility, section = name, "", ""
            facility_dir = None
        elif combined := re.fullmatch(r"(танеко)\s+(гпп|ртп|рп|пс)[ -]*(\d+(?:-\d+)?)(?:\s+(\d+-\d+)с)?", name):
            project, kind, number, suffix = combined.groups()
            facility, section = kind + "-" + number, suffix or ""
            facility_dir = parent
        elif m := FACILITY.fullmatch(name):
            facility, section = m[1] + "-" + m[2], ""
            facility_dir = parent
        elif re.fullmatch(r"\d+-\d+|ввод\s*№?\s*\d+", name):
            section = name
    obj = f"{project}/{facility}" if project and facility else ""
    scope = (project, obj, section)
    if work and work[1] != stem[:3]:
        return "unknown", "work_prefix_conflict", "не определён", *scope
    if work and re.fullmatch(r"[0-9]{8}", stem):
        if any(p.name in {"моделирование", "примеры файлов"} for p in parents):
            return "low", "work_in_collection", str(work[0]), *scope
        # Склеивать пути через дату можно только при явном объекте. Другие
        # каталоги между объектом и Work могут обозначать отдельные установки.
        if obj and facility_dir in work[0].parents:
            between = work[0].relative_to(facility_dir).parts[:-1]
            if all(p == section or re.fullmatch(r"\d{2}\.\d{2}\.\d{4}", p) for p in between):
                return "medium", "work_folder", f"{obj}/{section or '_'}/work{work[1]}", *scope
        return "medium", "work_folder", str(work[0]), *scope
    if obj and re.fullmatch(r"[0-9]{8}", stem):
        return "low", "object_and_prefix", f"{path.parent}/{stem[:3]}", *scope
    return "unknown", "no_rule", "не определён", *scope


def shipped_numbers(path):
    parts = path.parent.parts
    marker = "отгруженные терминалы и шкафы"
    if marker not in parts:
        return set()
    return {p.zfill(5) for p in parts[parts.index(marker) + 1:]
            if re.fullmatch(r"[0-9]{5}|000[0-9]", p)}


def audit(table, native_rows=None, recorder_codes=None):
    records = []
    brs = defaultdict(list)
    confirmed_ekra = set()
    for digest, (name, raw_path) in table.items():
        name = name.casefold()
        path = PurePosixPath(raw_path.casefold().replace("\\", "/"))
        stem, ext = PurePosixPath(name).stem, PurePosixPath(name).suffix
        if ext == ".cfg":
            code = stem.partition("_")[0]
            if (EKRA_CODE.fullmatch(code)
                    and any("экра" in p or "ekra" in p for p in path.parent.parts)
                    and any(p.isdecimal() and p.lstrip("0") == code[-5:].lstrip("0")
                            for p in path.parent.parts)):
                confirmed_ekra.add(code)
            records.append((digest, name, path, stem))
        elif ext == ".brs":
            origin = bresler_origin(path, stem) if path.name == name else (
                "unknown", "basename_mismatch", "не определён", "", "", "")
            if native_rows is not None:
                native_rows.append((digest, name, str(path), *origin))
            brs[stem].append(origin)

    cfg_counts = Counter(stem for _, _, _, stem in records)
    for digest, name, path, stem in records:
        level, reason, group = "unknown", "no_rule", "не определён"
        terminal = re.match(r"^t([0-9]{4,5})(?:_|$)", stem)
        shipped = shipped_numbers(path)
        code = stem.partition("_")[0]
        scope = bresler_origin(path, stem)[3:] if path.name == name else ("", "", "")
        numeric = bool(re.fullmatch(r"[0-9]{8}", stem))
        header_codes = (recorder_codes or {}).get(digest, set())
        direct = bresler_origin(path, stem) if numeric else None
        if terminal:
            level, reason, group = "high", "terminal_name", "t" + terminal[1].zfill(5)
        elif path.name != name:
            reason = "basename_mismatch"
        elif direct and direct[1] in {"work_folder", "work_prefix_conflict", "work_in_collection"}:
            level, reason, group, *scope = direct
        elif EKRA_CODE.fullmatch(code) and "_" in stem:
            level = "medium" if code in confirmed_ekra else "low"
            reason = "ekra_number_corroborated" if code in confirmed_ekra else "long_terminal_candidate"
            group = code
        elif len(shipped) > 1:
            reason = "conflicting_terminal"
        elif numeric and any(
                "breseler" in p or "bresler" in p for p in path.parent.parts):
            origins = brs.get(stem, [])
            if len(origins) == 1:
                _, source_reason, group, *scope = origins[0]
                if source_reason == "object_and_prefix":
                    reason, group = "object_only", "не определён"
                elif source_reason == "work_folder" and cfg_counts[stem] == 1:
                    level = "medium"
                    reason = ("conversion_work_cfg_number" if header_codes == {str(int(stem[:3]))}
                              else "conversion_work_unique")
                elif origins[0][0] != "unknown":
                    level, reason = "low", "conversion_candidate_" + source_reason
                else:
                    reason = "no_attributable_brs"
            elif len(origins) > 1:
                reason = "multiple_brs_candidates"
            else:
                reason = "no_attributable_brs"
        elif shipped:
            level, reason, group = "medium", "shipped_folder", "t" + next(iter(shipped))
        ekra = EKRA_CODE.fullmatch(group)
        yield digest, level, reason, group, *scope, *(ekra.groups() if ekra else ("", "", ""))


def release_ids(root):
    """Имена полных пар CFG/DAT в указанной версии корпуса."""
    if not root.is_dir():
        raise NotADirectoryError(root)
    def fail(error):
        raise error
    ids = set()
    for _, _, names in os.walk(root, onerror=fail):
        names = {n.casefold() for n in names}
        ids.update(n[:-4] for n in names if re.fullmatch(r"[a-f0-9]{32}\.cfg", n)
                   and n[:-4] + ".dat" in names)
    if not ids:
        raise ValueError("В каталоге нет пар <32 hex>.cfg/.dat")
    return ids


def export_public(path, rows, ids):
    """Экспорт всех ID релиза. Псевдоним вычисляется только из публичных данных."""
    levels = {"high": "высокая", "medium": "средняя", "low": "низкая", "unknown": "не определён"}
    reasons = {
        "terminal_name": "номер в исходном имени",
        "shipped_folder": "каталог отгрузки",
        "work_folder": "согласованы рабочий каталог и номер",
        "work_in_collection": "рабочий каталог в сборной коллекции",
        "ekra_number_corroborated": "код семейства подтверждён структурой архива",
        "long_terminal_candidate": "предполагаемый код устройства в имени",
        "conversion_candidate_work_folder": "возможная связь с оригиналом в рабочем каталоге",
        "conversion_work_cfg_number": "рабочий каталог оригинала и номер регистратора в проверенном CFG",
        "conversion_work_unique": "однозначное имя конвертации и рабочий каталог оригинала",
        "conversion_candidate_work_in_collection": "возможная связь с оригиналом в сборной коллекции",
        "conversion_candidate_object_and_prefix": "возможная связь по объекту и префиксу оригинала",
    }
    matches = {row[0].lower(): row for row in rows if row[0].lower() in ids}
    groups = {}
    for record_id in sorted(matches):
        _, level, _, group, *_ = matches[record_id]
        if level != "unknown" and group not in groups:
            groups[group] = "R-" + uuid.uuid5(uuid.NAMESPACE_URL, "OscGrid/recorder/" + record_id).hex
    with path.open("x", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("ID записи", "ID группы регистратора", "Уверенность", "Основание"))
        for record_id in sorted(ids):
            if record_id not in matches:
                writer.writerow((record_id, "", levels["unknown"], "нет соответствия в архивной таблице"))
                continue
            _, level, reason, group, *_ = matches[record_id]
            basis = reasons[reason] if level != "unknown" else "недостаточно однозначных признаков"
            writer.writerow((record_id, groups.get(group, ""), levels[level], basis))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("table", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--release-dir", type=Path)
    parser.add_argument("--brs-output", type=Path)
    parser.add_argument("--public-output", type=Path, help="Публичная таблица для указанного --release-dir")
    parser.add_argument("--time-sources", type=Path, help="Приватный результат private_record_times.py")
    args = parser.parse_args()
    if args.public_output and not args.release_dir:
        parser.error("--public-output требует --release-dir")
    native_rows = []
    table = json.loads(args.table.read_bytes())
    codes = defaultdict(set)
    if args.time_sources:
        with args.time_sources.open(encoding="utf-8-sig") as stream:
            for item in csv.DictReader(stream):
                value = item["cfg_recorder"]
                codes[item["record_id"]].add(str(int(value)) if re.fullmatch(r"[0-9]{1,5}", value) else value)
    rows = list(audit(table, native_rows, codes))
    ids = release_ids(args.release_dir) if args.release_dir else None
    with args.output.open("x", newline="", encoding="utf-8") as stream:
        writer = csv.writer(stream)
        writer.writerow(("legacy_hash", "confidence", "evidence", "private_group_key",
                         "project", "object_key", "section",
                         "ekra_type", "ekra_variant_candidate", "ekra_serial_candidate",
                         "release_dir", "release_status", "release_id", "source_filename"))
        for row in rows:
            found = ids is not None and row[0].lower() in ids
            status = "not_checked" if ids is None else ("found" if found else "id_not_found")
            writer.writerow((*row, str(args.release_dir or ""), status, row[0].lower() if found else "", table[row[0]][0]))
    if args.public_output:
        export_public(args.public_output, rows, ids)
    if args.brs_output:
        with args.brs_output.open("x", newline="", encoding="utf-8") as stream:
            writer = csv.writer(stream)
            writer.writerow(("brs_hash", "name", "source_path", "confidence", "evidence",
                             "private_group_key", "project", "object_key", "section"))
            writer.writerows(native_rows)
    if ids is not None:
        print("release_ids", len(ids), "matched", sum(r[0].lower() in ids for r in rows))
    for reason in sorted({r[2] for r in rows}):
        counts = Counter(r[3] for r in rows if r[2] == reason)
        total = sum(counts.values())
        counts.pop("не определён", None)
        print(reason, total, "groups", len(counts), "with_2plus", sum(n >= 2 for n in counts.values()))


if __name__ == "__main__":
    main()
