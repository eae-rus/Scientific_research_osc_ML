"""Единая загрузка осциллограмм со строгой проверкой ошибок.

Время задаётся в секундах; аналоговые значения уже откалиброваны.
Форматы производителей используют необязательный адаптер OscFormats на .NET.
Для COMTRADE достаточно существующих зависимостей Python в проекте.
Подробности приведены в docs/reference/OSCILLOGRAM_FORMATS.md.
"""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tempfile
from types import SimpleNamespace
import warnings

import numpy as np
import polars as pl

from .format_detection import UnsupportedFormatError, detect_format
from .inventory import system_path


class OscillogramReadError(ValueError):
    """Парсер формата производителя отклонил запись или вернул некорректные данные."""


class MissingCompanionError(FileNotFoundError):
    """Связанный файл записи или конфигурации отсутствует либо найден неоднозначно."""


def _companions(path: Path, *names: str):
    wanted = {name.casefold(): [] for name in names}
    for entry in path.parent.iterdir():
        key = entry.name.casefold()
        if key in wanted and entry.is_file():
            wanted[key].append(entry)
    result = []
    for name in names:
        matches = wanted[name.casefold()]
        if len(matches) != 1:
            raise MissingCompanionError(f'Expected one companion {name!r} beside {path}; found {len(matches)}')
        result.append(matches[0])
    return tuple(result)


def _companion(path: Path, name: str) -> Path:
    return _companions(path, name)[0]


def _resolve_input(path):
    source = Path(path)
    if os.name == 'nt' and len(os.path.abspath(source)) >= 260:
        source = system_path(source)
    return source.resolve(strict=True)


def iter_oscillograms(root: str | Path):
    """Рекурсивно возвращает входные файлы без дублей DAT и продолжений ПАРМА.

    Части DFR/NDR остаются кандидатами: парсеры объединяют их по двоичным
    заголовкам, а не по именам файлов. Для устранения дублей составных записей
    ЭКРА при пакетном чтении используйте iter_ekra_records.
    Файлы WConfig и суточных трендов исключаются из входных файлов.
    """
    root = Path(root)
    scan_root = system_path(root)
    if not scan_root.is_dir():
        raise NotADirectoryError(root)
    for path in sorted(scan_root.rglob('*')):
        if not path.is_file():
            continue
        try:
            detect_format(path)
        except UnsupportedFormatError:
            continue
        if path.suffix.lower() == '.dat' or re.fullmatch(r'\.d0\d+', path.suffix.lower()):
            continue
        yield root / path.relative_to(scan_root)


@dataclass
class NativeOscillogram:
    """Запись производителя с интерфейсом чтения данных для существующих обработчиков.

    Метаданные каналов cfg сохраняют исходные коэффициенты A/B и признак P/S.
    Коэффициенты A/B уже применены к аналоговым массивам; повторная калибровка
    не требуется.
    """
    file_path: str
    format: str
    cfg: SimpleNamespace
    time: np.ndarray
    analog: list[np.ndarray]
    status: list[np.ndarray]
    recovery_requested: bool = False
    source_parts: tuple[Path, ...] = ()
    expected_samples: int | None = None
    wconfig: Path | None = None

    @property
    def total_samples(self):
        return len(self.time)

    @property
    def analog_channel_ids(self):
        return [c.name for c in self.cfg.analog_channels]

    @property
    def status_channel_ids(self):
        return [c.name for c in self.cfg.status_channels]

    @property
    def analog_count(self):
        return len(self.analog)

    @property
    def status_count(self):
        return len(self.status)

    @property
    def channels_count(self):
        return self.analog_count + self.status_count

    @property
    def frequency(self):
        return self.cfg.frequency

    @property
    def station_name(self):
        return self.cfg.station_name

    @property
    def rec_dev_id(self):
        return self.cfg.rec_dev_id

    @property
    def start_timestamp(self):
        return self.cfg.start_timestamp

    @property
    def trigger_timestamp(self):
        return self.cfg.trigger_timestamp

    def dataframe_channel_map(self):
        from osc_tools.core.channels import channel_map
        return channel_map(self.analog_channel_ids, self.status_channel_ids, style="native")

    def to_dataframe(self) -> pl.DataFrame:
        data = {"Time": self.time}
        for (kind, pos), name in self.dataframe_channel_map().items():
            data[name] = (self.analog if kind == "A" else self.status)[pos-1]
        return pl.DataFrame(data)


def _read_bridge_output(folder: Path, source: Path, recovery: bool) -> NativeOscillogram:
    metadata = json.loads((folder / 'metadata.json').read_text(encoding='utf-8-sig'))
    if metadata.pop('protocol') != 1:
        raise OscillogramReadError('Unsupported OscFormats protocol')
    count = metadata.pop('total_samples')
    kind = metadata.pop('format')
    names = metadata.pop('source_parts', None)
    expected = metadata.pop('expected_samples', None) or None
    parts = ()
    if names is not None:
        if (not isinstance(names, list) or not names or
                any(not isinstance(name, str) or Path(name).name != name for name in names)):
            raise OscillogramReadError('Invalid component list')
        parts = tuple(source.parent / name for name in names)
        if kind == 'parma':
            for i, part in enumerate(parts):
                suffix = part.suffix.lower()
                if (part.stem.casefold() != source.stem.casefold() or
                        (i == 0 and suffix != '.do') or
                        (i > 0 and (not re.fullmatch(r'\.d[0-9a-z]{2}', suffix)
                                    or int(suffix[2:], 36) != i))):
                    raise OscillogramReadError('Invalid PARMA component order')
        elif any(part.suffix.lower() != source.suffix.lower() for part in parts):
            raise OscillogramReadError('Invalid component list')
        if source not in parts or len(set(parts)) != len(parts) or any(
                system_path(p).is_symlink() or not system_path(p).is_file() for p in parts):
            raise OscillogramReadError('Missing or ambiguous component')
    na, nd = len(metadata['analog_channels']), len(metadata['status_channels'])
    if not isinstance(count, int) or count <= 0 or na + nd == 0:
        raise OscillogramReadError('Empty or invalid record')
    binary = folder / 'samples.bin'
    if binary.stat().st_size != count * (8 + 8 * na + nd):
        raise OscillogramReadError('Invalid bridge sample payload length')
    with binary.open('rb') as stream:
        time = np.fromfile(stream, dtype='<f8', count=count)
        analog = np.fromfile(stream, dtype='<f8', count=na * count).reshape(na, count)
        status = np.fromfile(stream, dtype='u1', count=nd * count).reshape(nd, count)
    if not np.all(np.isfinite(time)) or np.any(np.diff(time) <= 0):
        raise OscillogramReadError('Time must be finite and strictly increasing')
    if not np.all(np.isfinite(analog)) or np.any(status > 1):
        raise OscillogramReadError('Invalid channel samples')
    for key in ('start_timestamp', 'trigger_timestamp'):
        metadata[key] = datetime.fromisoformat(metadata[key])
    # Keep protocol fields for existing clients. COMTRADE aliases describe
    # the original calibration, never apply it again to the sample arrays.
    aliases = dict(n='index', ph='phase', ccbm='circuit', uu='unit', a='multiplier',
                   b='offset', pors='ps', min='min_value', max='max_value')
    for key in ('analog_channels', 'status_channels'):
        for channel in metadata[key]:
            for field, alias in aliases.items():
                if field in channel:
                    channel[alias] = channel[field]
        metadata[key] = [SimpleNamespace(**channel) for channel in metadata[key]]
    metadata.update(analog_count=na, status_count=nd, channels_count=na + nd)
    return NativeOscillogram(str(source), kind, SimpleNamespace(**metadata), time,
                             list(analog), list(status), recovery, parts, expected)


def load_oscillogram(path: str | Path, *, wconfig: str | Path | None = None,
                     recover_incomplete: bool = False, bridge: str | Path | None = None,
                     timeout: float = 120, dat_path: str | Path | None = None):
    """Возвращает Comtrade или NativeOscillogram; при ошибке выбрасывает исключение.

    Путь к адаптеру по умолчанию: build/osc_formats/OscFormats.dll.
    Его можно переопределить через OSC_FORMATS_BRIDGE или аргумент ``bridge``.
    Во время чтения сборка и загрузка зависимостей не выполняются.
    NDR требует явно указанного WConfig либо WConfig.<номер> рядом с записью.
    Восстановление доступно только для НЕВА и РЭС-3 и сопровождается предупреждением.
    """
    source = _resolve_input(path)
    requested = source
    kind = detect_format(source)
    if dat_path is not None and source.suffix.lower() != ".cfg":
        raise ValueError("dat_path requires a CFG input")
    if recover_incomplete and kind not in ('neva', 'res3'):
        raise ValueError('recover_incomplete is supported only for NEVA and RES-3')
    if kind == 'comtrade':
        from osc_tools.core.comtrade_custom import Comtrade
        rec = Comtrade()
        if source.suffix.lower() == '.cff':
            rec.load(str(source))
        else:
            if dat_path is None:
                cfg, dat = _companions(source, source.stem + '.cfg', source.stem + '.dat')
            else:
                cfg, dat = source, _resolve_input(dat_path)
                if (cfg.parent != dat.parent or dat.suffix.lower() != ".dat"
                        or cfg.stem.casefold() != dat.stem.casefold()):
                    raise ValueError("DAT does not belong to the indexed CFG")
            rec.load(str(cfg), str(dat))
        return rec
    if kind == 'parma' and source.suffix.lower() != '.do':
        source = _companion(source, source.stem + '.do')
    config = None
    if kind == 'ekra-ndr':
        config = _resolve_input(wconfig) if wconfig is not None else _companion(source, 'WConfig' + source.suffix)
    default = Path(__file__).resolve().parents[2] / 'build' / 'osc_formats' / 'OscFormats.dll'
    executable = Path(bridge or os.environ.get('OSC_FORMATS_BRIDGE', default)).resolve()
    if not executable.is_file():
        raise FileNotFoundError(f'OscFormats bridge not built: {executable}. See docs/reference/OSCILLOGRAM_FORMATS.md')
    command = [str(executable)]
    if executable.suffix.lower() == '.dll':
        dotnet = shutil.which('dotnet')
        if not dotnet:
            raise RuntimeError('Native formats require .NET 8 runtime (dotnet)')
        command.insert(0, dotnet)
    if recover_incomplete:
        warnings.warn('Incomplete final block recovery enabled; returned record may be truncated.',
                      UserWarning, stacklevel=2)
    with tempfile.TemporaryDirectory(prefix='osc-formats-') as temporary:
        command.extend([kind, str(source), temporary, str(recover_incomplete).lower()])
        if config is not None:
            command.append(str(config))
        result = subprocess.run(command, capture_output=True, text=True, encoding='utf-8',
                                errors='replace', timeout=timeout, check=False)
        if result.returncode:
            raise OscillogramReadError(f'{source.name}: {result.stderr.strip()}')
        record = _read_bridge_output(Path(temporary), source, recover_incomplete)
        if kind == 'parma' and record.source_parts and requested not in record.source_parts:
            raise OscillogramReadError('Requested PARMA part was not read')
        record.wconfig = config
        return record


def iter_ekra_records(paths, *, bridge=None):
    """Read each assembled DFR/NDR once per batch, preserving its physical inputs.

    Pass all candidate paths from an unchanged source tree. The decoder chooses
    siblings by header. Shared WConfig files do not identify recordings.
    """
    seen = set()
    for path in paths:
        source = _resolve_input(path)
        if system_path(source) in seen:
            continue
        kind = detect_format(source)
        if kind not in ('ekra-dfr', 'ekra-ndr'):
            raise UnsupportedFormatError('Expected an EKRA component')
        record = load_oscillogram(source, bridge=bridge)
        if record.format != kind or not record.source_parts:
            raise OscillogramReadError('Rebuild OscFormats with EKRA source_parts support')
        if kind == 'ekra-ndr' and record.expected_samples != record.total_samples:
            raise OscillogramReadError('Incomplete NDR recording')
        parts = {system_path(p) for p in record.source_parts}
        if not seen.isdisjoint(parts):
            raise OscillogramReadError('Overlapping EKRA recordings')
        seen.update(parts)
        yield record


class ReadOscillogram:
    """Строгий загрузчик с возвратом кортежа для работы совместно с прежним ReadComtrade."""

    def read_oscillogram(self, file_name, **kwargs):
        record = load_oscillogram(file_name, **kwargs)
        return record, record.to_dataframe()
