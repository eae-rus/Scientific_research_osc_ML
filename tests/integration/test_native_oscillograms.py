"""Необязательные интеграционные проверки по независимым сохранённым экспортам производителей.

Укажите APScilloscope/Tests/ExternalFormats.Parity/Corpus в APS_FORMAT_CORPUS
и предварительно соберите адаптер. Исходные пользовательские записи и архивы
не копируются в git.
"""
import os
import csv
import io
import hashlib
import json
import struct
import shutil
from datetime import datetime
from pathlib import Path
import zipfile

import numpy as np
import pytest

from osc_tools.io.inventory import system_path
from osc_tools.io.analog_trace import analog_fingerprint
from osc_tools.io.oscillogram import iter_ekra_records, iter_oscillograms, load_oscillogram, OscillogramReadError


def vendor_reference(folder, kind):
    """Независимо читает сохранённые экспорты с учётом особенностей CFG производителей.

    Вспомогательная функция не использует двоичные декодеры форматов производителей.
    РЭС-3 экспортирует в OEM866, остальные производители — в CP1251.
    В прежних вариантах CFG строки аналоговых и дискретных каналов содержат
    соответственно 10 и 3 поля. Etc.exe может использовать десятичную запятую
    в строке единственной частоты дискретизации.
    """
    with zipfile.ZipFile(folder / 'Reference.zip') as archive:
        cfg_name, = [n for n in archive.namelist() if n.lower().endswith('.cfg')]
        dat_name, = [n for n in archive.namelist() if n.lower().endswith('.dat')]
        text = archive.read(cfg_name).decode('cp866' if kind == 'res3' else 'cp1251')
        payload = archive.read(dat_name)
    rows = [r for r in csv.reader(io.StringIO(text)) if r]
    na, nd = int(rows[1][1][:-1]), int(rows[1][2][:-1])
    analog = rows[2:2 + na]
    digital = rows[2 + na:2 + na + nd]
    # WinBres записывает запятую без кавычек внутри имени одного дискретного канала BRS.
    if kind == 'bresler':
        if folder.name == 'bresler-88c203fefe':
            # В этом эталоне WinBres граница фазы и цепи неоднозначна.
            # Имя остаётся во втором поле, шкала задаётся девятью последними.
            assert all(len(r) in (13, 14) for r in analog)
            analog = [r if len(r) == 13 else [*r[:2], None, None, *r[-9:]] for r in analog]
        digital = [r if len(r) == 5 else [r[0], ','.join(r[1:-3]), *r[-3:]] for r in digital]
    offset = 2 + na + nd
    assert rows[offset + 1] == ['1']
    rate = rows[offset + 2]
    if kind == 'ekra-ndr' and len(rate) == 3:
        assert len(rate[1]) == 6 and all(p.isdigit() for p in rate)
        rate = [rate[0] + '.' + rate[1], rate[2]]
    frequency, count = float(rate[0]), int(rate[1])
    encoding = rows[offset + 5][0].strip()
    if encoding == 'ASCII':
        values = np.loadtxt(io.BytesIO(payload.rstrip(b'\x1a\r\n \t')), delimiter=',', ndmin=2)
        raw, status = values[:, 2:2 + na].T, values[:, 2 + na:].T
    else:
        assert encoding == 'BINARY'
        dtype = np.dtype([('n', '<u4'), ('time', '<u4'), ('analog', '<i2', na),
                          ('digital', '<u2', (nd + 15) // 16)])
        values = np.frombuffer(payload, dtype=dtype)
        raw = values['analog'].T
        status = np.array([(values['digital'][:, i // 16] >> (i % 16)) & 1 for i in range(nd)])
    assert raw.shape == (na, count) and status.shape == (nd, count)
    calibrated = np.array([v * float(row[5]) + float(row[6]) for v, row in zip(raw, analog)])
    return analog, digital, np.arange(count) / frequency, calibrated, status


@pytest.fixture
def corpus():
    value = os.environ.get('APS_FORMAT_CORPUS')
    if not value:
        pytest.skip('Set APS_FORMAT_CORPUS to run independent vendor comparisons')
    path = Path(value)
    assert path.is_dir(), f'Missing corpus: {path}'
    return path


def test_parma_delta_tail_and_missing_part(tmp_path):
    if not os.environ.get('OSC_FORMATS_BRIDGE'):
        pytest.skip('Set OSC_FORMATS_BRIDGE to run the PARMA decoder')
    # Two channels, 36 initial samples and two delta windows. The final
    # partial windows use 3 and 2 bits per sample respectively.
    file = bytearray(261)
    file[:3] = b'040'
    struct.pack_into('<H', file, 259, len(file))
    for bits in (3, 2):
        header = bytearray(118)
        header[2:4] = b'IA'
        struct.pack_into('<f', header, 80, 1800)
        struct.pack_into('<fff', header, 86, 1, 1, 1)
        struct.pack_into('<H', header, 110, 3)
        payload = struct.pack('<ih36hB', 192, 36, *([100] * 36), (bits - 1) * 17)
        payload += bytes((36 * bits + 7) // 8)
        payload += sum(1 << (bits * i) for i in range(24)).to_bytes(4 * bits, 'little')
        struct.pack_into('<II', header, 68, len(header), len(payload))
        file.extend(header + payload)
    main = tmp_path / 'sample.DO'
    main.write_bytes(file)
    part = tmp_path / 'sample.D01'
    part.write_bytes(file)
    rec = load_oscillogram(part)
    assert rec.source_parts == (main, part)
    for channel in rec.analog:
        np.testing.assert_allclose(channel, ([100] * 72 + [99] * 23) * 2, rtol=1e-12)
    part.rename(tmp_path / 'sample.D02')
    with pytest.raises(OscillogramReadError, match='Incomplete PARMA'):
        load_oscillogram(main)


@pytest.mark.parametrize('case', [
    'parma-17204f0f27', 'parma-1891ec332c', 'parma-af82304767',
    'ekra-dfr-226626dd23', 'bresler-a504a36c6a',
    'ekra-ndr-065c8f74bb', 'res3-451ad72380', 'blackbox-bd42857269', 'bresler-88c203fefe',
])
def test_frozen_vendor_samples(corpus, case):
    folder = corpus / case
    source = next(iter_oscillograms(folder / 'Input'))
    native = load_oscillogram(source)
    analog, digital, time, samples, status = vendor_reference(folder, native.format)
    assert np.isfinite(samples).all(), "Non-finite vendor samples require separate investigation"
    assert native.total_samples == len(time)
    assert native.analog_channel_ids == [row[1] for row in analog]
    assert native.status_channel_ids == [row[1] for row in digital]
    np.testing.assert_allclose(native.time, time, rtol=0, atol=2e-6)
    np.testing.assert_array_equal(native.status, status)
    aligned = []
    for actual, expected, meta, ref in zip(native.analog, samples,
                                          native.cfg.analog_channels, analog):
        # Сравниваем значения в одной шкале первичных или вторичных величин.
        # Сохранённые экспорты BRS/DFR могут менять шкалу.
        # Эталонный экспорт дополнительно квантует отсчёты АЦП.
        factor = 1.0
        if native.format in ('bresler', 'ekra-dfr', 'ekra-ndr'):
            units = {'В': 'V', 'А': 'A'}
            assert units.get(meta.unit, meta.unit) == units.get(ref[4], ref[4])
        ps = ref[12] if len(ref) == 13 else 'S'
        if meta.pors != ps:
            factor = meta.primary / meta.secondary if meta.pors == 'S' else meta.secondary / meta.primary
        aligned.append(actual.astype(float) * factor)
        if native.format == 'blackbox':
            # bb2cmt повторно квантует отсчёты АЦП и округляет A/B до шести значащих цифр.
            # Парсер формата производителя сохраняет исходные значения с плавающей точкой.
            low, high = min(0, meta.min), max(.000001, meta.max)
            adc = np.floor((actual - low) * (900000 / (high - low)) + .5)
            exported = adc * float(ref[5]) + float(ref[6])
            np.testing.assert_allclose(exported, expected, rtol=0, atol=abs(float(ref[5])) * 1.1)
            continue
        np.testing.assert_allclose(actual * factor, expected,
                                   rtol=3e-6, atol=abs(float(ref[5])) * 1.1 + 1e-6)
    if native.format in ('bresler', 'ekra-dfr', 'ekra-ndr'):
        exact = analog_fingerprint(aligned).ordered == analog_fingerprint(samples).ordered
        assert exact == np.array_equal(aligned, samples)
        assert exact == (native.format == 'ekra-ndr')


def test_ndr_historical_views_against_vendor(corpus):
    from osc_tools.io.analog_trace import analog_view
    from osc_tools.io.discrete_trace import decode

    folders = sorted(corpus.glob("ekra-ndr-*"))
    assert len(folders) >= 7
    for folder in folders:
        with zipfile.ZipFile(folder / 'Reference.zip') as archive:
            pair = {Path(k).suffix.lower(): archive.read(k) for k in archive.namelist()}
        cfg, dat = pair[".cfg"], pair[".dat"]
        _, _, time, values, status = vendor_reference(folder, "ekra-ndr")
        encoding, _, header, clock, scaled = analog_view(cfg, dat, ekra_ndr=True)
        record = decode(cfg, dat, encoding, ekra_ndr=True)
        assert record.rate == header[1]
        np.testing.assert_array_equal(np.arange(len(time)) / record.rate, time)
        np.testing.assert_array_equal(record.ticks, clock[:, 1])
        np.testing.assert_array_equal(scaled.T, values)
        np.testing.assert_array_equal(record.bits[:, :len(record.names)].T, status)


@pytest.mark.parametrize('case,count', [
    ('ekra-dfr-226626dd23', 2), ('ekra-dfr-294cd77cd6', 9), ('ekra-dfr-9566150fe5', 3),
])
def test_dfr_any_part_is_same_record(corpus, case, count, tmp_path):
    parts = list(iter_oscillograms(corpus / case / 'Input'))
    assert len(parts) == count
    first = load_oscillogram(parts[0])
    other, = iter_oscillograms(corpus / 'ekra-dfr-4ef5d4399e' / 'Input')
    shutil.copyfile(other, tmp_path / 'unrelated.dfr')
    copies = [shutil.copyfile(part, tmp_path / f'part-{count-i}.DFR') for i, part in enumerate(parts)]
    batch = list(iter_ekra_records([*reversed(copies), tmp_path / 'unrelated.dfr', *copies]))
    assert len(batch) == 2
    assert set(batch[0].source_parts) == set(copies)
    assert batch[1].source_parts == (tmp_path / 'unrelated.dfr',)
    for copy in copies:
        rec = load_oscillogram(copy)
        assert rec.source_parts == batch[0].source_parts
        assert rec.cfg == first.cfg
        np.testing.assert_array_equal(first.time, rec.time)
        np.testing.assert_array_equal(first.analog, rec.analog)
        np.testing.assert_array_equal(first.status, rec.status)


def test_ndr_batch_keeps_records_and_config_numbers_separate(corpus, tmp_path):
    expected = {}
    for case, suffix in [('ekra-ndr-33fe7f5e57', '.017'), ('ekra-ndr-de3de4fc08', '.017'),
                         ('ekra-ndr-33fe7f5e57', '.018')]:
        folder = corpus / case / 'Input'
        config, = [p for p in folder.iterdir() if p.stem.lower() == 'wconfig']
        target = tmp_path / ('WConfig' + suffix)
        if target.exists():
            assert target.read_bytes() == config.read_bytes()
        else:
            shutil.copyfile(config, target)
        parts = list(iter_oscillograms(folder))
        copies = frozenset(shutil.copyfile(p, tmp_path / p.with_suffix(suffix).name) for p in parts)
        expected[copies] = (target, load_oscillogram(parts[0]))

    paths = list(iter_oscillograms(tmp_path))
    assert len(paths) == 6
    for record in iter_ekra_records([*reversed(paths), *paths]):
        config, original = expected.pop(frozenset(record.source_parts))
        assert record.wconfig == config
        np.testing.assert_array_equal(record.time, original.time)
        np.testing.assert_array_equal(record.analog, original.analog)
        np.testing.assert_array_equal(record.status, original.status)
    assert not expected


@pytest.mark.parametrize('case', ['ekra-ndr-33fe7f5e57', 'ekra-ndr-de3de4fc08'])
def test_ndr_any_fragment_requires_matching_config(corpus, case, tmp_path):
    folder = corpus / case / 'Input'
    parts = list(iter_oscillograms(folder))
    assert len(parts) == 2
    first = load_oscillogram(parts[0])
    config, = [p for p in folder.iterdir() if p.stem.lower() == 'wconfig']
    copies = [shutil.copyfile(part, tmp_path / part.name) for part in parts]
    (tmp_path / 'WConfig.017').write_bytes(b'wrong terminal')
    with pytest.raises(FileNotFoundError):
        load_oscillogram(copies[0])
    shutil.copyfile(config, tmp_path / config.name)
    assembled, = iter_ekra_records([*reversed(copies), *copies])
    assert assembled.source_parts == tuple(sorted(copies))
    assert assembled.wconfig == tmp_path / config.name
    assert assembled.total_samples == assembled.expected_samples
    for copy in copies:
        rec = load_oscillogram(copy)
        assert rec.cfg == first.cfg
        np.testing.assert_array_equal(first.time, rec.time)
        np.testing.assert_array_equal(first.analog, rec.analog)
        np.testing.assert_array_equal(first.status, rec.status)
    copies[-1].unlink()
    with pytest.raises(OscillogramReadError, match='Incomplete NDR'):
        list(iter_ekra_records(copies[:1]))


@pytest.mark.parametrize('case,available,declared', [
    ('ekra-ndr-065c8f74bb', 672, 3000),
    ('ekra-ndr-776c1f0ca8', 2328, 3000),
    ('ekra-ndr-d9a76131e1', 462, 2790),
    ('ekra-ndr-39f506c25e', 558, 558),
    ('ekra-ndr-e55b75376a', 582, 582),
])
def test_ndr_single_part_completeness(corpus, case, available, declared):
    source, = iter_oscillograms(corpus / case / 'Input')
    record = load_oscillogram(source)
    assert (record.total_samples, record.expected_samples) == (available, declared)
    if available == declared:
        result, = iter_ekra_records([source, source])
        assert result.source_parts == (source.resolve(),)
    else:
        with pytest.raises(OscillogramReadError, match='Incomplete NDR'):
            list(iter_ekra_records([source]))


def test_long_and_short_dfr_paths_form_one_record(corpus, tmp_path):
    first, second = iter_oscillograms(corpus / 'ekra-dfr-226626dd23' / 'Input')
    folder = tmp_path / ('folder' * 16)
    folder.mkdir()
    short = folder / 'first.dfr'
    long = folder / ('segment' * 24 + '.dfr')
    shutil.copyfile(first, short)
    shutil.copyfile(second, system_path(long))
    try:
        assert set(iter_oscillograms(tmp_path)) == {short, long}
        for paths in ((short, long), (long, short)):
            rec, = iter_ekra_records(paths)
            assert {system_path(x) for x in rec.source_parts} == {system_path(short), system_path(long)}
    finally:
        system_path(long).unlink()


def test_bresler_raw_physical_channels(corpus):
    """Compare every physical sample to the unfiltered WinBres BRSRAW1 export."""
    folders = sorted(corpus.glob('bresler-*'))
    assert len(folders) >= 39
    for folder in folders:
        source, = iter_oscillograms(folder / 'Input')
        info = json.loads((folder / 'parser-reference.json').read_text(encoding='utf-8-sig'))
        assert info['filter_discrete_signals'] is False
        assert [item['sha256'] for item in info['input_files']] == [hashlib.sha256(source.read_bytes()).hexdigest()]
        archive = folder / 'ParserReference.zip'
        assert hashlib.sha256(archive.read_bytes()).hexdigest() == info['archive_sha256']
        with zipfile.ZipFile(archive) as z:
            payload = z.read('record.brsraw')
        assert [item['sha256'] for item in info['files']] == [hashlib.sha256(payload).hexdigest()]
        raw = io.BytesIO(payload)

        def string():
            size = 0
            for shift in range(0, 35, 7):
                byte, = raw.read(1)
                size |= (byte & 127) << shift
                if byte < 128:
                    return raw.read(size).decode('utf8')
            raise ValueError('invalid BRSRAW string')

        assert string() == 'BRSRAW1'
        string(), string()  # Station and device identifiers stay private.
        start, trigger, rate, count, na, nd = struct.unpack('<qqdiii', raw.read(36))
        rec = load_oscillogram(source)
        assert (rec.total_samples, rec.analog_count, rec.status_count) == (count, na, nd)
        assert rec.cfg.sample_rates == [[rate, count]]
        for ticks, stamp in [(start, rec.cfg.start_timestamp), (trigger, rec.cfg.trigger_timestamp)]:
            delta = stamp - datetime.min
            assert ticks // 10 == (delta.days * 86400 + delta.seconds) * 1000000 + delta.microseconds
        for meta, actual in zip(rec.cfg.analog_channels, rec.analog, strict=True):
            assert string() == meta.name.strip()
            string(), string()  # Phase and circuit inference is audited separately.
            unit = string()
            aliases = str.maketrans('ВАм', 'VAm')
            assert unit.translate(aliases) == meta.unit.translate(aliases)
            ratio, secondary, a, b = struct.unpack('<d?dd', raw.read(25))
            assert secondary == (meta.ps == 'S')
            np.testing.assert_allclose([meta.primary / meta.secondary, meta.multiplier, meta.offset],
                                       [ratio, a, b], rtol=1e-12, atol=1e-12)
            assert struct.unpack('<i', raw.read(4))[0] == count
            adc = np.frombuffer(raw.read(4 * count), '<f4').astype(float)
            np.testing.assert_allclose(actual, adc * a + b, rtol=1e-12, atol=1e-12)
        for meta, actual in zip(rec.cfg.status_channels, rec.status, strict=True):
            # The raw WinBres oracle replaces commas with dots, unlike Reference.zip.
            assert string() == meta.name.strip().replace(',', '.')
            assert struct.unpack('<i', raw.read(4))[0] == count
            np.testing.assert_array_equal(actual, np.frombuffer(raw.read(count * 4), '<f4'))
        assert raw.read() == b''


def test_bresler_fp_physical_bits_and_export_shift(corpus, tmp_path):
    folder = corpus / 'bresler-802479bfe1'
    source, = iter_oscillograms(folder / 'Input')
    data = source.read_bytes()
    rec = load_oscillogram(source)
    # This fixed fp/v2 fixture has 48 ADC bytes and 6 input bytes per 136-byte frame.
    words = np.ndarray((4200, 6), dtype='u1', buffer=data, offset=52, strides=(136, 1))
    np.testing.assert_array_equal(rec.status, np.unpackbits(words, axis=1, bitorder='little').T)
    analog, digital, time, samples, status = vendor_reference(folder, 'bresler')
    assert rec.analog_channel_ids == [row[1] for row in analog]
    np.testing.assert_allclose(rec.time, time, rtol=0, atol=2e-6)
    for meta, row, actual, expected in zip(rec.cfg.analog_channels, analog, rec.analog, samples, strict=True):
        factor = 1.0
        if meta.ps != row[12]:
            factor = meta.primary / meta.secondary if meta.ps == 'S' else meta.secondary / meta.primary
        np.testing.assert_allclose(actual * factor, expected, rtol=3e-6, atol=abs(float(row[5])) * 1.1 + 1e-6)
    assert rec.status_channel_ids == [row[1] for row in digital]
    assert np.flatnonzero(np.any(rec.status != status, axis=1)).tolist() == [14]
    edges = np.flatnonzero(np.diff(rec.status[14]))
    assert len(edges) == 8
    assert np.count_nonzero(rec.status[14] != status[14]) == 16
    np.testing.assert_array_equal(np.flatnonzero(np.diff(status[14])), edges + 2)
    broken = tmp_path / 'bad.brs'
    broken.write_bytes(data[:-4] + bytes(4))
    with pytest.raises(OscillogramReadError):
        load_oscillogram(broken)


def test_bresler_corrupt_settings_do_not_fall_back(corpus, tmp_path):
    source, = iter_oscillograms(corpus / 'bresler-a504a36c6a' / 'Input')
    data = bytearray(source.read_bytes())
    na, nd, nr, nl = struct.unpack_from('<4H', data, 182)
    pos = 192 + 13 * na + 4 - na % 4
    pos = (pos + 2 + 2 * struct.unpack_from('<H', data, pos)[0] + 3) & ~3
    pos = (pos + 2 * sum((n + 7) // 8 for n in (nd, nr, nl)) + 3) & ~3
    length, = struct.unpack_from('<i', data, pos)
    assert length > 0
    broken = tmp_path / 'bad.brs'
    data[pos + 3 + length] ^= 1
    broken.write_bytes(data)
    with pytest.raises(OscillogramReadError):
        load_oscillogram(broken)
    struct.pack_into('<i', data, pos, 0)
    broken.write_bytes(data)
    with pytest.raises(OscillogramReadError):
        load_oscillogram(broken)


def test_res3_recovery_is_explicit(corpus):
    source = next(iter_oscillograms(corpus / 'res3-1192eef1aa' / 'Input'))
    with pytest.raises(OscillogramReadError):
        load_oscillogram(source)
    with pytest.warns(UserWarning, match='truncated'):
        record = load_oscillogram(source, recover_incomplete=True)
    assert record.total_samples > 0
    assert record.recovery_requested


def test_neva_recovery_keeps_whole_frames(corpus):
    source = next(iter_oscillograms(corpus / 'neva-35ca3dfe29' / 'Input'))
    with pytest.warns(UserWarning):
        record = load_oscillogram(source, recover_incomplete=True)
    assert record.total_samples > 0
    assert np.all(np.diff(record.time) > 0)
    assert all(len(a) == record.total_samples for a in record.analog + record.status)


def test_legacy_reader_accepts_native_record(corpus):
    from osc_tools.data_management.comtrade_processing import ReadComtrade
    source = next(iter_oscillograms(corpus / 'bresler-a504a36c6a' / 'Input'))
    record, frame = ReadComtrade().read_comtrade(source)
    assert record.format == 'bresler'
    assert frame.shape == (record.total_samples, 1 + record.channels_count)


def test_corrupt_native_file_is_rejected(corpus, tmp_path):
    source = next(iter_oscillograms(corpus / 'blackbox-bd42857269' / 'Input'))
    broken = tmp_path / 'broken.bb'
    broken.write_bytes(source.read_bytes()[:100])
    with pytest.raises(OscillogramReadError):
        load_oscillogram(broken)
