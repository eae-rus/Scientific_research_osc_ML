import pytest

from osc_tools.data_management import channel_phases
from osc_tools.data_management.channel_phases import has_phase_conflict, synchronize_cfg
from osc_tools.data_management.renaming import rename_analog_signals


@pytest.mark.parametrize("encoding", ["utf-8-sig", "cp1251"])
def test_synchronize_updates_only_explicit_phase_fields(encoding):
    cfg = (
        "Станция, , 2013\r\n"
        "4, 2A, 2D\n"
        "1, U | BusBar-1 | phase: N, A , , В, 0.1, 0, 0, -100, 100, 60, 1, S\r\n"
        "2, U | CableLine-1 | phase: CB,, , В, 0.1, 0, 0, -100, 100, 60, 1, S\r\n"
        "1, IFB | Bus-1 | close | phase: C, A, , 0\r\n"
        "2, MLsignal_1_1_1_1, A, , 0\r\n"
        "50"
    )
    expected = (
        cfg.replace("phase: N, A ,", "phase: N, N ,")
        .replace("phase: CB,,", "phase: CB,CB,")
        .replace("phase: C, A,", "phase: C, C,")
        .encode(encoding)
    )
    assert synchronize_cfg(cfg.encode(encoding)) == (expected, 2, 1)
    assert synchronize_cfg(expected) == (expected, 0, 0)


def test_distinguishes_conflicting_phase_from_empty_field():
    name = "U | BusBar-1 | phase: BC"
    assert has_phase_conflict(name, "CB")
    assert not has_phase_conflict(name, " ВС ")
    assert not has_phase_conflict(name, "")


def test_standardizing_analog_name_also_updates_phase(tmp_path):
    cfg = tmp_path / "record.cfg"
    cfg.write_text(
        "Station, , 2013\n1, 1A, 0D\n1, Uzero, A, , V, 1, 0, 0, -1, 1, 1, 1, S\n50\n",
        encoding="utf-8",
    )
    mapping = tmp_path / "mapping.csv"
    mapping.write_text(
        "Key,universal_code\nUzero | phase:A,U | BusBar-1 | phase: N\n", encoding="utf-8"
    )
    rename_analog_signals(str(tmp_path), str(mapping))
    assert cfg.read_text(encoding="utf-8").splitlines()[2] == (
        "1,U | BusBar-1 | phase: N, N, , V, 1, 0, 0, -1, 1, 1, 1, S"
    )


def test_atomic_update_retries_windows_file_lock(tmp_path, monkeypatch):
    cfg = tmp_path / "record.cfg"
    cfg.write_bytes(b"Station, , 2013\n1, 1A, 0D\n1,U | BusBar-1 | phase: N,A,,V,1,0,0,-1,1,1,1,S\n50\n")
    replace = channel_phases.os.replace
    attempts = []

    def replace_once_unlocked(*args):
        attempts.append(args)
        if len(attempts) == 1:
            error = PermissionError("sharing violation")
            error.winerror = 32
            raise error
        replace(*args)

    monkeypatch.setattr(channel_phases.os, "replace", replace_once_unlocked)
    monkeypatch.setattr(channel_phases, "sleep", lambda _: None)
    assert channel_phases._process_cfg(cfg, True) == (cfg, 1, 0, None)
    assert len(attempts) == 2
    assert list(tmp_path.iterdir()) == [cfg]
