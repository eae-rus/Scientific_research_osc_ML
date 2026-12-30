"""Compatibility adapter for callers expecting a pair of nullable results."""

import traceback
from pathlib import Path

from osc_tools.io.oscillogram import ReadOscillogram


class ReadComtrade:
    """Keep the legacy error contract. Strict callers use load_oscillogram."""

    def read_comtrade(self, file_name, *, dat_path=None):
        try:
            # Preserve the historical same-stem shortcut for callers iterating a folder.
            # Fall back to case-insensitive discovery for mixed suffixes and DAT inputs.
            path = Path(file_name)
            if dat_path is None and path.suffix.lower() == ".cfg":
                candidate = path.with_suffix(".dat")
                if candidate.is_file():
                    dat_path = candidate
            return ReadOscillogram().read_oscillogram(path, dat_path=dat_path)
        except Exception as exc:  # noqa: BLE001 - legacy callers require (None, None) for reader failures
            print(
                f"[ERROR] Произошла критическая ошибка при обработке файла: {Path(str(file_name)).name}"
            )
            print(f"Тип ошибки: {type(exc).__name__}")
            print(f"Сообщение: {exc}")
            print("Полная трассировка ошибки:")
            traceback.print_exc()
            return None, None
