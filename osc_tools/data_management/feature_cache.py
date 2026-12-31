"""Content and calculation checks shared by CSV and Parquet feature caches."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable, Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import BinaryIO

import numpy as np
import polars as pl

from osc_tools.features import feature_frame as features


def calculation_inputs(
    source: Path,
    nominals: Path | None,
    split: str,
    harmonics: int,
    h1_only: bool,
    window: int,
    rate: int,
) -> dict:
    """Common dependencies of both cache formats, independent of their normalization."""
    return {
        "formula": features.FORMULA,
        "split": split,
        "source": digest(source),
        "nominals": digest(nominals) if nominals is not None else None,
        "harmonics": harmonics,
        "h1_only": h1_only,
        "window": window,
        "rate": rate,
        "channels": list(features.RAW_CHANNELS),
        "numpy": np.__version__,
        "polars": pl.__version__,
    }


def numeric_samples(frame: pl.DataFrame) -> pl.DataFrame:
    """Accept only row keys that survive an exact text → Int64 → text round trip."""
    text = frame["sample"]
    numbers = text.cast(pl.Int64, strict=False)
    if numbers.null_count() or not numbers.cast(pl.String).equals(text):
        raise ValueError("noncanonical sample: expected exact Int64 text")
    return frame.with_columns(numbers)


def check_sample_step(group: pl.DataFrame) -> None:
    samples = group["sample"].to_numpy()
    # Один file_name задаёт одно непрерывное окно. Не склеиваем разрывы
    # и не сортируем исходные строки без подтверждённой временной сетки.
    bad = (samples[1:] <= samples[:-1]) | (np.diff(samples) != 1)
    if bad.any():
        i = int(bad.argmax())
        raise ValueError(f"nonconsecutive samples {samples[i]} -> {samples[i + 1]}")


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def read_manifest(path: Path) -> dict:
    if not path.is_file() or path.is_symlink():
        raise ValueError(f"incomplete feature cache: missing manifest {path.name}")
    info = json.loads(path.read_text(encoding="utf8"))
    if (
        not isinstance(info, dict)
        or not isinstance(info.get("inputs"), dict)
        or not info["inputs"]
    ):
        raise ValueError("invalid feature cache manifest")
    return info


@contextmanager
def verified_payload(output: Path, info: dict, expected: dict) -> Iterator[BinaryIO]:
    """Check the exact stream handed to the reader, including on in-memory hits."""
    if info["inputs"] != expected:
        raise ValueError("incompatible feature cache inputs")
    if not output.is_file() or output.is_symlink():
        raise ValueError("incomplete feature cache")
    with output.open("rb") as stream:
        if hashlib.file_digest(stream, "sha256").hexdigest() != info.get("sha256"):
            raise ValueError("damaged feature cache")
        stream.seek(0)
        yield stream


def publish_csv(
    output: Path,
    manifest: Path,
    frame: pl.DataFrame,
    expected: dict,
    signature: Callable[[], dict],
    *,
    replace: bool,
) -> dict:
    """Stage CSV first. A missing or stale manifest always prevents reuse."""
    with TemporaryDirectory(dir=output.parent) as tmp:
        csv = Path(tmp) / "features.csv"
        meta = Path(tmp) / "manifest.json"
        frame.write_csv(csv)
        info = {"inputs": expected, "sha256": digest(csv), "rows": frame.height}
        meta.write_text(
            json.dumps(info, ensure_ascii=False, allow_nan=False), encoding="utf8"
        )
        if expected != signature():
            raise ValueError("inputs changed during precomputation")
        if not replace:
            # Exclusive creation, including when a second writer raced the calculation.
            with output.open("xb"):
                pass
            try:
                with manifest.open("xb"):
                    pass
            except OSError:
                output.unlink()
                raise
        csv.replace(output)
        meta.replace(manifest)
        return info


def checked_frame(
    folder: Path,
    signature: Callable[[], dict],
    calculate: Callable[[], pl.DataFrame] | None = None,
) -> pl.DataFrame:
    """Validate the whole cache or publish a new directory after successful calculation."""
    expected = signature()
    if folder.exists() or folder.is_symlink():
        if not folder.is_dir() or folder.is_symlink():
            raise ValueError("expected a checked cache directory")
        manifest = folder / "manifest.json"
        output = folder / "features.parquet"
        info = read_manifest(manifest)
        with verified_payload(output, info, expected) as stream:
            frame = pl.read_parquet(stream)
        schema = [[k, str(v)] for k, v in frame.schema.items()]
        if schema != info.get("schema") or frame.height != info.get("rows"):
            raise ValueError("feature cache layout mismatch")
        return frame
    if calculate is None:
        raise FileNotFoundError(folder)
    frame = calculate()
    if frame.is_empty():
        raise ValueError("empty feature cache")
    folder.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=folder.parent) as tmp:
        staged = Path(tmp) / "cache"
        staged.mkdir()
        output = staged / "features.parquet"
        frame.write_parquet(output)
        if expected != signature():
            raise ValueError("inputs changed during precomputation")
        info = {
            "inputs": expected,
            "sha256": digest(output),
            "rows": frame.height,
            "schema": [[k, str(v)] for k, v in frame.schema.items()],
        }
        (staged / "manifest.json").write_text(
            json.dumps(info, ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )
        if folder.exists() or folder.is_symlink():
            raise FileExistsError(folder)
        staged.rename(folder)
    return frame
