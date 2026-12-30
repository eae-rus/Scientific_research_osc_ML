"""Immutable, opt-in feature cache for an explicitly selected input CSV."""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from pathlib import Path
from tempfile import TemporaryDirectory

import polars as pl


def digest(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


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
        if not all(p.is_file() and not p.is_symlink() for p in (manifest, output)):
            raise ValueError("incomplete feature cache")
        info = json.loads(manifest.read_text(encoding="utf8"))
        if not isinstance(info, dict) or info.get("inputs") != expected:
            raise ValueError("incompatible feature cache inputs")
        with output.open("rb") as stream:
            if hashlib.file_digest(stream, "sha256").hexdigest() != info.get("sha256"):
                raise ValueError("damaged feature cache")
            stream.seek(0)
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
