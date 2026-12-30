"""Воспроизводимые train/validation/never-seen splits Phase 5."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Sequence

import numpy as np

from osc_tools.core.group_split import assign_keys as assign_keys

from .phase5_sources import DatasetSource


class IndexedDatasetSource(DatasetSource):
    """Read-only view источника по зафиксированному списку record indices."""

    def __init__(self, source: DatasetSource, indices: Sequence[int], split_name: str) -> None:
        self.source = source
        self.indices = tuple(int(index) for index in indices)
        self.name = source.name
        self.split_name = split_name

    def __len__(self) -> int:
        return len(self.indices)

    def get_metadata(self, idx: int) -> dict[str, object]:
        source_index = self.indices[idx]
        return self.source.get_metadata(source_index) | {
            "source_record_index": source_index,
            "split": self.split_name,
        }

    def load_signal(self, idx: int) -> np.ndarray:
        return self.source.load_signal(self.indices[idx])

    def get_provenance(self, idx: int) -> np.ndarray:
        return self.source.get_provenance(self.indices[idx])


def split_manifest_hash(manifest: dict[str, object]) -> str:
    payload = dict(manifest)
    payload.pop("sha256", None)
    return hashlib.sha256(
        json.dumps(payload, ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()


def write_split_manifest(path: Path, manifest: dict[str, object]) -> dict[str, object]:
    result = dict(manifest)
    result["sha256"] = split_manifest_hash(result)
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    Path(path).write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    return result
