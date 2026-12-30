"""Read-only stage 10 inventory of historical CSV row keys and CV membership."""

from __future__ import annotations

import csv
import json
from collections import Counter
from collections.abc import Mapping
from pathlib import Path

import polars as pl

from .source_splits import SplitLinks, identity

_KEYS = ["file_name", "sample"]


def _keys(path: Path, *, labels: bool = False) -> pl.DataFrame:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        header = next(csv.reader(stream, strict=True), [])
    if any(header.count(key) != 1 for key in _KEYS):
        raise ValueError(f"{path.name}: expected one file_name and one sample")
    # Read identifiers as strings so leading zeros survive the comparison.
    columns = _KEYS + (
        [col for col in header if col.startswith("ML_")] if labels else []
    )
    if len(columns) != len(set(columns)):
        raise ValueError(f"{path.name}: duplicate ML column")
    rows = pl.read_csv(path, columns=columns, infer_schema=False).select(columns)
    if rows.is_empty() or any(
        rows[key].null_count() or (rows[key] == "").any() for key in _KEYS
    ):
        raise ValueError(f"{path.name}: empty keys or CSV")
    return rows


def _compare(expected: pl.DataFrame, actual: pl.DataFrame) -> dict:
    """Compare multisets. Reordering is recorded independently of missing rows."""
    delta = (
        pl.concat(
            [
                expected.with_columns(pl.lit(1, dtype=pl.Int64).alias("balance")),
                actual.with_columns(pl.lit(-1, dtype=pl.Int64).alias("balance")),
            ]
        )
        .group_by(_KEYS)
        .agg(pl.col("balance").sum())
    )
    balance = delta["balance"]
    missing = balance.clip(lower_bound=0).sum()
    extra = -balance.clip(upper_bound=0).sum()
    return {
        "expected": expected.height,
        "actual": actual.height,
        "common": expected.height - missing,
        "missing": missing,
        "extra": extra,
        "same_order": expected.equals(actual),
        "examples": delta.filter(pl.col("balance") != 0).sort(_KEYS).head(5).to_dicts(),
    }


def _membership(
    expected: set[str], parts: dict[str, list[str]], links: SplitLinks
) -> dict:
    counts = Counter(name for names in parts.values() for name in names)
    links_report = links.audit(parts)
    sides = {}
    for part, names in parts.items():
        sources = Counter(identity(name)[0] for name in set(names))
        sides[part] = {
            "names": sources.total(),
            "sources": len(sources),
            "names_sharing_source": sum(sources[h] for h in links_report["sources"]),
        }
    return {
        "sides": sides,
        "missing_names": sorted(expected - counts.keys()),
        "extra_names": sorted(counts.keys() - expected),
        "repeated_names": {
            name: counts[name] for name in sorted(counts) if counts[name] > 1
        },
        **links_report,
    }


def _audit_cv(path: Path, expected: set[str], links: SplitLinks) -> dict:
    doc = json.loads(path.read_text(encoding="utf-8-sig"))
    folds = doc["folds"]
    if not isinstance(folds, list) or len(folds) < 2:
        raise ValueError("expected at least two folds")
    reports = []
    seen = set()
    test_counts = Counter()
    for fold in folds:
        number = fold["fold"]
        if type(number) is not int or number < 1 or number in seen:
            raise ValueError("invalid or repeated fold number")
        seen.add(number)
        parts = {"train": fold["train_files"], "test": fold["test_files"]}
        if any(
            not isinstance(names, list)
            or not names
            or any(not isinstance(name, str) for name in names)
            for names in parts.values()
        ):
            raise ValueError("expected nonempty CV file lists")
        test_counts.update(parts["test"])
        reports.append({"fold": number, **_membership(expected, parts, links)})
    return {
        "folds": reports,
        "declared_counts_match": doc["n_splits"] == len(folds)
        and doc["total_files"] == len(expected),
        "test_frequency_errors": {
            name: test_counts[name]
            for name in sorted(expected)
            if test_counts[name] != 1
        },
    }


def audit_release(
    source: Path,
    parts: Mapping[str, Path],
    *,
    links: SplitLinks | None = None,
    caches: Mapping[str, Path] | None = None,
    cv: Path | None = None,
) -> dict:
    """Compare keys in source, disjoint sides and optional legacy CSV caches.

    This does not load features, infer event links or establish cache compatibility.
    Each CV fold lists unique full names, while CSV row multiplicity is significant.
    """
    if not {"train", "test"} <= parts.keys() <= {"train", "validation", "test"}:
        raise ValueError("expected train and test with optional validation")
    if caches and not caches.keys() <= parts.keys():
        raise ValueError("cache without matching partition")
    supplied = links is not None
    links = links or SplitLinks({}, {})
    original = _keys(source)
    expected = set(original["file_name"])
    frames = {part: _keys(path) for part, path in parts.items()}
    names = {part: sorted(set(frame["file_name"])) for part, frame in frames.items()}
    result = {
        "links_supplied": supplied,
        "rows": _compare(original, pl.concat(list(frames.values()))),
        "membership": _membership(expected, names, links),
        "caches": {
            part: _compare(frames[part], _keys(path))
            for part, path in (caches or {}).items()
        },
    }
    if cv is not None:
        result["cv"] = _audit_cv(cv, expected, links)
    return result


def compare_labels(before: Path, after: Path) -> dict:
    """Compare binary ML columns only on one-to-one CSV keys. Never impute labels.

    Report text changes separately from transitions between 0, 1, missing and
    invalid. Non-unique keys on either side have no approved pairing of rows.
    """
    left = _keys(before, labels=True)
    right = _keys(after, labels=True)
    old = left.columns[len(_KEYS) :]
    new = right.columns[len(_KEYS) :]
    common = [c for c in old if c in new]
    if not common:
        raise ValueError("no shared ML columns")

    def unique_rows(frame: pl.DataFrame, index: str) -> pl.DataFrame:
        keys = frame.select(_KEYS)
        return keys.with_row_index(index).filter(~keys.is_duplicated())

    pairs = unique_rows(left, "a").join(unique_rows(right, "b"), on=_KEYS, how="inner")

    def classify(values: pl.Series) -> pl.Series:
        # Служебные пропуски при чтении DatasetManager не означают отрицательную метку.
        stripped = values.str.strip_chars()
        missing = values.is_null() | stripped.str.to_lowercase().is_in(
            ["", "na", "nan", "null"]
        )
        numbers = stripped.cast(pl.Float64, strict=False)
        valid = numbers.is_in([0.0, 1.0]).fill_null(False)
        return (
            numbers.cast(pl.Int8, strict=False)
            .zip_with(valid, pl.Series([-2], dtype=pl.Int8))
            .set(missing, -1)
        )

    counts = {}
    for column in common:
        a = left[column].gather(pairs["a"])
        b = right[column].gather(pairs["b"])
        x, y = classify(a), classify(b)
        counts[column] = {
            "text_changed": int((~a.eq_missing(b)).sum()),
            "binary_changed": int(((x >= 0) & (y >= 0) & (x != y)).sum()),
            "missing_before": int((x == -1).sum()),
            "missing_after": int((y == -1).sum()),
            "missing_to_zero": int(((x == -1) & (y == 0)).sum()),
            "missing_to_one": int(((x == -1) & (y == 1)).sum()),
            "binary_to_missing": int(((x >= 0) & (y == -1)).sum()),
            "invalid_before": int((x == -2).sum()),
            "invalid_after": int((y == -2).sum()),
        }
    return {
        "paired_rows": pairs.height,
        "unpaired_before": left.height - pairs.height,
        "unpaired_after": right.height - pairs.height,
        "removed": [c for c in old if c not in new],
        "added": [c for c in new if c not in old],
        "columns": counts,
    }
