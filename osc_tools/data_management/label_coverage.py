"""Coverage of source annotations, separate from a model's prediction scores."""

from collections.abc import Sequence

import numpy as np
import polars as pl

from osc_tools.io.sample_table import classify_label
from osc_tools.ml.labels import add_base_labels, get_ml_columns

from .source_splits import SplitLinks, identity

EXCLUDED_2A = frozenset({"ML_2_4", "ML_2_4_2", "ML_3_3_2", "ML_3_4_2", "ML_3_5"})
SUBTYPE_POLICY = "2A+3A"
PRESENT = "labels_present"


def prepare_targets(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep evidence of annotation before the consumer's null-to-zero conversion."""
    classified = {}
    for field in get_ml_columns(frame):
        labels = classify_label(frame[field])
        if (labels == -2).any():
            i = int((labels == -2).arg_max())
            name = frame["file_name"][i] if "file_name" in frame else "CSV"
            raise ValueError(f"{name}: invalid ML values in {field}, row {i + 1}")
        classified[field] = labels
    observed = (
        pl.any_horizontal(pl.col(c) >= 0 for c in classified)
        if classified else pl.lit(False)
    )
    marked = frame.with_columns(*classified.values()).with_columns(
        observed.cast(pl.Int8).alias(PRESENT),
        *(pl.col(c).clip(lower_bound=0) for c in classified),
    )
    return add_base_labels(marked)


def summarize_files(frame: pl.DataFrame) -> pl.DataFrame:
    fields = get_ml_columns(frame)
    if not fields:
        raise ValueError("missing ML fields")
    return (
        prepare_targets(frame)
        .group_by("file_name")
        .agg(
            pl.len().alias("n_rows"),
            (pl.col(PRESENT) == 0).sum().alias("unannotated"),
            *(pl.col(f"Target_ML_{i}").max().alias(f"has_ML{i}") for i in (1, 2, 3)),
            *((pl.col(c) == 1).sum().alias(c) for c in fields),
        )
        .sort("file_name")
    )


def coverage(
    train: pl.DataFrame, test: pl.DataFrame, links: SplitLinks | None = None
) -> dict:
    """Input is one summary row per full name. Presence does not establish independence."""
    links = links or SplitLinks({}, {})
    fields = get_ml_columns(train)
    if set(fields) != set(get_ml_columns(test)):
        raise ValueError("different ML profiles")
    result = {c: {} for c in fields}
    groups = {c: set() for c in fields}
    for side, info in (("train", train), ("test", test)):
        sources = [identity(name)[0] for name in info["file_name"]]
        for c in fields:
            positive = {h for h, count in zip(sources, info[c], strict=True) if count}
            keys = {links.group_key(h) for h in positive}
            groups[c].update(keys)
            result[c][side] = {
                "rows": int(info[c].sum()),
                "sources": len(positive),
                "groups": len(keys),
            }
    for c, item in result.items():
        missing = [side for side in ("train", "test") if not item[side]["rows"]]
        item.update(
            positive_groups=len(groups[c]),
            missing=missing,
            status="excluded_2A"
            if c in EXCLUDED_2A
            else "no_" + "_".join(missing)
            if missing
            else "both",
        )
    return result


def subtype_scores(names: Sequence[str], scores: Sequence[float]) -> dict:
    """Decision 2A applies by field name only, never by support or column number."""
    if len(set(names)) != len(names):
        raise ValueError("duplicate targets")
    mask = {name: name not in EXCLUDED_2A for name in names}
    values = {
        name: float(score) if mask[name] else None
        for name, score in zip(names, scores, strict=True)
    }
    included = [value for value in values.values() if value is not None]
    return {
        "mask": mask,
        "per_field": values,
        "macro_f1": sum(included) / len(included) if included else None,
    }


def subtype_metrics(
    names: Sequence[str], targets: np.ndarray, predictions: np.ndarray
) -> dict:
    """Binary matrices [evaluated samples, named outputs], without missing values.

    Keep all counts, including excluded fields. An empty F1 denominator gives None.
    """
    if (
        targets.ndim != 2
        or targets.shape != predictions.shape
        or targets.shape[1] != len(names)
    ):
        raise ValueError("expected matching sample by target matrices")
    if any(not np.logical_or(a == 0, a == 1).all() for a in (targets, predictions)):
        raise ValueError("expected binary targets and predictions")
    support = np.count_nonzero(targets, axis=0)
    predicted = np.count_nonzero(predictions, axis=0)
    tp = np.count_nonzero(np.logical_and(targets, predictions), axis=0)
    counts = [
        (int(t), int(p - t), int(y - t))
        for t, p, y in zip(tp, predicted, support, strict=True)
    ]
    return subtype_counts(names, counts)


def subtype_counts(
    names: Sequence[str], counts: Sequence[tuple[int, int, int]]
) -> dict:
    """Score each field from (TP, FP, FN) over evaluated samples, in target order."""
    scores = []
    for tp, fp, fn in counts:
        if any(type(x) is not int or x < 0 for x in (tp, fp, fn)):
            raise ValueError("invalid subtype counts")
        denominator = 2 * tp + fp + fn
        scores.append(2 * tp / denominator if denominator else 0.0)
    previous = subtype_scores(names, scores)
    fields = {}
    included = []
    for name, (tp, fp, fn) in zip(names, counts, strict=True):
        reason = None
        if not previous["mask"][name]:
            reason = "excluded_2A"
        elif not (tp or fp or fn):
            reason = "empty_3A"
        else:
            included.append(name)
        fields[name] = {
            "support": tp + fn,
            "predicted": tp + fp,
            "tp": tp,
            "fp": fp,
            "fn": fn,
            "excluded": reason,
            "f1": None if reason else previous["per_field"][name],
        }
    return {
        "policy": SUBTYPE_POLICY,
        "fields": fields,
        "included": included,
        "denominator": len(included),
        "macro_f1": sum(fields[c]["f1"] for c in included) / len(included)
        if included
        else None,
        "previous_2A": previous,
    }
