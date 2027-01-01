"""Coverage of source annotations, separate from a model's prediction scores."""

from collections.abc import Sequence

import polars as pl

from osc_tools.ml.labels import add_base_labels, clean_labels, get_ml_columns

from .source_splits import SplitLinks, identity

EXCLUDED_2A = frozenset({"ML_2_4", "ML_2_4_2", "ML_3_3_2", "ML_3_4_2", "ML_3_5"})
PRESENT = "labels_present"


def prepare_targets(frame: pl.DataFrame) -> pl.DataFrame:
    """Keep evidence of annotation before the consumer's null-to-zero conversion."""
    fields = get_ml_columns(frame)
    observed = (
        pl.any_horizontal(
            pl.col(c).cast(pl.Float64, strict=False).is_in([0.0, 1.0]).fill_null(False)
            for c in fields
        )
        if fields
        else pl.lit(False)
    )
    return add_base_labels(
        clean_labels(frame.with_columns(observed.cast(pl.Int8).alias(PRESENT)))
    )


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
