"""Deterministic group assignment shared by preprocessing and experiment plans."""

import hashlib
from bisect import bisect_left
from collections.abc import Sequence


def assign_keys(
    keys: Sequence[str],
    source_name: str,
    validation_fraction: float = 0.1,
    holdout_fraction: float = 0.1,
    seed: int = 42,
) -> dict[str, list[int]]:
    """Разделить записи, не разрывая одинаковые group keys между splits."""

    if (
        validation_fraction < 0
        or holdout_fraction < 0
        or validation_fraction + holdout_fraction >= 1
    ):
        raise ValueError("Некорректные доли validation/holdout")
    groups: dict[str, list[int]] = {}
    for index, key in enumerate(keys):
        groups.setdefault(str(key), []).append(index)
    ranked = sorted(groups, key=lambda key: _stable_rank(source_name, key, seed))
    n_groups = len(ranked)
    if n_groups <= 24:
        # Для малого числа сильно неравных файлов ищем subset, близкий к доле
        # записей. При одинаковой ошибке сохраняем прежнюю первую маску.
        total_records = len(keys)
        holdout_keys = (
            _closest_weight_subset(
                ranked, groups, round(total_records * holdout_fraction)
            )
            if holdout_fraction
            else set()
        )
        remaining = [key for key in ranked if key not in holdout_keys]
        validation_keys = (
            _closest_weight_subset(
                remaining, groups, round(total_records * validation_fraction)
            )
            if validation_fraction
            else set()
        )
    else:
        n_holdout = (
            max(1, round(n_groups * holdout_fraction)) if holdout_fraction else 0
        )
        n_validation = (
            max(1, round(n_groups * validation_fraction)) if validation_fraction else 0
        )
        holdout_keys = set(ranked[:n_holdout])
        validation_keys = set(ranked[n_holdout : n_holdout + n_validation])
    result = {"train": [], "validation": [], "holdout": []}
    for key, indices in groups.items():
        split = (
            "holdout"
            if key in holdout_keys
            else "validation"
            if key in validation_keys
            else "train"
        )
        result[split].extend(indices)
    for indices in result.values():
        indices.sort()
    return result


def _stable_rank(source_name: str, key: str, seed: int) -> str:
    return hashlib.sha256(f"{seed}:{source_name}:{key}".encode()).hexdigest()


def _closest_weight_subset(
    ordered_keys: Sequence[str],
    groups: dict[str, list[int]],
    target_records: int,
) -> set[str]:
    """Найти детерминированный file subset с числом записей ближе к target."""

    if target_records <= 0 or not ordered_keys:
        return set()
    weights = [len(groups[key]) for key in ordered_keys]

    # В старом переборе побеждала минимальная ненулевая маска при равном
    # расстоянии. Для каждой суммы достаточно её первой маски в половине.
    def first_masks(sizes: list[int]) -> dict[int, int]:
        choices = {0: 0}
        for bit, size in enumerate(sizes):
            for count, mask in list(choices.items()):
                choices.setdefault(count + size, mask | (1 << bit))
        return choices

    middle = len(weights) // 2
    low = first_masks(weights[:middle])
    totals = sorted(low)
    best = (abs(weights[0] - target_records), 1)
    for count, upper in first_masks(weights[middle:]).items():
        # Пустая нижняя половина допустима только при непустой верхней.
        start = 0 if upper else 1
        nearest = bisect_left(totals, target_records - count, lo=start)
        for j in (nearest - 1, nearest):
            if start <= j < len(totals):
                mask = (upper << middle) | low[totals[j]]
                best = min(best, (abs(count + totals[j] - target_records), mask))
        if best[0] == 0:
            break
    return {key for i, key in enumerate(ordered_keys) if best[1] & (1 << i)}
