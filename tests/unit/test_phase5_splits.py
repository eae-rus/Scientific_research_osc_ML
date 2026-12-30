"""Проверки независимости и воспроизводимости разбиения research_strict."""

import pytest

from osc_tools.ml.phase5_splits import assign_keys, split_manifest_hash


@pytest.mark.parametrize("group_count", [5, 30])
def test_group_keys_never_cross_splits(group_count: int) -> None:
    # На малых и больших наборах групп используются разные способы отбора.
    keys = [str(group) for group in range(group_count)] * 2
    splits = assign_keys(keys, "source", validation_fraction=0.2, holdout_fraction=0.2, seed=3)
    assert set(splits) == {"train", "validation", "holdout"}
    assert all(splits.values())
    membership = {}
    for split, indices in splits.items():
        for index in indices:
            membership.setdefault(keys[index], set()).add(split)
    assert all(len(value) == 1 for value in membership.values())
    assert sorted(sum(splits.values(), [])) == list(range(len(keys)))


@pytest.mark.parametrize("group_count", [5, 30])
def test_group_assignment_is_independent_of_record_order(group_count: int) -> None:
    keys = [str(group) for group in range(group_count) for _ in range(1 + group % 3)]

    def groups_by_split(records: list[str]) -> dict[str, set[str]]:
        splits = assign_keys(records, "source", seed=3)
        return {name: {records[i] for i in indices} for name, indices in splits.items()}

    # После перестановки индексы меняются, принадлежность группы должна сохраниться.
    assert groups_by_split(keys) == groups_by_split(keys[::-1])


def test_manifest_hash_ignores_existing_hash_field() -> None:
    manifest = {"version": 1, "sources": {"x": [1, 2]}}
    digest = split_manifest_hash(manifest)
    assert split_manifest_hash(manifest | {"sha256": digest}) == digest
    assert split_manifest_hash(manifest | {"sources": {"x": [2, 1]}}) != digest
