"""Synthetic rows only. No release files, random model or training dependencies."""

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from osc_tools.core.group_split import _closest_weight_subset, assign_keys
from osc_tools.data_management.source_splits import SplitLinks, plan_folds, plan_splits
from osc_tools.data_management.split_audit import audit_release, compare_labels


def test_separate_identity_levels() -> None:
    links = SplitLinks(
        {"A": "v1", "B": "v1", "C": "v2", "D": "v3", "E": "v4"}, {"v2": "x", "v3": "x"}
    )
    parts = {
        "train": ["a_Bus 1", "C_Diff current", "E_Bus 1", "F_Bus 0"],
        "test": ["B_Bus 12", "D_Bus 1", "e_Bus 2 _event N0", "G_Bus 2"],
    }
    assert links.audit(parts) == {
        "sources": {"e": ["test", "train"]},
        "versions": {"v1": ["test", "train"], "v4": ["test", "train"]},
        "events": {"x": ["test", "train"]},
        "unknown_sources": ["f", "g"],
        "unknown_events": ["v1", "v4"],
    }
    assert links.group_key("F") != links.group_key("G")
    with pytest.raises(ValueError, match="ambiguous"):
        SplitLinks({"H": "v1", "h": "v2"}, {})
    with pytest.raises(ValueError, match="empty"):
        SplitLinks({}, {"v1": " "})


def test_confirmed_groups_stay_together_without_deduplication() -> None:
    names = [
        f"H{i}_{suffix}" for i in range(36) for suffix in ("Bus 1", "Diff current")
    ]
    names.append(names[0])
    versions = {f"H{i}": f"V{i}" for i in range(35)}
    versions["H3"] = "V0"
    links = SplitLinks(versions, {"V1": "V0", "V2": "V0"})
    assert links.group_key("h0") != links.group_key("h1")
    split = plan_splits(names, links=links)
    assert split == plan_splits(reversed(names), links=links)
    folds = plan_folds(names, folds=5, links=links)
    assert folds == plan_folds(reversed(names), folds=5, links=links)
    for parts in (split, *folds):
        audit = links.audit(parts)
        assert audit["versions"] == audit["sources"] == audit["events"] == {}
        assert audit["unknown_sources"] == ["h35"]
        assert Counter(name for values in parts.values() for name in values) == Counter(
            names
        )
    assert Counter(n for f in folds for n in f["test"]) == Counter(names)


def write_csv(path: Path, rows: list[tuple[str, str]]) -> Path:
    with path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["sample", "other", "file_name"])
        writer.writerows((sample, "a,b", name) for name, sample in rows)
    return path


def test_csv_counts_cv_and_stale_cache(tmp_path: Path) -> None:
    a, b, c, d = "A_Bus 1", "A_Bus 2 _event N1", "C_Bus 0", "D_Diff current"
    training = [(a, "01"), (a, "01"), (c, "2")]
    testing = [(b, "3"), (d, "4")]
    source = write_csv(tmp_path / "main.csv", testing + training)
    files = {
        "train": write_csv(tmp_path / "train.csv", training),
        "test": write_csv(tmp_path / "test.csv", testing),
    }
    cache = write_csv(tmp_path / "cache.csv", [(b, "3"), (b, "3")])
    cv = tmp_path / "cv.json"
    doc = {
        "n_splits": 2,
        "total_files": 4,
        "folds": [
            {"fold": 1, "train_files": [a, c], "test_files": [b, d]},
            {"fold": 2, "train_files": [b, d], "test_files": [a, c]},
        ],
    }
    cv.write_text(json.dumps(doc), encoding="utf8")
    links = SplitLinks({"a": "va", "C": "vc", "D": "vd"}, {"vc": "g", "vd": "g"})
    before = {p: p.read_bytes() for p in tmp_path.iterdir()}
    report = audit_release(source, files, links=links, caches={"test": cache}, cv=cv)
    assert report["rows"]["common"] == 5
    assert not report["rows"]["same_order"]
    assert report["rows"]["missing"] == report["rows"]["extra"] == 0
    assert report["membership"]["sources"] == {"a": ["test", "train"]}
    assert report["membership"]["events"] == {"g": ["test", "train"]}
    assert report["membership"]["repeated_names"] == {}
    assert report["cv"]["test_frequency_errors"] == {}
    assert report["cv"]["declared_counts_match"]
    assert all(f["events"] == {"g": ["test", "train"]} for f in report["cv"]["folds"])
    assert report["caches"]["test"]["common"] == 1
    assert report["caches"]["test"]["extra"] == report["caches"]["test"]["missing"] == 1
    assert before == {p: p.read_bytes() for p in tmp_path.iterdir()}
    write_csv(files["train"], [(a, "01"), (a, "1"), (c, "2")])
    doc["folds"][1]["test_files"] = [a, a, b]
    cv.write_text(json.dumps(doc), encoding="utf8")
    changed = audit_release(source, files, cv=cv)
    assert changed["rows"]["examples"] == [
        {"file_name": a, "sample": "01", "balance": 1},
        {"file_name": a, "sample": "1", "balance": -1},
    ]
    assert changed["cv"]["test_frequency_errors"] == {a: 2, b: 2, c: 0}
    assert changed["cv"]["folds"][1]["repeated_names"] == {a: 2, b: 2}
    assert changed["cv"]["folds"][1]["missing_names"] == [c]


@pytest.mark.parametrize(
    "text",
    ["file_name,sample,sample\n", "file_name,sample\n", "file_name,sample\nA_Bus 1,\n"],
)
def test_bad_key_rejected(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.csv"
    path.write_text(text, encoding="utf8")
    with pytest.raises(ValueError):
        audit_release(path, {"train": path, "test": path})


def test_small_groups_retain_original_tie_order() -> None:
    from random import Random

    random = Random(83)
    for n in range(1, 10):
        for weights in ([2] * n, [random.randint(1, 8) for _ in range(n)]):
            groups = {str(i): list(range(size)) for i, size in enumerate(weights)}
            choices = [
                (
                    sum(weight for i, weight in enumerate(weights) if mask & (1 << i)),
                    mask,
                )
                for mask in range(1, 1 << n)
            ]
            for target in range(1, sum(weights) + 2):
                _, mask = min((abs(total - target), mask) for total, mask in choices)
                old = {key for i, key in enumerate(groups) if mask & (1 << i)}
                assert _closest_weight_subset(list(groups), groups, target) == old
    keys = [str(i) for i in range(18) for _ in range(2)]
    assert assign_keys(keys, "historical-H", 0, 0.25, 42)["holdout"] == [
        6,
        7,
        8,
        9,
        10,
        11,
        20,
        21,
    ]


def test_singleton_evidence_does_not_rerank_existing_groups() -> None:
    names = [f"h{i}_Bus 1" for i in range(30)]
    links = SplitLinks({f"h{i}": f"v{i}" for i in range(10)}, {"v2": "g2"})
    assert plan_splits(names, links=links) == plan_splits(names)
    assert plan_folds(names, folds=3, links=links) == plan_folds(names, folds=3)


def test_label_comparison_no_inference(tmp_path: Path) -> None:
    source = tmp_path / "src.csv"
    cache = tmp_path / "cache.csv"

    def save(path: Path, values: list[tuple[int, str]], extra: str) -> None:
        with path.open("w", newline="", encoding="utf8") as f:
            writer = csv.writer(f)
            writer.writerow(["sample", "file_name", "TRIP", "ML_1_1", extra])
            for i, value in values:
                writer.writerow([i, "001_Bus 1", 1, value, 1])

    save(
        source,
        [
            (1, ""),
            (2, "nan"),
            (3, "0"),
            (4, "1"),
            (5, "bad"),
            (6, "1.0"),
            (7, "1"),
            (7, "0"),
        ],
        "ML_old",
    )
    save(
        cache,
        [
            (1, "0"),
            (2, "1"),
            (3, "1"),
            (4, "NA"),
            (5, "2"),
            (6, "1"),
            (7, "0"),
            (8, "1"),
        ][::-1],
        "ML_new",
    )
    report = compare_labels(source, cache)
    assert report["paired_rows"] == 6
    assert report["unpaired_before"] == report["unpaired_after"] == 2
    assert report["removed"] == ["ML_old"] and report["added"] == ["ML_new"]
    assert report["columns"] == {
        "ML_1_1": {
            "text_changed": 6,
            "binary_changed": 1,
            "missing_before": 2,
            "missing_after": 1,
            "missing_to_zero": 1,
            "missing_to_one": 1,
            "binary_to_missing": 1,
            "invalid_before": 1,
            "invalid_after": 1,
        }
    }
    save(cache, [(7, "1")], "ML_new")
    assert compare_labels(source, cache)["paired_rows"] == 0
    save(cache, [(1, "1")], "ML_1_1")
    with pytest.raises(ValueError, match="duplicate ML"):
        compare_labels(source, cache)


def test_synthetic_release_with_disjoint_file_names(tmp_path: Path) -> None:
    # Заданные размеры из журнала. Здесь нет реальных имён, сигналов или меток.
    train = [(f"H{i}_Bus 1", "0") for i in range(460)]
    train.extend((f"H{i}_Bus 1 _event N0", "1") for i in range(332))
    test = [(f"h{i}_Bus 2", "0") for i in [*range(157), *range(460, 480)]]
    test.extend((f"h{i}_Diff current", "1") for i in [0, 1, 2, *range(460, 478)])
    files = {
        "train": write_csv(tmp_path / "train.csv", train),
        "test": write_csv(tmp_path / "test.csv", test),
    }
    report = audit_release(write_csv(tmp_path / "all.csv", train + test), files)
    assert report["rows"]["common"] == 990
    membership = report["membership"]
    assert len(membership["sources"]) == 157
    assert membership["repeated_names"] == {}
    assert membership["sides"]["test"] == {
        "names": 198,
        "sources": 177,
        "names_sharing_source": 160,
    }
    assert membership["sides"]["train"]["names"] == 792
    assert len(membership["unknown_sources"]) == 480
    assert not report["links_supplied"]


def test_sample_overlap_counts_rows_without_cross_products(tmp_path: Path) -> None:
    a, b, c, d, e, f, g, h = (
        "H_Bus 1",
        "h_Bus 2",
        "h_Bus 2 _event N1",
        "H_Bus 12",
        "X_Bus 0",
        "x_Bus 0",
        "Y_Diff current",
        "y_Diff current",
    )

    def rows(name: str, start: int, end: int) -> list[tuple[str, str]]:
        return [(name, str(i)) for i in range(start, end + 1)]

    train = rows(a, 0, 4) + rows(b, 2, 4) + rows(e, 0, 1) + rows(g, 10, 10)
    test = rows(c, 3, 6) + rows(d, 4, 8) + rows(f, 2, 4) + rows(h, 10, 10)
    source = write_csv(tmp_path / "main.csv", train + test)
    parts = {
        "train": write_csv(tmp_path / "train.csv", train),
        "test": write_csv(tmp_path / "test.csv", test),
    }
    cv = tmp_path / "cv.json"
    folds = [
        {"fold": 1, "train_files": [a, b, e, g], "test_files": [c, d, f, h]},
        {"fold": 2, "train_files": [c, d, f, h], "test_files": [a, b, e, g]},
    ]
    cv.write_text(
        json.dumps({"folds": folds, "n_splits": 2, "total_files": 8}), encoding="utf8"
    )
    report = audit_release(source, parts, cv=cv, sample_overlaps=True)
    (result,) = report["sample_overlaps"]
    assert result["samples"] == 3 and result["same_bus"] == 2
    assert result["rows"] == {"train": 5, "test": 4}
    assert result["sources"]["h"] == {
        "samples": 2,
        "same_bus": 2,
        "rows": {"train": 4, "test": 3},
    }
    assert result["sources"]["y"]["same_bus"] == 0
    assert result["disjoint_sources"] == ["x"]
    assert report["cv"]["folds"][0]["sample_overlaps"] == [result]
    assert report["cv"]["folds"][1]["sample_overlaps"][0]["rows"] == {
        "train": 4,
        "test": 5,
    }
    folds[0]["train_files"].append(a)
    cv.write_text(
        json.dumps({"folds": folds, "n_splits": 2, "total_files": 8}), encoding="utf8"
    )
    with pytest.raises(ValueError, match="repeated sample"):
        audit_release(source, parts, cv=cv, sample_overlaps=True)


@pytest.mark.parametrize("bad", ["01", "0", "2", "-1"])
def test_sample_overlap_requires_exact_grid(tmp_path: Path, bad: str) -> None:
    left = write_csv(tmp_path / "train.csv", [("H_Bus 1", "0"), ("H_Bus 1", bad)])
    right = write_csv(tmp_path / "test.csv", [("H_Bus 2", "1")])
    parts = {"train": left, "test": right}
    assert "sample_overlaps" not in audit_release(left, parts)
    with pytest.raises(ValueError, match="sample"):
        audit_release(left, parts, sample_overlaps=True)


def test_three_sides_against_direct_count(tmp_path: Path) -> None:
    from random import Random

    from osc_tools.data_management.source_splits import identity

    rng = Random(781)
    rows = {}
    for side in ("train", "validation", "test"):
        data = []
        for event in range(45):
            start = rng.randrange(100)
            group = f"H{event % 3}_Bus {rng.choice([0, 1, 2, 12])} _event N{event}"
            data.extend(
                (group, str(i)) for i in range(start, start + rng.randint(1, 14))
            )
        rows[side] = data
    parts = {
        side: write_csv(tmp_path / f"{side}.csv", data) for side, data in rows.items()
    }
    source = write_csv(
        tmp_path / "main.csv", [row for side in rows.values() for row in side]
    )
    reports = audit_release(source, parts, sample_overlaps=True)["sample_overlaps"]
    assert len(reports) == 3
    for result in reports:
        left, right = result["sides"]
        keys = {
            s: [(identity(name)[0], index) for name, index in rows[s]]
            for s in (left, right)
        }
        shared = set(keys[left]) & set(keys[right])
        assert result["samples"] == len(shared)
        assert result["rows"] == {s: sum(k in shared for k in keys[s]) for s in keys}
        by_bus = [
            {(identity(name), index) for name, index in rows[s]} for s in (left, right)
        ]
        assert result["same_bus"] == len(
            {(h, index) for (h, bus), index in by_bus[0] & by_bus[1]}
        )
