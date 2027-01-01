"""Synthetic release creation, including the public CSV and JSON readers."""

import csv
from pathlib import Path

import pytest

from osc_tools.data_management.dataset_manager import DatasetManager
from osc_tools.data_management.source_splits import SplitLinks
from osc_tools.data_management.split_audit import audit_release


def _rows(path: Path) -> list[list[str]]:
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.reader(stream))


def _source(tmp_path: Path, count: int = 12) -> Path:
    source = tmp_path / DatasetManager.MAIN_CSV
    with source.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["file_name", "sample", "ML_1", "ML_2", "ML_3", "IA", "IA"])
        for i in range(count):
            for name in (f"H{i}_Bus 0", f"h{i}_Bus 12_event N2", f"h{i}_Diff current"):
                for sample in range(2):
                    writer.writerow([name, sample, i % 2, sample, 0, "nan", "0"])
    return source


@pytest.mark.parametrize("linked", [False, True])
def test_release_creation(tmp_path: Path, linked: bool) -> None:
    source = _source(tmp_path)
    dm = DatasetManager(str(tmp_path))
    links = (
        SplitLinks({"h0": "a", "h1": "a", "h2": "b"}, {"a": "E", "b": "E"})
        if linked
        else None
    )
    train, test = dm.ensure_train_test_split(links=links)
    cv = dm.generate_cv_splits(n_splits=3, links=links)
    report = audit_release(
        source, {"train": train, "test": test}, links=links, cv=cv, sample_overlaps=True
    )
    assert report["rows"]["common"] == report["rows"]["actual"] == 72
    assert report["sample_overlaps"][0]["samples"] == 0
    assert report["cv"]["declared_counts_match"]
    assert not report["cv"]["test_frequency_errors"]
    for part in [report["membership"], *report["cv"]["folds"]]:
        for issue in (
            "sources",
            "versions",
            "events",
            "missing_names",
            "extra_names",
            "repeated_names",
        ):
            assert not part[issue]
    header, *rows = _rows(source)
    for path in train, test:
        names = {row[0] for row in _rows(path)[1:]}
        assert _rows(path) == [header] + [row for row in rows if row[0] in names]
    original = dm.load_cv_splits()
    for fold in original["folds"]:
        left, right = dm.load_fold_data(fold["fold"], original)
        if not linked:
            assert fold["stats"]["test_class_counts"]["ML1"] == 6
        assert left.height + right.height == 72
        assert right.height == fold["stats"]["test_n_rows"]
        assert set(right["file_name"]) == set(fold["test_files"])
        assert not set(left["file_name"]) & set(right["file_name"])

    held_out = {row[0] for row in _rows(test)[1:]}
    with source.open("w", encoding="utf-8", newline="") as stream:
        csv.writer(stream).writerows([header, *reversed(rows)])
    dm.ensure_train_test_split(links=links, force=True)
    dm.generate_cv_splits(n_splits=3, links=links, force=True)
    assert {row[0] for row in _rows(test)[1:]} == held_out
    assert dm.load_cv_splits() == original


def test_existing_files_are_not_replaced(tmp_path: Path) -> None:
    _source(tmp_path)
    dm = DatasetManager(str(tmp_path))
    train = tmp_path / dm.TRAIN_CSV
    train.write_text("file_name,sample,ML_1\nH0_Bus 0,1,1\n")
    before = train.read_bytes()
    assert dm.load_train_df().height == 1
    with pytest.raises(ValueError, match="incomplete"):
        dm.ensure_train_test_split()
    test = tmp_path / dm.TEST_CSV
    test.write_bytes(before)
    cv = tmp_path / dm.CV_SPLITS_JSON
    cv.write_bytes(b"{}")
    assert dm.ensure_train_test_split() == (train, test)
    assert dm.generate_cv_splits() == cv
    for method in (dm.ensure_train_test_split, dm.generate_cv_splits):
        with pytest.raises(ValueError, match="audit_release"):
            method(links=SplitLinks({}, {}))
    assert train.read_bytes() == test.read_bytes() == before
    assert cv.read_bytes() == b"{}"


def test_single_source_requires_explicit_historical_mode(tmp_path: Path) -> None:
    source = _source(tmp_path, 1)
    dm = DatasetManager(str(tmp_path))
    with pytest.raises(ValueError, match="independent groups"):
        dm.ensure_train_test_split()
    with pytest.raises(ValueError, match="independent groups"):
        dm.generate_cv_splits(n_splits=2)
    assert list(tmp_path.iterdir()) == [source]
    old = DatasetManager(str(tmp_path), historical=True)
    old.ensure_train_test_split()
    old.generate_cv_splits(n_splits=2)
    assert "grouping" not in old.load_cv_splits()


def test_keys_survive_copy(tmp_path: Path) -> None:
    source = _source(tmp_path)
    source.write_text(source.read_text().replace(",1,0,1,", ",01,0,1,"))
    dm = DatasetManager(str(tmp_path))
    train, test = dm.ensure_train_test_split()
    assert audit_release(source, {"train": train, "test": test})["rows"]["missing"] == 0
    with pytest.raises(ValueError, match="noncanonical sample"):
        audit_release(source, {"train": train, "test": test}, sample_overlaps=True)
    dm.generate_cv_splits(n_splits=3)
    with pytest.raises(ValueError, match="noncanonical sample"):
        dm.load_fold_data(1)
    with pytest.raises(ValueError, match="noncanonical sample"):
        dm.load_train_df()
