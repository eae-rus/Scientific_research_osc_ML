import json
import os
import pickle

import numpy as np
import pytest

from osc_tools.ml.phase5_contracts import ChannelProvenance, TimebaseContract
from osc_tools.pdr.base import PDRAlgorithm, PDRDirection, PDROutput
from osc_tools.pdr.study import (
    MultiPDRRecordResult,
    PDRStudyLabelStore,
    label_record_multi,
    summarize_record_interest,
)
from scripts.phase5_experiments import run_pdr_dataset_study as study_script


class _AlwaysForward(PDRAlgorithm):
    algorithm_id = "always_forward"

    def compute(self, input_data):
        return PDROutput(PDRDirection.FORWARD, True, 1.0)


class _HistoryReverse(PDRAlgorithm):
    algorithm_id = "history_reverse"
    requires_history = True
    tunable_parameters = {"history_periods": 10.0}

    def compute(self, input_data):
        assert input_data.history_phasors_i
        return PDROutput(PDRDirection.REVERSE, False, -1.0)


class _EarlyHistoryReverse(_HistoryReverse):
    algorithm_id = "early_history_reverse"
    history_fallback_to_earliest = True


class _EarlyHistoryRecorder(_EarlyHistoryReverse):
    algorithm_id = "early_history_recorder"

    def __init__(self):
        super().__init__()
        self.history_a: list[complex] = []

    def compute(self, input_data):
        self.history_a.append(input_data.history_phasors_i["A"])
        return PDROutput(PDRDirection.REVERSE, False, -1.0)


def test_multi_labeler_separates_public_start_and_required_history() -> None:
    timebase = TimebaseContract.create(800.0, 50.0)
    samples = 12 * timebase.spp
    t = np.arange(samples) / timebase.sampling_rate_hz
    signal = np.full((8, samples), np.nan, dtype=np.float32)
    for index, shift in zip((0, 1, 2), (0.0, -2 * np.pi / 3, 2 * np.pi / 3)):
        signal[index] = np.sin(2 * np.pi * 50 * t + shift)
    for index, shift in zip((4, 5, 6), (0.0, -2 * np.pi / 3, 2 * np.pi / 3)):
        signal[index] = np.sin(2 * np.pi * 50 * t + shift)
    provenance = np.asarray([
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MISSING,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MISSING,
    ], dtype=np.uint8)

    result = label_record_multi(
        signal,
        provenance,
        timebase,
        "phase",
        [_AlwaysForward(), _HistoryReverse(), _EarlyHistoryReverse()],
    )

    assert len(result.sample_indices) == samples - timebase.spp + 1
    assert np.all(np.diff(result.sample_indices) == 1)
    assert np.all(result.directions[0] == int(PDRDirection.FORWARD))
    assert np.any(result.warmup_mask[1])
    assert np.all(result.directions[1, result.warmup_mask[1]] == int(PDRDirection.UNLABELED))
    assert np.any(result.directions[1] == int(PDRDirection.REVERSE))
    assert not np.any(result.warmup_mask[2])
    assert np.all(result.directions[2] == int(PDRDirection.REVERSE))


def test_early_history_uses_first_fft_point_until_t_minus_10_periods() -> None:
    timebase = TimebaseContract.create(800.0, 50.0)
    samples = 13 * timebase.spp
    t = np.arange(samples) / timebase.sampling_rate_hz
    envelope = 1.0 + np.arange(samples) / samples
    signal = np.full((8, samples), np.nan, dtype=np.float32)
    for index, shift in zip((0, 1, 2, 4, 5, 6), (0.0, -2*np.pi/3, 2*np.pi/3) * 2):
        signal[index] = envelope * np.sin(2 * np.pi * 50 * t + shift)
    provenance = np.asarray([
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MISSING,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MEASURED,
        ChannelProvenance.MISSING,
    ], dtype=np.uint8)
    algorithm = _EarlyHistoryRecorder()

    result = label_record_multi(signal, provenance, timebase, "phase", [algorithm])
    lookup = {int(sample): index for index, sample in enumerate(result.sample_indices)}
    first_end = timebase.spp - 1
    first_history = algorithm.history_a[lookup[first_end]]

    assert algorithm.history_a[lookup[first_end + 5 * timebase.spp]] == pytest.approx(first_history)
    assert algorithm.history_a[lookup[first_end + 10 * timebase.spp]] == pytest.approx(first_history)
    assert algorithm.history_a[lookup[first_end + 11 * timebase.spp]] != pytest.approx(first_history)


def test_interest_score_downranks_constant_threshold_disagreement() -> None:
    timebase = TimebaseContract.create(800.0, 50.0)
    samples = np.arange(40, dtype=np.int32)
    constant = MultiPDRRecordResult(
        algorithm_ids=("a", "b"),
        sample_indices=samples,
        directions=np.stack((np.zeros(40, dtype=np.int16), np.ones(40, dtype=np.int16))),
        margins=np.ones((2, 40), dtype=np.float32),
        confidences=np.ones((2, 40), dtype=np.float32),
        warmup_mask=np.zeros((2, 40), dtype=bool),
        provenance=np.ones(8, dtype=np.uint8),
        input_sha256="constant",
    )
    localized_directions = constant.directions.copy()
    localized_directions[1, :20] = 0
    localized = MultiPDRRecordResult(
        algorithm_ids=constant.algorithm_ids,
        sample_indices=samples,
        directions=localized_directions,
        margins=constant.margins,
        confidences=constant.confidences,
        warmup_mask=constant.warmup_mask,
        provenance=constant.provenance,
        input_sha256="localized",
    )

    constant_stats = summarize_record_interest(constant, timebase)
    localized_stats = summarize_record_interest(localized, timebase)

    assert constant_stats["static_threshold_disagreement"] is True
    assert localized_stats["localized_disagreement"] > constant_stats["localized_disagreement"]
    assert localized_stats["interest_score"] > constant_stats["interest_score"]


def test_static_disagreement_survives_validity_boundary_vote_change() -> None:
    """Разный warm-up не должен превращать постоянное расхождение в consensus."""

    timebase = TimebaseContract.create(800.0, 50.0)
    samples = np.arange(40, dtype=np.int32)
    directions = np.stack((
        np.r_[np.full(5, int(PDRDirection.UNLABELED)), np.ones(35, dtype=np.int16)],
        np.zeros(40, dtype=np.int16),
        np.ones(40, dtype=np.int16),
    ))
    result = MultiPDRRecordResult(
        algorithm_ids=("delayed_forward", "reverse", "forward"),
        sample_indices=samples,
        directions=directions,
        margins=np.ones((3, 40), dtype=np.float32),
        confidences=np.ones((3, 40), dtype=np.float32),
        warmup_mask=directions == int(PDRDirection.UNLABELED),
        provenance=np.ones(8, dtype=np.uint8),
        input_sha256="validity-boundary",
    )

    stats = summarize_record_interest(result, timebase)

    assert stats["vote_change_count"] == 1
    assert stats["static_threshold_disagreement"] is True
    assert "static_threshold_disagreement" in stats["categories"]


def test_sharded_label_store_reads_teacher_and_other_algorithm(tmp_path) -> None:
    np.savez(
        tmp_path / "shard_00000.npz",
        record_ids=np.asarray([7], dtype=np.int32),
        offsets=np.asarray([0, 3], dtype=np.int64),
        samples=np.asarray([10, 12, 14], dtype=np.int32),
        directions=np.asarray([[1, 0, 1], [0, 0, 1]], dtype=np.int16),
        all_margins=np.asarray([[0.5, -0.2, 0.8], [-0.4, -0.3, 0.2]], dtype=np.float32),
        all_confidences=np.asarray([[1.0, 0.5, 1.0], [0.7, 0.8, 0.9]], dtype=np.float32),
        all_warmup=np.zeros((2, 3), dtype=bool),
        provenance=np.ones((1, 8), dtype=np.uint8),
    )
    manifest = {
        "kind": "pdr_study_sharded",
        "algorithm_ids": ["teacher", "comparison"],
        "teacher_algorithm_id": "teacher",
        "shards": [{"file": "shard_00000.npz", "record_ids": [7]}],
    }
    (tmp_path / "manifest.json").write_text(json.dumps(manifest), encoding="utf-8")

    teacher = PDRStudyLabelStore(tmp_path)
    teacher_record = teacher.get_record(7)
    assert teacher_record["directions"].tolist() == [1, 0, 1]
    assert teacher_record["margins"].tolist() == pytest.approx([0.5, -0.2, 0.8])
    teacher.close()

    comparison = PDRStudyLabelStore(tmp_path, algorithm_id="comparison")
    comparison_record = comparison.get_record(7)
    assert comparison_record["directions"].tolist() == [0, 0, 1]
    assert comparison_record["margins"].tolist() == pytest.approx([-0.4, -0.3, 0.2])
    assert comparison_record["confidences"].tolist() == pytest.approx([0.7, 0.8, 0.9])
    assert comparison._cached_npz["directions"].shape == (3,)
    assert comparison._cached_npz["all_margins"].shape == (3,)
    # Windows spawn передаёт карту записей, а рабочий процесс заново читает шард.
    worker = pickle.loads(pickle.dumps(comparison))
    assert worker._cached_npz is None and worker._cached_path is None
    for key, values in comparison_record.items():
        np.testing.assert_array_equal(worker.get_record(7)[key], values)
    comparison.close()


def test_sharded_label_store_applies_unlabeled_record_overlay(tmp_path) -> None:
    np.savez(
        tmp_path / "shard_00000.npz",
        record_ids=np.asarray([7], dtype=np.int32),
        offsets=np.asarray([0, 3], dtype=np.int64),
        samples=np.asarray([10, 11, 12], dtype=np.int32),
        directions=np.asarray([[0, 0, 0]], dtype=np.int16),
        all_margins=np.asarray([[-1.0, -1.0, -1.0]], dtype=np.float32),
        all_confidences=np.ones((1, 3), dtype=np.float32),
        all_warmup=np.zeros((1, 3), dtype=bool),
        provenance=np.ones((1, 8), dtype=np.uint8),
    )
    (tmp_path / "manifest.json").write_text(json.dumps({
        "kind": "pdr_study_sharded",
        "algorithm_ids": ["sequence"],
        "teacher_algorithm_id": "sequence",
        "shards": [{"file": "shard_00000.npz", "record_ids": [7]}],
    }), encoding="utf-8")
    (tmp_path / "UNLABELED_RECORD_MASKS.json").write_text(json.dumps({
        "algorithm_record_masks": {"sequence": [7]},
    }), encoding="utf-8")

    record = PDRStudyLabelStore(tmp_path).get_record(7)

    assert np.all(record["directions"] == int(PDRDirection.UNLABELED))
    assert np.all(record["margins"] == 0.0)
    assert np.all(record["confidences"] == 0.0)
    assert np.all(record["warmup"])


def test_atomic_json_write_retries_transient_windows_lock(tmp_path, monkeypatch) -> None:
    destination = tmp_path / "progress.json"
    destination.write_text('{"old": true}', encoding="utf-8")
    real_replace = os.replace
    attempts = 0

    def flaky_replace(source, target):
        nonlocal attempts
        attempts += 1
        if attempts < 3:
            raise PermissionError(5, "temporary lock", str(target))
        real_replace(source, target)

    monkeypatch.setattr(study_script.os, "replace", flaky_replace)
    monkeypatch.setattr(study_script.time, "sleep", lambda _seconds: None)

    study_script._atomic_write_json(destination, {"completed": 42})

    assert attempts == 3
    assert json.loads(destination.read_text(encoding="utf-8")) == {"completed": 42}
    assert not list(tmp_path.glob("*.tmp"))


def test_run_lock_reclaims_dead_owner_and_prevents_live_duplicate(tmp_path) -> None:
    lock_path = tmp_path / ".run.lock"
    lock_path.write_text(json.dumps({"pid": 999_999_999}), encoding="utf-8")

    acquired = study_script._acquire_run_lock(tmp_path)
    assert acquired == lock_path

    with pytest.raises(RuntimeError, match="уже обрабатывает процесс"):
        study_script._acquire_run_lock(tmp_path)
    acquired.unlink()


def test_label_store_rejects_explicitly_invalidated_algorithm(tmp_path) -> None:
    (tmp_path / "manifest.json").write_text(json.dumps({
        "kind": "pdr_study_sharded",
        "algorithm_ids": ["valid", "invalid"],
        "teacher_algorithm_id": "valid",
        "shards": [],
    }), encoding="utf-8")
    (tmp_path / "INVALIDATED_ALGORITHMS.json").write_text(json.dumps({
        "invalid_algorithm_ids": ["invalid"],
    }), encoding="utf-8")

    valid = PDRStudyLabelStore(tmp_path, algorithm_id="valid")
    valid.close()
    with pytest.raises(RuntimeError, match="помечен недействительным"):
        PDRStudyLabelStore(tmp_path, algorithm_id="invalid")
