"""Физические contracts feature builder v2."""

import numpy as np
import pytest

from osc_tools.ml.spectral_features import SpectralFeatureBuilder, SpectralFeatureConfig


@pytest.mark.parametrize("spp", [12, 128, 400])
def test_prefix_matches_fft_complex_and_missing_windows(spp):
    rng = np.random.default_rng(56)
    raw = rng.normal(size=(22*spp, 8)).astype(np.float32)
    raw[3:7, 0] = np.nan
    raw[:, 3] = np.nan
    positions = np.array([0, spp-1, 2*spp, 11*spp, len(raw)-1, len(raw)])
    for window, count in [(spp, 9), (10*spp, 1)]:
        a = SpectralFeatureBuilder._phasors(raw, positions, window, count)
        b = SpectralFeatureBuilder._phasors_prefix(raw, positions, window, count)
        np.testing.assert_array_equal(np.isnan(a), np.isnan(b))
        np.testing.assert_allclose(a, b, rtol=2e-5, atol=2e-7, equal_nan=True)


def _balanced_raw(spp: int = 32) -> np.ndarray:
    t = np.arange(spp) / spp
    ia = np.sin(2 * np.pi * t)
    return np.stack((ia, np.sin(2 * np.pi * t - 2*np.pi/3), np.sin(2 * np.pi * t + 2*np.pi/3),
                     np.zeros(spp), ia, np.sin(2 * np.pi * t - 2*np.pi/3), np.sin(2 * np.pi * t + 2*np.pi/3), np.zeros(spp)), axis=1)


def test_version_a_preserves_220_external_features() -> None:
    builder = SpectralFeatureBuilder(SpectralFeatureConfig("A"))
    features, mask, metadata = builder.build(_balanced_raw(), spp=32)
    assert features.shape == (1, 220)
    assert mask.shape == features.shape
    assert metadata["feature_contract"] == "feature_contract_v2_a"


def test_h123_is_exact_subset_of_b_without_low_frequency_windows():
    cfg = SpectralFeatureConfig("B_H123")
    assert cfg.standard_harmonics == 3 and cfg.low_periods == ()
    short = SpectralFeatureBuilder(cfg)
    original = SpectralFeatureBuilder(SpectralFeatureConfig("B"))
    raw = np.tile(_balanced_raw(32), (12, 1))
    a, ma, meta = short.build(raw, 32, [31, len(raw)-1])
    b, mb, _ = original.build(raw, 32, [31, len(raw)-1])
    assert a.shape == (2, 36)
    assert short.schema.names == original.schema.names[:36]
    np.testing.assert_array_equal(a, b[:, :36])
    np.testing.assert_array_equal(ma, mb[:, :36])
    assert meta["feature_contract"] == "feature_contract_v2_b_h123"


def test_phase_contracts_use_six_channels_and_mask_unavailable_subharmonics() -> None:
    from osc_tools.ml.phase5_contracts import TimebaseContract

    spp = 30  # T/8 округляется до 4 отсчётов, lp10 всё равно должен попасть в последний токен.
    timebase = TimebaseContract.create(1500, 50)
    cfg = SpectralFeatureConfig("B_PHASE")
    builder = SpectralFeatureBuilder(cfg)
    positions = cfg.pdr_positions(timebase, "sequence_1_8")
    assert (positions[0], positions[-1]) == (spp - 1, 10 * spp - 1)
    t = np.arange(10 * spp) / spp
    raw = np.tile(_balanced_raw(spp), (10, 1))
    raw[:, 0] += 0.2 * np.cos(2 * np.pi * t / 10)
    features, masks, meta = builder.build(raw, spp, positions)
    assert features.shape == (len(positions), 156)
    assert builder.schema.groups[:12:2] == ("IA", "IB", "IC", "UA", "UB", "UC")
    low = builder.schema.names.index("IA_lp10_magnitude")
    assert np.all(features[:-1, low:low + 2] == 0)
    assert masks[:-1, low:low + 2].all()
    assert not masks[-1, low:low + 2].any()
    assert features[-1, low] == pytest.approx(0.2)
    assert meta["feature_provenance"][low] == 1
    short = SpectralFeatureBuilder(SpectralFeatureConfig("B_PHASE_H123"))
    assert short.schema.names == builder.schema.names[:36]
    assert short.config.pdr_context_samples(timebase) == 10 * spp


def test_phase_contract_recovers_equivalent_phase_voltages_from_two_lines() -> None:
    from osc_tools.features.phasor import calculate_linear_voltages

    raw = _balanced_raw()
    line = raw.copy()
    line[:, 4:7] = np.column_stack(calculate_linear_voltages(*raw[:, 4:7].T))
    line[:, 5] = np.nan
    builder = SpectralFeatureBuilder(SpectralFeatureConfig("B_PHASE_H123"))
    phase, _, _ = builder.build(raw, 32)
    derived, mask, meta = builder.build(line, 32, voltage_basis="line")
    assert not mask[0, :12].any()
    np.testing.assert_allclose(derived[0, :12], phase[0, :12], atol=5e-7)
    assert meta["feature_provenance"][:12] == [1] * 6 + [2] * 6


def test_version_b_has_only_symmetric_features_and_masks_unavailable_harmonics() -> None:
    builder = SpectralFeatureBuilder(SpectralFeatureConfig("B"))
    features, mask, metadata = builder.build(_balanced_raw(12), spp=12)
    assert features.shape == (1, 156)
    assert metadata["available_harmonics"] == [1, 2, 3, 4, 5, 6]
    assert mask.any()


def test_balanced_positive_sequence_dominates_h1_symmetric_components() -> None:
    builder = SpectralFeatureBuilder(SpectralFeatureConfig("B", low_periods=()))
    features, _, metadata = builder.build(_balanced_raw(64), spp=64)
    names = metadata["feature_names"]
    magnitudes = {name: features[0, index] for index, name in enumerate(names) if name.endswith("h1_magnitude")}
    assert magnitudes["I1_h1_magnitude"] > 0.99
    assert magnitudes["I2_h1_magnitude"] < 1e-5
    assert magnitudes["I0_h1_magnitude"] < 1e-5


def test_same_physical_phase_at_50_and_60_hz() -> None:
    builder = SpectralFeatureBuilder(SpectralFeatureConfig("B", low_periods=()))
    at_50, _, metadata_50 = builder.build(_balanced_raw(32), spp=32)
    at_60, _, metadata_60 = builder.build(_balanced_raw(32), spp=32)
    assert metadata_50["spp"] == metadata_60["spp"] == 32
    assert np.allclose(at_50, at_60, atol=1e-6, equal_nan=True)


def test_line_voltage_basis_masks_only_zero_sequence_voltage() -> None:
    raw = _balanced_raw(32)
    raw[:, 4] = raw[:, 4] - raw[:, 5]
    raw[:, 5] = raw[:, 5] - raw[:, 6]
    raw[:, 6] = -(raw[:, 4] + raw[:, 5])
    builder = SpectralFeatureBuilder(SpectralFeatureConfig("B", standard_harmonics=1, low_periods=()))
    features, mask, metadata = builder.build(raw, spp=32, voltage_basis="line")
    u0_indices = [i for i, name in enumerate(metadata["feature_names"]) if name.startswith("U0_")]
    other_indices = [i for i in range(features.shape[1]) if i not in u0_indices]
    assert mask[:, u0_indices].all()
    assert not mask[:, other_indices].any()
    assert all(metadata["feature_provenance"][i] == 0 for i in u0_indices)
    derived_indices = [i for i, name in enumerate(metadata["feature_names"]) if name.startswith(("I1_", "U1_"))]
    assert all(metadata["feature_provenance"][i] == 2 for i in derived_indices)
