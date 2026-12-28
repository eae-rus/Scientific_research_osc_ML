"""Regression tests for the fine grid, switching loss and frozen core."""

import numpy as np
import pytest

torch = pytest.importorskip("torch")
from osc_tools.pdr.memory_stability import stable_grid, lanes, switching_cost
from osc_tools.pdr.h123_memory import H123Memory


def test_plain_zones_keep_order_and_reset_pairs(monkeypatch):
    from types import SimpleNamespace
    from scripts.phase5_experiments import run_pdr_memory as runner

    tb = SimpleNamespace(sampling_rate_hz=1000, spp=20)
    y = np.arange(800) >= 500
    records = [(i, None, None, None, tb, y, np.ones_like(y)) for i in range(3)]
    monkeypatch.setattr(runner, "windows", lambda r, ends: (
        torch.tensor(ends), torch.full((len(ends),), r[0])))
    zones = runner.sample_zones(records, np.random.default_rng(43), 10, 8)
    assert sorted(np.bincount([int(z[1][0]) for z in zones])) == [3, 3, 4]
    for ends, _, target, valid, guard in zones:
        assert valid.all() and not guard[0]
        assert torch.all(ends.diff() == 1)
        assert not guard[1:][target.diff() != 0].any()
    fixed = runner.sample_zones(records, None, 0, 8)
    assert len(fixed) == 3 * 32
    assert len(torch.unique(torch.cat([z[0] for z in fixed[:32]]))) == 256


@pytest.mark.parametrize("rate", [600, 800, 1000, 1200, 1600, 6400])
def test_physical_history_and_edges(rate):
    y = np.ones(rate, dtype=int)
    y[rate // 2 :] = 0
    mask = np.ones_like(y, dtype=bool)
    mask[rate * 3 // 4] = False
    ends, valid, stable = stable_grid(y, mask, rate, rate // 50, 0)
    width = lanes(rate)
    assert np.all(np.diff(ends) > 0)
    for n in (1, 4):
        assert np.all(ends[width * n :] - ends[: -width * n] == n * rate // 200)
    assert not stable[0]
    assert stable.any()
    assert np.all(valid[stable])
    for point in (rate // 2, rate * 3 // 4):
        assert not stable[abs(ends - point) <= rate // 200].any()


def test_switch_penalty_counts_lanes_in_time_not_across_records():
    # First record makes two extra switches, second record stays opposite.
    x = torch.tensor([[2.0, -2.0], [-2.0, -2.0], [2.0, -2.0]], requires_grad=True)
    z = torch.stack((x * 0, x, x * 0 + 1), dim=-1)
    y = torch.ones_like(x)
    stable = torch.ones_like(x, dtype=torch.bool)
    stable[0] = False
    cost, _, edges = switching_cost(z, y, stable)
    assert edges == 2 and 1.9 < cost.item() < 2
    left, prev, _ = switching_cost(z[:2], y[:2], stable[:2])
    right, _, _ = switching_cost(z[2:], y[2:], stable[2:], prev)
    torch.testing.assert_close(left + right, cost)
    assert not prev.requires_grad
    assert switching_cost(z, y, ~stable)[0] == 0
    assert switching_cost(z, -y, stable)[0] == 0
    cost.backward()
    assert x.grad[1, 0] < 0 and not x.grad[:, 1].any()


def test_applicability_toggling_is_not_free():
    target = torch.ones(3, 1)
    z = torch.zeros(3, 1, 3)
    z[:, 0, 2] = torch.tensor([2.0, -2.0, 2.0])
    cost, _, edges = switching_cost(z, -target, target.bool())
    assert edges == 2 and cost > 1.9


def test_only_adapter_updates_after_train_call():
    from osc_tools.ml.models.transformer import PhysicalKANTransformer
    from osc_tools.pdr.pdr_trainer import PDRTaskHead

    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        net = H123Memory(
            PhysicalKANTransformer(
                num_input_channels=36,
                d_model=128,
                num_heads=8,
                num_layers=24,
                d_ff=512,
                signed_complex_input=True,
                cyclic_angle_encoding=True,
                use_provenance_embedding=True,
            ),
            PDRTaskHead(128),
        ).freeze_core()
        net.eval().train()
        assert net.adapter.training and not net.base.training and not net.head.training
        assert sum(t.numel() for t in net.parameters() if t.requires_grad) == 20768
        x = torch.randn(2, 5, 36)
        h, mask = net.encode(x, torch.ones_like(x, dtype=torch.long))
        assert not h.requires_grad
        out, _ = net.step(h, mask, torch.ones(2, 4, 195))
        out["logits"].sum().backward()
        assert net.adapter[-1].weight.grad.abs().sum() > 0
        assert all(
            p.grad is None for layer in (net.base, net.head) for p in layer.parameters()
        )
    finally:
        torch.set_num_threads(threads)


def test_random_points_exclude_hidden_changes_and_record_boundaries(monkeypatch):
    from types import SimpleNamespace
    from scripts.phase5_experiments import run_pdr_memory as runner

    tb = SimpleNamespace(sampling_rate_hz=1000, spp=20)
    y = np.ones(2000, dtype=int)
    y[400:420] = 0
    mask = np.zeros_like(y, dtype=bool)
    mask[np.arange(250, 1900, 100)] = True
    monkeypatch.setattr(runner, "windows", lambda r, ends: (
        torch.tensor(ends), torch.full((len(ends),), r[0])))
    records = [(i, None, None, None, tb, y, mask) for i in range(3)]
    groups = runner.sample_points(records, None, 0, 8)
    assert not groups[0][4][2]  # 350 -> 450 straddles two edges
    groups = runner.sample_points(records, np.random.default_rng(43), 6, 8)
    assert len(groups) == 6
    for ends, _, _, _, guard in groups:
        assert not guard[0]
        assert (ends.diff() >= 100).all()


def test_sparse_penalty_counts_returns_without_cross_record_pairs():
    from osc_tools.pdr.memory_stability import sparse_switching_cost

    logits = torch.tensor([[[0., 6., 6.]], [[6., 0., 6.]], [[0., 6., 6.]]],
                          requires_grad=True)
    y = torch.ones((3, 1), dtype=torch.long)
    guard = torch.tensor([[False], [True], [True]])
    cost, _, count = sparse_switching_cost(logits, y, guard)
    assert count == 2 and cost.item() == pytest.approx(2., abs=.001)
    cost.backward()
    assert logits.grad.abs().sum() > 0
    y[1] = 0
    cost, _, count = sparse_switching_cost(logits, y, guard)
    assert count == 0 and cost == 0
