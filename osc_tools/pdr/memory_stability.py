"""Causal time grid and target-gated total variation for the memory experiment."""

import numpy as np
import torch


def lanes(rate):
    """One lane per 1 ms offset (at most one per native sample)."""
    step = rate * 0.005
    if not np.isclose(step, round(step)) or step < 1:
        raise ValueError(f"Need an integer number of samples per 5 ms, got {rate} Hz")
    return min(5, round(step))


def stable_grid(y, mask, rate, spp, shift, smoke=False):
    """Time order is tick, then lane. History travels along each lane only."""
    count = lanes(rate)
    step = round(rate * 0.005)
    ticks = np.arange(spp - 1 + shift, len(y), step)
    offsets = np.rint(np.arange(count) * step / count).astype(int)
    ends = (ticks[:, None] + offsets).ravel()
    ends = ends[ends < len(y)]
    if smoke:
        ends = ends[: 64 * count]
    # Exclude the whole ±5 ms neighbourhood of every reference edge and
    # annotation gap, including changes between two sampled positions.
    supervised = mask.astype(bool) & (np.arange(len(y)) >= 10 * spp - 1)
    bad = ~supervised | np.r_[False, y[1:] != y[:-1]]
    prefix = np.r_[0, np.cumsum(bad)]
    left = np.r_[ends[0], ends[:-1]] - step
    right = ends + step + 1
    stable = (left >= 0) & (right <= len(y))
    stable &= prefix[right.clip(max=len(y))] == prefix[left.clip(min=0)]
    stable[0] = False
    return ends, supervised[ends], stable


def switching_cost(logits, target, stable, previous=None):
    """Return summed soft variation, detached boundary and hard edge counts.

    logits [time, record, 3] contains two class logits and one validity logit.
    stable[t] authorises the pair ending at t, never a pair between records.
    """
    margin = logits[..., 1] - logits[..., 0]
    soft = torch.sigmoid(2.0 * torch.stack((margin, logits[..., 2]), -1))
    prev = soft[:1].detach() if previous is None else previous
    joined = torch.cat((prev, soft))
    allowed = torch.stack((stable & (target >= 0), stable), -1)
    variation = ((joined[1:] - joined[:-1]).abs() * allowed).sum()
    with torch.no_grad():
        # Measured changes of the actual three-state decision, not the surrogate.
        states = torch.where(joined[..., 1] >= 0.5, (joined[..., 0] > 0.5).long(), -1)
        switches = ((states[1:] != states[:-1]) & stable).sum()
    return variation, soft[-1:].detach(), switches


def sparse_switching_cost(logits, target, stable, previous=None):
    """Soft count of excess state changes within constant reference intervals.

    Each column is one independently sampled group. Total variation between
    two categorical distributions tends to 0/1 for confident equal/unequal
    decisions. A change in the reference permits one change on that pair only.
    """
    if previous is not None:
        raise ValueError("Independent groups cannot share history")
    direction = torch.sigmoid(2 * (logits[..., 1] - logits[..., 0]))
    valid = torch.sigmoid(2 * logits[..., 2])
    prob = torch.stack((1-valid, valid*(1-direction), valid*direction), dim=-1)
    tv = .5 * (prob[1:] - prob[:-1]).abs().sum(-1)
    allowed = stable[1:] & (target[1:] == target[:-1])
    penalty = (tv * allowed).sum()
    with torch.no_grad():
        decision = torch.where(valid >= .5, (direction > .5).long(), -1)
        switches = ((decision[1:] != decision[:-1]) & allowed).sum()
    return penalty, None, switches
