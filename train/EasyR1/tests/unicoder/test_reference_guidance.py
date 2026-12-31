# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import pytest
import torch

from verl.trainer.core_algos import compute_reference_imitation_loss
from verl.trainer.reference_guidance import select_reference_targets, update_adaptive_threshold


def test_threshold_can_preserve_first_or_select_worst():
    scores = torch.tensor([[0.2, 0.1, 0.3], [0.8, 0.9, 0.7]])
    assert select_reference_targets(scores, "threshold", 0.5, "first") == [(0, 0)]
    assert select_reference_targets(scores, "threshold", 0.5, "worst") == [(0, 1)]


def test_execution_failure_requires_every_rollout_to_fail():
    scores = torch.tensor([[0.1, 0.2], [0.0, 0.4]])
    execution = torch.tensor([[0.0, 0.0], [0.0, 1.0]])
    assert select_reference_targets(scores, "execution_failure", 1.0, "worst", execution) == [(0, 0)]


def test_adaptive_threshold_uses_quantile_and_ema():
    scores = torch.tensor([[0.1, 0.2], [0.4, 0.5], [0.8, 0.9]])
    initial = update_adaptive_threshold(scores, None, quantile=0.5, ema_decay=0.9)
    updated = update_adaptive_threshold(scores + 0.2, initial, quantile=0.5, ema_decay=0.5)
    assert initial == pytest.approx(0.5)
    assert updated == pytest.approx(0.6)


def test_reference_imitation_loss_ignores_non_reference_sequences():
    log_probs = torch.tensor([[-1.0, -2.0], [-9.0, -9.0]])
    response_mask = torch.ones_like(log_probs)
    reference_mask = torch.tensor([True, False])
    loss = compute_reference_imitation_loss(log_probs, response_mask, reference_mask)
    assert loss.item() == pytest.approx(1.5)
    zero = compute_reference_imitation_loss(log_probs, response_mask, torch.tensor([False, False]))
    assert zero.item() == 0.0
