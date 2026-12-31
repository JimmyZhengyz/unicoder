# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for RG-GRPO EOS injection, truncation skipping, and config defaults."""

from __future__ import annotations

import importlib.util
import sys
import unittest
from pathlib import Path

import torch

EASYR1_ROOT = Path(__file__).resolve().parents[2]
if str(EASYR1_ROOT) not in sys.path:
    sys.path.insert(0, str(EASYR1_ROOT))

# Load reference_guidance directly so pure unit tests run even without pyyaml installed
_rg_spec = importlib.util.spec_from_file_location(
    "reference_guidance_standalone",
    EASYR1_ROOT / "verl/trainer/reference_guidance.py",
)
assert _rg_spec is not None and _rg_spec.loader is not None
_rg_mod = importlib.util.module_from_spec(_rg_spec)
_rg_spec.loader.exec_module(_rg_mod)
build_reference_token_ids = _rg_mod.build_reference_token_ids
select_reference_targets = _rg_mod.select_reference_targets
update_adaptive_threshold = _rg_mod.update_adaptive_threshold

try:
    from verl.trainer.config import AlgorithmConfig, TrainerConfig
except ImportError:
    AlgorithmConfig = None  # type: ignore[assignment]
    TrainerConfig = None  # type: ignore[assignment]


class _DummyTokenizer:
    eos_token_id = 999

    def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
        return [ord(ch) for ch in text]


class TestReferenceGuidanceRework(unittest.TestCase):
    def test_appends_eos_without_duplication(self) -> None:
        tok = _DummyTokenizer()
        ids, skipped = build_reference_token_ids(tok, "abc", response_len=10, append_eos=True, skip_truncated_gt=True)
        self.assertFalse(skipped)
        self.assertEqual(ids, [ord("a"), ord("b"), ord("c"), 999])

        # Already ending in EOS should not double-append
        class _EndsWithEosTok(_DummyTokenizer):
            def encode(self, text: str, add_special_tokens: bool = False) -> list[int]:
                return [1, 2, 999]

        ids2, skipped2 = build_reference_token_ids(_EndsWithEosTok(), "x", response_len=3, append_eos=True)
        self.assertFalse(skipped2)
        self.assertEqual(ids2, [1, 2, 999])

    def test_skips_overlong_gt_when_enabled(self) -> None:
        tok = _DummyTokenizer()
        # Length 5 + 1 EOS = 6 > response_len=5 -> must skip
        ids, skipped = build_reference_token_ids(tok, "abcde", response_len=5, append_eos=True, skip_truncated_gt=True)
        self.assertTrue(skipped)
        self.assertIsNone(ids)

        # When skip_truncated_gt=False, reserves final slot for EOS
        ids_trunc, skipped_trunc = build_reference_token_ids(
            tok, "abcde", response_len=5, append_eos=True, skip_truncated_gt=False
        )
        self.assertFalse(skipped_trunc)
        self.assertEqual(ids_trunc, [ord("a"), ord("b"), ord("c"), ord("d"), 999])

    def test_select_worst_and_adaptive_threshold(self) -> None:
        grouped = torch.tensor([[0.2, 0.05, 0.4], [0.9, 0.8, 0.7]])
        thresh = update_adaptive_threshold(grouped, previous=None, quantile=0.5, ema_decay=0.9)
        self.assertAlmostEqual(thresh, 0.65, places=5)
        targets = select_reference_targets(grouped, mode="threshold", threshold=thresh, target="worst")
        self.assertEqual(targets, [(0, 1)])

    def test_config_exposes_new_rework_fields(self) -> None:
        if AlgorithmConfig is None or TrainerConfig is None:
            self.skipTest("pyyaml/verl config dependencies unavailable in local system python")
        algo = AlgorithmConfig()
        self.assertTrue(algo.reference_guidance_append_eos)
        self.assertTrue(algo.reference_guidance_skip_truncated_gt)
        self.assertTrue(algo.reference_guidance_defer_reward_after_rollout_release)
        trainer = TrainerConfig()
        self.assertIsNone(trainer.metrics_jsonl_path)


if __name__ == "__main__":
    unittest.main()
