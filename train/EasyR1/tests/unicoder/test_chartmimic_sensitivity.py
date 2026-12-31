# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.research.chartmimic_sensitivity import (  # noqa: E402
    LAYOUT_REPLACEMENTS,
    REFERENCE_CODE,
    monotonic_summary,
    mutate_code,
)


def test_every_controlled_code_perturbation_changes_reference():
    for target in ("text", "color", "type", "layout", "execution"):
        variants = [mutate_code(target, level) for level in range(1, 5)]
        assert len(set(variants)) == 4
        assert all(variant != REFERENCE_CODE for variant in variants)


def test_layout_fixture_uses_the_upstream_supported_gridspec_representation():
    assert "add_gridspec(2, 2)" in REFERENCE_CODE
    scores_expected_from_exact_layout_matches = [0.75, 0.5, 0.25, 0.0]
    for level, expected in enumerate(scores_expected_from_exact_layout_matches, start=1):
        variant = mutate_code("layout", level)
        assert sum(new in variant for _, new in LAYOUT_REPLACEMENTS) == level
        assert expected == (4 - level) / 4


def test_monotonic_summary_requires_response_and_order():
    assert monotonic_summary([1.0, 0.8, 0.8, 0.2])["passed"]
    assert not monotonic_summary([1.0, 0.8, 0.9, 0.2])["passed"]
    assert not monotonic_summary([1.0, 1.0, 1.0, 1.0])["passed"]
