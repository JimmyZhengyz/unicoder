# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import sys
from pathlib import Path

from PIL import Image, ImageDraw


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.research.metric_sensitivity import PERTURBATIONS, monotonicity, perturb_image, pixel_similarity  # noqa: E402


def test_deletion_severity_decreases_pixel_similarity():
    image = Image.new("RGB", (64, 64), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((8, 8, 56, 56), fill="black")
    scores = [pixel_similarity(image, perturb_image(image, "deletion", severity)) for severity in (0.25, 0.5, 1.0)]
    assert monotonicity(scores)["passed"]
    assert scores[0] > scores[-1]


def test_lower_is_better_metric_must_increase_with_corruption():
    assert monotonicity([0.1, 0.2, 0.4], higher_is_better=False)["passed"]
    assert not monotonicity([0.1, 0.3, 0.2], higher_is_better=False)["passed"]


def test_every_perturbation_has_monotonic_underlying_pixel_error():
    image = Image.new("RGB", (80, 64), "white")
    draw = ImageDraw.Draw(image)
    draw.rectangle((3, 5, 30, 28), fill="red")
    draw.rectangle((42, 9, 75, 22), fill="blue")
    draw.ellipse((18, 35, 56, 61), fill="green")
    for perturbation in PERTURBATIONS:
        scores = [
            pixel_similarity(image, perturb_image(image, perturbation, severity))
            for severity in (0.25, 0.5, 0.75, 1.0)
        ]
        assert monotonicity(scores)["passed"], (perturbation, scores)
