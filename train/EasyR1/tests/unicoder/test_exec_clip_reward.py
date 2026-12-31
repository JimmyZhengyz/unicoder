# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import io
import os
import unittest

import matplotlib.pyplot as plt
from PIL import Image

from examples.reward_function.v2c import clip_reward, execution_reward


def create_dummy_ground_truth() -> Image.Image:
    plt.figure()
    plt.plot([1, 2, 3], [1, 2, 3])
    plt.title("Ground truth plot")
    plt.axis("off")
    buffer = io.BytesIO()
    plt.savefig(buffer, format="png")
    buffer.seek(0)
    image = Image.open(buffer).convert("RGB")
    plt.close()
    return image


@unittest.skipUnless(
    os.getenv("RUN_V2C_INTEGRATION_TESTS") == "1",
    "Set RUN_V2C_INTEGRATION_TESTS=1 to load CLIP and execute generated code",
)
class TestExecutionClipRewardIntegration(unittest.TestCase):
    def test_similar_plot_executes_and_scores(self):
        code = """
import matplotlib.pyplot as plt
plt.plot([1, 2, 3], [1, 2, 3])
plt.title("Test plot")
plt.axis("off")
"""
        execution_score, generated = execution_reward(code, "python")
        self.assertEqual(execution_score, 1.0)
        self.assertIsNotNone(generated)
        self.assertGreaterEqual(clip_reward(generated, create_dummy_ground_truth()), 0.0)


if __name__ == "__main__":
    unittest.main()
