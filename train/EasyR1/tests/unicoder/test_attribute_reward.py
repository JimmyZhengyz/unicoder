# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import os
import unittest

from examples.reward_function.v2c import attribute_reward, extract_attributes_via_api


API_TESTS_ENABLED = (
    os.getenv("RUN_V2C_API_TESTS") == "1"
    and bool(os.getenv("ATTRIBUTE_API_KEY") or os.getenv("DASHSCOPE_API_KEY"))
    and bool(os.getenv("ATTRIBUTE_API_BASE_URL"))
)


@unittest.skipUnless(API_TESTS_ENABLED, "Set RUN_V2C_API_TESTS=1 and API environment variables")
class TestAttributeRewardIntegration(unittest.TestCase):
    def test_real_attribute_extraction(self):
        code = """
import matplotlib.pyplot as plt
plt.title("Revenue Growth")
plt.plot([1, 2], [3, 4], color="blue")
plt.xlabel("Q1 2024")
"""
        attributes = extract_attributes_via_api(code)
        self.assertIn("revenue growth", attributes["text"])
        self.assertIn("#0000ff", [color.lower() for color in attributes["color"]])

    def test_real_attribute_reward(self):
        ground_truth = """
import matplotlib.pyplot as plt
plt.title("Comparison")
plt.bar(["A", "B"], [10, 20], color="red")
"""
        generated = """
import matplotlib.pyplot as plt
plt.title("Comparison")
plt.bar(["A", "B"], [10, 20], color="blue")
"""
        score = attribute_reward(generated, ground_truth)
        # Text/structure should contribute positively while the color mismatch
        # prevents a perfect score. The API may legitimately return additional
        # non-empty categories, so the exact category-average is not fixed.
        self.assertGreater(score, 0.0)
        self.assertLess(score, 1.0)


if __name__ == "__main__":
    unittest.main()
