# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for HTML completeness gating, blank detection, and v2c 3-domain rewards."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path
from unittest import mock

from PIL import Image, ImageDraw

EASYR1_ROOT = Path(__file__).resolve().parents[2]
if str(EASYR1_ROOT) not in sys.path:
    sys.path.insert(0, str(EASYR1_ROOT))

from examples.reward_function.html_renderer import check_html_completeness, is_non_blank_image
from examples.reward_function.python_renderer import render_python_single
from examples.reward_function import v2c


def _make_non_blank_image() -> Image.Image:
    img = Image.new("RGB", (128, 128), color=(255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([16, 16, 112, 112], fill=(31, 119, 180))
    return img


class TestHtmlCompletenessAndBlankCheck(unittest.TestCase):
    def test_valid_html_passes(self) -> None:
        html = "<!DOCTYPE html><html><head><style>body{color:#111;}</style></head><body><h1>Title</h1></body></html>"
        ok, reasons = check_html_completeness(html)
        self.assertTrue(ok)
        self.assertEqual(reasons, [])

    def test_truncated_html_fails(self) -> None:
        html = "<!DOCTYPE html><html><head><style>.card { color: red;"
        ok, reasons = check_html_completeness(html)
        self.assertFalse(ok)
        self.assertIn("missing_html_close", reasons)
        self.assertIn("missing_style_close", reasons)
        self.assertIn("missing_body_open", reasons)

    def test_repetition_degeneration_fails(self) -> None:
        repeated = "\n".join(["<div class='repeating-row-item-12345'>Item</div>"] * 25)
        html = f"<!DOCTYPE html><html><body>{repeated}</body></html>"
        ok, reasons = check_html_completeness(html)
        self.assertFalse(ok)
        self.assertIn("excessive_consecutive_identical_lines", reasons)

    def test_blank_and_non_blank_images(self) -> None:
        white = Image.new("RGB", (128, 128), color=(255, 255, 255))
        black = Image.new("RGB", (128, 128), color=(0, 0, 0))
        self.assertFalse(is_non_blank_image(white))
        self.assertFalse(is_non_blank_image(black))
        self.assertTrue(is_non_blank_image(_make_non_blank_image()))


class TestV2CThreeDomainReward(unittest.TestCase):
    def test_extract_code_handles_html_with_inline_svg(self) -> None:
        response = (
            "```html\n<!DOCTYPE html><html><body><div><svg><rect width='10' height='10'/></svg></div></body></html>\n```"
        )
        code, lang = v2c.extract_code(response)
        self.assertEqual(lang, "html")
        self.assertIn("<!DOCTYPE html>", code)

    def test_extract_code_handles_python_and_svg(self) -> None:
        py_code, py_lang = v2c.extract_code("```python\nimport matplotlib.pyplot as plt\nplt.plot([1,2])\n```")
        self.assertEqual(py_lang, "python")
        self.assertIn("plt.plot", py_code)

        svg_code, svg_lang = v2c.extract_code("<svg viewBox='0 0 10 10'><circle cx='5' cy='5' r='4'/></svg>")
        self.assertEqual(svg_lang, "svg")
        self.assertIn("<circle", svg_code)

    def test_compute_score_three_domains_and_domain_mismatch(self) -> None:
        fake_img = _make_non_blank_image()
        gt_img = _make_non_blank_image()
        inputs = [
            {
                "response": "```python\nimport matplotlib.pyplot as plt\nplt.bar(['A'], [1], color='#FF0000')\nplt.title('Sales')\n```",
                "ground_truth": "```python\nimport matplotlib.pyplot as plt\nplt.bar(['A'], [1], color='#FF0000')\nplt.title('Sales')\n```",
                "images": gt_img,
                "source": "chart2code-160k-reconstruction",
            },
            {
                "response": "```svg\n<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'><rect width='64' height='64' fill='#00FF00'/></svg>\n```",
                "ground_truth": "```svg\n<svg xmlns='http://www.w3.org/2000/svg' width='64' height='64'><rect width='64' height='64' fill='#00FF00'/></svg>\n```",
                "images": gt_img,
                "source": "svg-stack",
            },
            {
                "response": "```html\n<!DOCTYPE html><html><head><style>body{background:#FFFFFF;color:#112233;}</style></head><body><h1>Hello</h1></body></html>\n```",
                "ground_truth": "```html\n<!DOCTYPE html><html><head><style>body{background:#FFFFFF;color:#112233;}</style></head><body><h1>Hello</h1></body></html>\n```",
                "images": gt_img,
                "source": "web2code",
            },
            # Domain mismatch: HTML task but model outputs Python
            {
                "response": "```python\nimport matplotlib.pyplot as plt\nplt.plot([1,2])\n```",
                "ground_truth": "```html\n<!DOCTYPE html><html><body><h1>Web</h1></body></html>\n```",
                "images": gt_img,
                "source": "web2code",
            },
        ]

        with (
            mock.patch.object(v2c, "render_python_batch", return_value=[(1.0, fake_img, {"status": "ok"})]),
            mock.patch.object(v2c, "render_svg", return_value=fake_img),
            mock.patch.object(v2c, "render_html_batch", return_value=[(1.0, fake_img, {"status": "ok"})]),
            mock.patch.object(v2c, "compute_clip_scores_batch", return_value=[0.9, 0.85, 0.88]),
        ):
            scores = v2c.compute_score(
                inputs,
                weight_exec=0.1,
                weight_clip=0.7,
                weight_attr=0.2,
                enable_attr_reward=True,
                attribute_backend="deterministic",
                enforce_domain_match=True,
                use_time_shared_gpu=False,
            )

        self.assertEqual(len(scores), 4)
        self.assertEqual(scores[0]["exec_chart"], 1.0)
        self.assertNotIn("exec_html", scores[0])
        self.assertAlmostEqual(scores[0]["overall"], 0.1 * 1.0 + 0.7 * 0.9 + 0.2 * 1.0, places=5)

        self.assertEqual(scores[1]["exec_svg"], 1.0)
        self.assertAlmostEqual(scores[1]["overall"], 0.1 * 1.0 + 0.7 * 0.85 + 0.2 * 1.0, places=5)

        self.assertEqual(scores[2]["exec_html"], 1.0)
        self.assertAlmostEqual(scores[2]["overall"], 0.1 * 1.0 + 0.7 * 0.88 + 0.2 * 1.0, places=5)

        # Mismatched sample gets zero across the board
        self.assertEqual(scores[3]["domain_match"], 0.0)
        self.assertEqual(scores[3]["execution"], 0.0)
        self.assertEqual(scores[3]["overall"], 0.0)

    def test_python_subprocess_renderer_real_execution(self) -> None:
        ok_code = (
            "import matplotlib.pyplot as plt\n"
            "plt.bar(['A', 'B'], [3, 7], color='#1f77b4')\n"
            "plt.title('Subprocess Test')\n"
            "plt.savefig('ignored_user_out.png')\n"
            "plt.close('all')\n"
        )
        score, img, meta = render_python_single(ok_code, timeout_s=15)
        self.assertEqual(score, 1.0, msg=f"Unexpected python render failure: {meta}")
        self.assertIsNotNone(img)
        self.assertTrue(is_non_blank_image(img))

        bad_score, bad_img, bad_meta = render_python_single("def broken(:", timeout_s=5)
        self.assertEqual(bad_score, 0.0)
        self.assertIsNone(bad_img)
        self.assertEqual(bad_meta["status"], "syntax_error")


if __name__ == "__main__":
    unittest.main()
