# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Offline unit tests for 3-domain symbolic attributes, Hybrid fallback, and GT cache."""

from __future__ import annotations

import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest import mock

EASYR1_ROOT = Path(__file__).resolve().parents[2]
if str(EASYR1_ROOT) not in sys.path:
    sys.path.insert(0, str(EASYR1_ROOT))

from examples.reward_function.local_attribute_extractor import parse_llm_attribute_json
from examples.reward_function.symbolic_attributes import (
    extract_deterministic_with_diagnostics,
    needs_llm_fallback,
    soft_recall,
)
from examples.reward_function import v2c


class TestSymbolicAttributes(unittest.TestCase):
    def test_python_variable_tracking_and_rgb_tuples(self) -> None:
        code = """
import matplotlib.pyplot as plt
palette = ['#1f77b4', (1.0, 0.0, 0.0)]
chart_title = "Quarterly Sales"
fig, ax = plt.subplots(figsize=(8, 4))
ax.bar(['Q1', 'Q2'], [10, 20], color=palette)
ax.set_title(chart_title)
ax.set_xlabel("Quarter")
ax.set_ylim(0, 30)
"""
        attrs, diag = extract_deterministic_with_diagnostics(code, language="python")
        self.assertEqual(diag["language"], "python")
        self.assertFalse(diag["has_dynamic_expr"])
        self.assertIn("#1F77B4", attrs["color"])
        self.assertIn("#FF0000", attrs["color"])
        self.assertIn("quarterly sales", attrs["text"])
        self.assertIn("quarter", attrs["text"])
        self.assertIn("bar", attrs["structure"])
        self.assertIn("figsize:8,4", attrs["geometry"])
        self.assertFalse(needs_llm_fallback(code, "python", attrs, diag["has_dynamic_expr"]))

    def test_html_style_css_and_tailwind_fallback(self) -> None:
        html = """
<!DOCTYPE html>
<html>
<head>
  <style>
    .container { display: flex; background-color: #f8fafc; color: rgb(15, 23, 42); width: 960px; }
    .btn { background: crimson; }
  </style>
</head>
<body>
  <header><h1>Pricing Plan</h1></header>
  <main class="container"><button class="btn">Buy Now</button></main>
</body>
</html>
"""
        attrs, diag = extract_deterministic_with_diagnostics(html, language="html")
        self.assertEqual(diag["language"], "html")
        self.assertIn("#F8FAFC", attrs["color"])
        self.assertIn("#0F172A", attrs["color"])
        self.assertIn("#DC143C", attrs["color"])
        self.assertIn("css:display=flex", attrs["structure"])
        self.assertIn("header", attrs["structure"])
        self.assertIn("pricing plan", attrs["text"])
        self.assertIn("buy now", attrs["text"])
        self.assertFalse(needs_llm_fallback(html, "html", attrs, diag["has_dynamic_expr"]))

        tw_html = "<!DOCTYPE html><html><body><div class='bg-blue-500 text-slate-900'>Card</div></body></html>"
        tw_attrs, tw_diag = extract_deterministic_with_diagnostics(tw_html, language="html")
        self.assertTrue(tw_diag["has_dynamic_expr"])
        self.assertTrue(needs_llm_fallback(tw_html, "html", tw_attrs, tw_diag["has_dynamic_expr"]))

    def test_svg_style_and_tspan(self) -> None:
        svg = """
<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">
  <style>.bg { fill: #224466; stroke: orange; }</style>
  <rect class="bg" width="100" height="100"/>
  <text x="10" y="20"><tspan>Logo</tspan></text>
</svg>
"""
        attrs, _ = extract_deterministic_with_diagnostics(svg, language="svg")
        self.assertIn("#224466", attrs["color"])
        self.assertIn("#FFA500", attrs["color"])
        self.assertIn("logo", attrs["text"])
        self.assertIn("viewbox:0 0 100 100", attrs["geometry"])

    def test_llm_json_parser_and_gt_disk_cache(self) -> None:
        raw = 'Here is the JSON:\n{"text": ["Title", "Axis"], "color": ["red", "#00ff00"], "geometry": ["0,10"], "structure": ["bar"]}'
        parsed = parse_llm_attribute_json(raw)
        self.assertEqual(parsed["text"], ["axis", "title"])
        self.assertEqual(parsed["color"], ["#00FF00", "#FF0000"])
        score, _ = soft_recall(parsed, parsed)
        self.assertEqual(score, 1.0)

        with tempfile.TemporaryDirectory() as tmpdir:
            with mock.patch.dict(os.environ, {"ATTRIBUTE_GT_CACHE": tmpdir}):
                code = "import matplotlib.pyplot as plt\nplt.plot([1,2], color='#123456')\nplt.title('Demo')"
                v2c._write_cached_attributes(code, "hybrid", parsed)
                loaded = v2c._read_cached_attributes(code, "hybrid")
                self.assertEqual(loaded, parsed)


if __name__ == "__main__":
    unittest.main()
