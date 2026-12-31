# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Positive & negative control tests for symbolic attribute parser (v2)."""

from __future__ import annotations

import pytest

from examples.reward_function.symbolic_attributes import (
    extract_deterministic_attributes as extract_v1,
    soft_recall,
)
from examples.reward_function.symbolic_attributes_v2 import (
    extract_deterministic_attributes_v2 as extract_v2,
    soft_f1,
)


def test_svg_negative_controls_catch_path_shift_scale_and_color_swap():
    gt = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<path d="M10 10 L40 10 L40 40 L10 40 Z" fill="#FF0000"/>'
        '<path d="M60 60 L90 60 L90 90 L60 90 Z" fill="#0000FF"/>'
        "</svg>"
    )
    # 1. Shifted path geometry (old v1 was completely blind: score=1.0!)
    shifted = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<path d="M50 10 L80 10 L80 40 L50 40 Z" fill="#FF0000"/>'
        '<path d="M10 60 L40 60 L40 90 L10 90 Z" fill="#0000FF"/>'
        "</svg>"
    )
    v1_score, _ = soft_recall(extract_v1(shifted, "svg"), extract_v1(gt, "svg"))
    v2_score, v2_cats = soft_recall(extract_v2(shifted, "svg"), extract_v2(gt, "svg"))
    assert v1_score == pytest.approx(1.0), "Expected old v1 parser to be blind to path shift"
    assert v2_score < 0.80, f"A_new must penalize shifted paths, got {v2_score} ({v2_cats})"
    assert v2_cats["geometry"] < 0.50

    # 2. Swapped colors between the two path positions
    color_swapped = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<path d="M10 10 L40 10 L40 40 L10 40 Z" fill="#0000FF"/>'
        '<path d="M60 60 L90 60 L90 90 L60 90 Z" fill="#FF0000"/>'
        "</svg>"
    )
    v2_swap, v2_swap_cats = soft_recall(extract_v2(color_swapped, "svg"), extract_v2(gt, "svg"))
    assert v2_swap < 0.95 and v2_swap_cats["geometry"] < 0.85


def test_svg_positive_controls_invariant_to_equivalent_rewrites():
    gt = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<path d="M10 10 L40 10 L40 40 L10 40 Z" fill="#FF0000"/>'
        "</svg>"
    )
    # 1. Relative path commands + minor decimal rounding + redundant <g> wrapper
    rel_equiv = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<g fill="red"><path d="m10.02 9.98 l30 0 l0 30 l-30 0 z"/></g>'
        "</svg>"
    )
    s_rel, _ = soft_recall(extract_v2(rel_equiv, "svg"), extract_v2(gt, "svg"))
    assert s_rel == pytest.approx(1.0)

    # 2. Equivalent <rect> instead of <path>
    rect_equiv = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<rect x="10" y="10" width="30" height="30" style="fill: rgb(255, 0, 0)"/>'
        "</svg>"
    )
    s_rect, _ = soft_recall(extract_v2(rect_equiv, "svg"), extract_v2(gt, "svg"))
    assert s_rect == pytest.approx(1.0)

    # 3. Equivalent <g transform="translate(10, 10)"> with origin-based path
    tx_equiv = (
        '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 100 100">'
        '<g transform="translate(10, 10)"><path d="M0 0 H30 V30 H0 Z" fill="#f00"/></g>'
        "</svg>"
    )
    s_tx, _ = soft_recall(extract_v2(tx_equiv, "svg"), extract_v2(gt, "svg"))
    assert s_tx == pytest.approx(1.0)


def test_html_negative_controls_catch_text_swap_and_role_change():
    gt = """<!DOCTYPE html><html><head><style>
      header { background-color: #112233; color: #FFFFFF; display: flex; }
      footer { background-color: #EEEEEE; color: #333333; }
    </style></head><body>
      <header><h1>Acme Dashboard</h1><nav><a href="#">Home</a></nav></header>
      <main><section><h2>Monthly Revenue</h2><p>Total sales grew 24% this quarter.</p><button>Download Report</button></section></main>
      <footer><p>Copyright 2026 Acme Corp</p></footer>
    </body></html>"""

    # Swapping header title with footer copyright (old v1 was completely blind: score=1.0!)
    swapped = """<!DOCTYPE html><html><head><style>
      header { background-color: #112233; color: #FFFFFF; display: flex; }
      footer { background-color: #EEEEEE; color: #333333; }
    </style></head><body>
      <header><h1>Copyright 2026 Acme Corp</h1><nav><a href="#">Home</a></nav></header>
      <main><section><h2>Monthly Revenue</h2><p>Total sales grew 24% this quarter.</p><button>Download Report</button></section></main>
      <footer><p>Acme Dashboard</p></footer>
    </body></html>"""

    v1_score, _ = soft_recall(extract_v1(swapped, "html"), extract_v1(gt, "html"))
    v2_score, v2_cats = soft_recall(extract_v2(swapped, "html"), extract_v2(gt, "html"))
    assert v1_score == pytest.approx(1.0), "Expected old v1 parser to be blind to header/footer swap"
    assert v2_score < 0.90 and v2_cats["geometry"] < 0.75, f"A_new must penalize text swap, got {v2_score} ({v2_cats})"


def test_html_positive_controls_invariant_to_equivalent_css_and_wrapper_refactoring():
    gt = """<!DOCTYPE html><html><head><style>
      header { background-color: #112233; color: #ffffff; display: flex; }
      .card { color: #333333; }
    </style></head><body>
      <header><h1>Acme Dashboard</h1><nav><a href="#">Home</a></nav></header>
      <main><div class="card"><h2>Monthly Revenue</h2><p>Total sales grew 24%.</p><button>Download</button></div></main>
      <footer><p>Copyright 2026</p></footer>
    </body></html>"""

    # Inline style equivalent + rgb() color + <section> instead of <div> + whitespace changes
    refactored = """<!DOCTYPE html><html><body>
      <header style="display:flex; background-color: rgb(17, 34, 51); color: #FFF;">
        <h1>  Acme   Dashboard </h1>
        <nav><a href="/home">Home</a></nav>
      </header>
      <main>
        <section style="color: #333;">
          <h2>Monthly Revenue</h2>
          <p>Total sales grew 24%.</p>
          <button type="button">Download</button>
        </section>
      </main>
      <footer><p>Copyright 2026</p></footer>
    </body></html>"""

    v2_score, v2_cats = soft_recall(extract_v2(refactored, "html"), extract_v2(gt, "html"))
    assert v2_score == pytest.approx(1.0), f"Equivalent refactor must score 1.0, got {v2_score} ({v2_cats})"
    f1_score, _ = soft_f1(extract_v2(refactored, "html"), extract_v2(gt, "html"))
    assert f1_score == pytest.approx(1.0)


def test_python_float_canonicalization_positive_control():
    gt = "import matplotlib.pyplot as plt\nplt.figure(figsize=(8.0, 6.0))\nplt.plot([1,2], color='#FF0000')\nplt.xlim(0.0, 10.0)\n"
    eq = "import matplotlib.pyplot as plt\nplt.figure(figsize=(8, 6))\nplt.plot([1,2], color='red')\nplt.xlim(0, 10)\n"
    score, _ = soft_recall(extract_v2(eq, "python"), extract_v2(gt, "python"))
    assert score == pytest.approx(1.0)
