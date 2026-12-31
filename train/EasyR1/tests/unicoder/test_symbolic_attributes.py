# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

from examples.reward_function.symbolic_attributes import extract_deterministic_attributes, soft_recall


def test_python_attributes_include_text_color_geometry_and_structure():
    code = """
import matplotlib.pyplot as plt
plt.plot([1, 2], [3, 4], color='red', label='Revenue')
plt.title('Quarterly Growth')
plt.xlim(0, 5)
plt.legend()
"""
    attributes = extract_deterministic_attributes(code)
    assert "quarterly growth" in attributes["text"]
    assert "revenue" in attributes["text"]
    assert "#FF0000" in attributes["color"]
    assert "xlim:0,5" in attributes["geometry"]
    assert {"plot", "legend"}.issubset(attributes["structure"])


def test_svg_and_html_attributes_are_deterministic():
    svg = '<svg width="100"><rect width="20" fill="#0f0"/><text>Hello</text></svg>'
    svg_attributes = extract_deterministic_attributes(svg)
    assert "#00FF00" in svg_attributes["color"]
    assert "hello" in svg_attributes["text"]
    assert {"svg", "rect", "text"}.issubset(svg_attributes["structure"])

    html = '<html><body><div style="color: blue">Welcome</div></body></html>'
    html_attributes = extract_deterministic_attributes(html)
    assert "#0000FF" in html_attributes["color"]
    assert "welcome" in html_attributes["text"]
    assert "div" in html_attributes["structure"]


def test_soft_recall_averages_only_populated_ground_truth_categories():
    predicted = {"text": ["a"], "color": ["#FF0000"], "geometry": [], "structure": []}
    expected = {"text": ["a", "b"], "color": ["#FF0000"], "geometry": [], "structure": []}
    score, categories = soft_recall(predicted, expected)
    assert categories == {"text": 0.5, "color": 1.0}
    assert score == 0.75
