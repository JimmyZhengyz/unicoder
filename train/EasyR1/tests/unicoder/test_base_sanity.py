# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
REFERENCE = REPO_ROOT / "eval" / "research" / "base-sanity-reference.json"
COMPARATOR = REPO_ROOT / "eval" / "research" / "compare_base_sanity.py"


def load_comparator():
    spec = importlib.util.spec_from_file_location("compare_base_sanity", COMPARATOR)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def paper_matching_reports(reference):
    chart = reference["benchmarks"]["chartmimic_direct"]
    chart_low = chart["paper_reported"]["low_level"] / 100.0
    unisvg = reference["benchmarks"]["unisvg_isvgen"]
    svg_low = unisvg["paper_reported"]["low_level"] / 100.0
    svg_high = unisvg["paper_reported"]["high_level"] / 100.0
    design = reference["benchmarks"]["design2code"]
    screen = reference["benchmarks"]["screenbench"]
    return {
        "chartmimic_direct": {
            "benchmark": "chartmimic_direct",
            "count": chart["expected_count"],
            "execution_rate": chart["paper_reported"]["execution_rate"] / 100.0,
            "means": {key: chart_low for key in ("text", "color", "type", "layout")},
        },
        "unisvg_isvgen": {
            "benchmark": "unisvg_isvgen",
            "count": unisvg["expected_count"],
            "means": {
                "ssim": svg_low,
                "lpips": 1.0 - svg_low,
                "clip_score": svg_high,
                "score": unisvg["paper_reported"]["score"] / 100.0,
            },
        },
        "design2code": {
            "benchmark": "design2code",
            "count": design["expected_count"],
            "means": design["paper_reported"].copy(),
        },
        "screenbench": {
            "benchmark": "screenbench",
            "count": screen["expected_count"],
            "means": screen["paper_reported"].copy(),
        },
    }


def test_base_sanity_reference_freezes_conflicts_and_citation_only_metrics():
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    assert reference["source"]["arxiv_id"] == "2606.31732v1"
    assert reference["policy"]["paper_decoding_statement"]["max_tokens"] == 4096
    assert reference["policy"]["recoverable_release_decoding"]["unisvg_isvgen"]["max_tokens"] == 8192
    assert reference["benchmarks"]["chartmimic_direct"]["roles"]["high_level"] == "citation_only"
    assert set(reference["benchmarks"]["screenbench"]["roles"].values()) == {"citation_only"}


def test_exact_paper_anchor_passes_and_large_design_delta_fails():
    comparator = load_comparator()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    reports = paper_matching_reports(reference)
    assert comparator.compare(reference, reports)["gate_passed"]
    reports["design2code"]["means"]["position"] += 0.021
    assert not comparator.compare(reference, reports)["gate_passed"]


def test_screenbench_citation_delta_does_not_select_or_fail_profile():
    comparator = load_comparator()
    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    reports = paper_matching_reports(reference)
    reports["screenbench"]["means"] = {key: 0.0 for key in reports["screenbench"]["means"]}
    result = comparator.compare(reference, reports)
    assert result["gate_passed"]
    screen = [item for item in result["comparisons"] if item["benchmark"] == "screenbench"]
    assert screen and all(item["role"] == "citation_only" for item in screen)
