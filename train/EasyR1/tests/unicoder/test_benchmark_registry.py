# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
REGISTRY = REPO_ROOT / "eval" / "research" / "benchmark-registry.json"
VALIDATOR = REPO_ROOT / "eval" / "research" / "validate_benchmarks.py"


def load_validator():
    spec = importlib.util.spec_from_file_location("validate_benchmarks", VALIDATOR)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    spec.loader.exec_module(module)
    return module


def test_registry_has_all_legacy_benchmarks_and_pinned_revisions():
    payload = json.loads(REGISTRY.read_text(encoding="utf-8"))
    assert payload["schema_version"] == 2
    reference = REPO_ROOT / payload["policy"]["base_sanity_reference"]
    assert json.loads(reference.read_text(encoding="utf-8"))["policy"]["no_posthoc_selection"]
    benchmarks = payload["benchmarks"]
    assert set(benchmarks) == {"chartmimic_direct", "unisvg_isvgen", "design2code", "screenbench"}
    assert "Screen-10K" in benchmarks["screenbench"]["aliases"]
    assert benchmarks["chartmimic_direct"]["split"] == "direct_1800"
    assert benchmarks["chartmimic_direct"]["sample_count"] == 1800
    assert "high_level_external_judge" not in benchmarks["chartmimic_direct"]["metrics"]
    assert benchmarks["chartmimic_direct"]["legacy_metrics"] == ["high_level_external_judge"]
    assert benchmarks["chartmimic_direct"]["adapter"] == "eval/adapters/chartmimic.py"
    assert benchmarks["chartmimic_direct"]["metrics_adapter"] == "eval/adapters/chartmimic_metrics.py"
    assert benchmarks["chartmimic_direct"]["status"] == "base_sanity_pending"
    assert benchmarks["chartmimic_direct"]["metrics_runtime"]["status"] == "base_sanity_pending"
    judge_policy = REPO_ROOT / benchmarks["chartmimic_direct"]["judge_policy"]
    assert json.loads(judge_policy.read_text(encoding="utf-8"))["status"] == "frozen_before_base_sanity"
    assert benchmarks["design2code"]["sample_count"] == 484
    assert benchmarks["unisvg_isvgen"]["adapter"] == "eval/adapters/unisvg.py"
    assert benchmarks["unisvg_isvgen"]["metrics_adapter"] == "eval/adapters/unisvg_metrics.py"
    assert "psnr_float" in benchmarks["unisvg_isvgen"]["metrics"]
    assert benchmarks["unisvg_isvgen"]["legacy_metrics"] == ["psnr"]
    assert benchmarks["unisvg_isvgen"]["metrics_runtime"]["status"] == "base_sanity_pending"
    assert benchmarks["screenbench"]["sample_count"] == 1000
    for benchmark in benchmarks.values():
        assert len(benchmark["source_revision"]) == 40
        assert len(benchmark["dataset_revision"]) == 40
        assert len(benchmark["prompt"]["sha256"]) == 64


def test_nonformal_validation_reports_pending_without_failing(monkeypatch):
    for key in ("CHARTMIMIC_DATA_ROOT", "UNISVG_DATA_ROOT", "DESIGN2CODE_DATA_ROOT", "SCREENBENCH_DATA_ROOT"):
        monkeypatch.delenv(key, raising=False)
    report = load_validator().validate(REGISTRY, REPO_ROOT, formal=False)
    assert report["passed"]
    assert any(finding["severity"] == "pending" for finding in report["findings"])
