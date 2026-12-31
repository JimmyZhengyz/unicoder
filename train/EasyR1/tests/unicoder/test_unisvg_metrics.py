# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import json
import subprocess
import sys
from pathlib import Path

from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.adapters.unisvg_metrics import (  # noqa: E402
    aggregate_results,
    merge_shard_reports,
    native_image_metrics,
    probe_cairosvg_runtime,
)


def test_identical_image_exposes_legacy_psnr_policy():
    image = Image.new("RGB", (336, 336), "white")
    metrics = native_image_metrics(image, image)
    assert metrics["ssim"] == 1.0
    assert metrics["psnr"] == 0.0
    assert metrics["psnr_float"] == 100.0


def test_unisvg_aggregate_counts_fail_closed_records():
    results = [
        {
            "render": {"success": True},
            "extraction": "complete",
            "metrics": {"ssim": 1.0, "psnr": 0.0, "psnr_float": 100.0, "lpips": 0.0, "clip_score": 1.0, "score": 1.0},
            "metric_error": None,
        },
        {
            "render": {"success": False},
            "extraction": "blank_fallback",
            "metrics": {"ssim": 0.0, "psnr": 0.0, "psnr_float": 0.0, "lpips": 1.0, "clip_score": 0.0, "score": 0.0},
            "metric_error": "skipped_after_render_failure",
        },
    ]
    report = aggregate_results(results)
    assert report["execution_rate"] == 0.5
    assert report["valid_svg_rate"] == 0.5
    assert report["means"]["score"] == 0.5
    assert report["metric_error_count"] == 1


def test_cairosvg_runtime_probe_records_versions(monkeypatch, tmp_path):
    python = tmp_path / "python"
    python.write_text("placeholder", encoding="utf-8")
    native_runtime = tmp_path / "native"
    library_dir = native_runtime / "lib"
    library_dir.mkdir(parents=True)
    for name in ("libcairo.so.2", "libpango-1.0.so.0"):
        (library_dir / name).write_text("placeholder", encoding="utf-8")
    payload = {"python": "3.11.15", "cairosvg": "2.9.0", "cairocffi": "1.7.1", "libcairo": "1.18.4"}

    def fake_run(command, **kwargs):
        assert command[0] == str(python)
        assert kwargs["timeout"] == 17
        assert kwargs["env"]["LD_LIBRARY_PATH"].split(":", 1)[0] == str(library_dir)
        return subprocess.CompletedProcess(command, 0, json.dumps(payload) + "\n", "")

    monkeypatch.setattr(subprocess, "run", fake_run)
    assert probe_cairosvg_runtime(python, native_runtime, 17) == {
        "executable": str(python),
        "native_runtime": str(native_runtime),
        **payload,
    }


def _svg_result(record_index, sample_id, value, success=True):
    return {
        "record_index": record_index,
        "sample_id": sample_id,
        "extraction": "complete" if success else "blank_fallback",
        "render": {"success": success},
        "metrics": {
            "ssim": value,
            "psnr": value,
            "psnr_float": value,
            "lpips": value,
            "clip_score": value,
            "score": value,
        },
        "metric_error": None if success else "failed",
    }


def _svg_shard(index, results, num_shards=2, total_record_count=4):
    return {
        "schema_version": 1,
        "benchmark": "unisvg_isvgen",
        "source": {"revision": "fixed"},
        "cairosvg_runtime": {"libcairo": "fixed"},
        "metric_policy": {"score": "fixed"},
        "shard": {
            "strategy": "record_index_modulo",
            "index": index,
            "num_shards": num_shards,
            "total_record_count": total_record_count,
        },
        "count": len(results),
        "results": results,
    }


def test_unisvg_metric_shards_merge_exactly_and_restore_order():
    shard_0 = _svg_shard(
        0,
        [_svg_result(0, "svg:0", 0.0), _svg_result(2, "svg:2", 0.5, False)],
    )
    shard_1 = _svg_shard(
        1,
        [_svg_result(1, "svg:1", 0.25), _svg_result(3, "svg:3", 0.75)],
    )
    merged = merge_shard_reports([shard_1, shard_0])
    assert merged["count"] == 4
    assert merged["execution_rate"] == 0.75
    assert merged["valid_svg_rate"] == 0.75
    assert merged["means"]["score"] == 0.375
    assert merged["metric_error_count"] == 1
    assert [result["sample_id"] for result in merged["results"]] == [
        "svg:0",
        "svg:1",
        "svg:2",
        "svg:3",
    ]


def test_unisvg_metric_shard_merge_rejects_missing_results():
    shard_0 = _svg_shard(0, [_svg_result(0, "svg:0", 0.0)])
    shard_1 = _svg_shard(1, [_svg_result(1, "svg:1", 0.25)])
    try:
        merge_shard_reports([shard_0, shard_1])
    except RuntimeError as error:
        assert "Expected 4 metric results" in str(error)
    else:
        raise AssertionError("Incomplete UniSVG shards must not merge")
