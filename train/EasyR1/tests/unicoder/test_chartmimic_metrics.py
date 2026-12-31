# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.adapters.chartmimic import (  # noqa: E402
    convert_predictions,
    normalize_python_response,
    wrap_recoverable_release_code,
)
from eval.adapters.chartmimic_metrics import aggregate_results, merge_shard_reports  # noqa: E402


def test_chart_response_normalization_and_conversion(tmp_path):
    data_root = tmp_path / "data"
    output = tmp_path / "output"
    data_root.mkdir()
    (data_root / "examples.jsonl").write_text(
        json.dumps(
            {
                "benchmark": "chartmimic_direct",
                "sample_id": "chartmimic_direct:line_1",
                "image": "prepared/line_1.png",
                "ground_truth": "prepared/line_1.py",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps(
            {
                "sample_id": "chartmimic_direct:line_1",
                "response": (
                    "Here is the code:\n```python\nimport matplotlib.pyplot as plt\n"
                    "plt.plot([1])\nplt.savefig('model.png')\nplt.show()\n```"
                ),
            }
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = convert_predictions(data_root, predictions, output)
    assert manifest["missing"] == []
    assert manifest["code_profile"] == "recoverable_release_wrapper"
    record = json.loads((output / "predictions.json").read_text(encoding="utf-8"))[0]
    assert (output / record["prediction"]).read_text(encoding="utf-8") == (
        "try:\n"
        "    import matplotlib.pyplot as plt\n"
        "    plt.plot([1])\n"
        "except Exception as e:\n"
        "    pass\n"
        "plt.savefig('line_1.pdf')\n"
    )
    assert normalize_python_response("") == ""


def test_recoverable_wrapper_matches_released_save_and_exception_policy():
    wrapped = wrap_recoverable_release_code(
        "import matplotlib.pyplot as plt\nplt.plot([1])\nplt.show()\n",
        "sample.pdf",
    )
    assert "plt.show" not in wrapped
    assert "except Exception as e:" in wrapped
    assert wrapped.endswith("plt.savefig('sample.pdf')\n")


def test_raw_chart_profile_remains_available_as_diagnostic(tmp_path):
    data_root = tmp_path / "data"
    output = tmp_path / "output"
    data_root.mkdir()
    (data_root / "examples.jsonl").write_text(
        json.dumps(
            {
                "benchmark": "chartmimic_direct",
                "sample_id": "chartmimic_direct:line_1",
                "image": "prepared/line_1.png",
                "ground_truth": "prepared/line_1.py",
            }
        )
        + "\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps(
            {"sample_id": "chartmimic_direct:line_1", "response": "print('raw')"}
        )
        + "\n",
        encoding="utf-8",
    )
    manifest = convert_predictions(data_root, predictions, output, code_profile="raw")
    assert manifest["code_profile"] == "raw"
    assert (output / "chartmimic_direct_line_1.py").read_text(encoding="utf-8") == "print('raw')\n"


def test_chart_aggregate_counts_execution_and_metric_errors():
    results = [
        {
            "execution": {"success": True},
            "metrics": {"text": 1.0, "color": 0.8, "type": 1.0, "layout": 1.0},
            "metric_errors": {},
        },
        {
            "execution": {"success": False},
            "metrics": {"text": 0.0, "color": 0.0, "type": 0.0, "layout": 0.0},
            "metric_errors": {
                "text": "skipped_after_execution_failure",
                "color": "skipped_after_execution_failure",
                "type": "skipped_after_execution_failure",
                "layout": "skipped_after_execution_failure",
            },
        },
    ]
    report = aggregate_results(results)
    assert report["execution_rate"] == 0.5
    assert report["means"]["color"] == 0.4
    assert report["metric_error_counts"] == {"text": 1, "color": 1, "type": 1, "layout": 1}


def _chart_result(record_index, sample_id, value, success=True):
    return {
        "record_index": record_index,
        "sample_id": sample_id,
        "execution": {"success": success},
        "metrics": {"text": value, "color": value, "type": value, "layout": value},
        "metric_errors": {} if success else {name: "failed" for name in ("text", "color", "type", "layout")},
    }


def _chart_shard(index, results, num_shards=2, total_record_count=4):
    return {
        "schema_version": 1,
        "benchmark": "chartmimic_direct",
        "source_revision": "revision",
        "source_identity": {"hash": "fixed"},
        "environment": {"worker": index},
        "high_level_external_judge": None,
        "judge_policy": "frozen",
        "metrics": ["text", "color", "type", "layout"],
        "prediction_manifest": {"code_profile": "recoverable_release_wrapper"},
        "evaluation_identity": {"git_sha": "fixed"},
        "shard": {
            "strategy": "record_index_modulo",
            "index": index,
            "num_shards": num_shards,
            "total_record_count": total_record_count,
        },
        "count": len(results),
        "results": results,
    }


def test_chart_metric_shards_merge_exactly_and_restore_order():
    shard_0 = _chart_shard(
        0,
        [_chart_result(0, "chart:0", 0.0), _chart_result(2, "chart:2", 0.5, False)],
    )
    shard_1 = _chart_shard(
        1,
        [_chart_result(1, "chart:1", 0.25), _chart_result(3, "chart:3", 0.75)],
    )
    merged = merge_shard_reports([shard_1, shard_0])
    assert merged["count"] == 4
    assert merged["execution_rate"] == 0.75
    assert merged["means"]["layout"] == 0.375
    assert merged["metric_error_counts"]["layout"] == 1
    assert [result["sample_id"] for result in merged["results"]] == [
        "chart:0",
        "chart:1",
        "chart:2",
        "chart:3",
    ]


def test_chart_metric_shard_merge_rejects_missing_results():
    shard_0 = _chart_shard(0, [_chart_result(0, "chart:0", 0.0)])
    shard_1 = _chart_shard(1, [_chart_result(1, "chart:1", 0.25)])
    try:
        merge_shard_reports([shard_0, shard_1])
    except RuntimeError as error:
        assert "Expected 4 metric results" in str(error)
    else:
        raise AssertionError("Incomplete ChartMimic shards must not merge")
