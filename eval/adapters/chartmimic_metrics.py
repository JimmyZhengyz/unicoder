#!/usr/bin/env python3
# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Run pinned deterministic ChartMimic metrics on prepared prediction code."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from typing import Any, Callable

try:
    from .chartmimic_compat import SOURCE_REVISION, stage_compatible_source
except ImportError:  # direct script execution adds this directory, not the repository root
    from chartmimic_compat import SOURCE_REVISION, stage_compatible_source


METRIC_NAMES = ("text", "color", "type", "layout")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def configure_environment(project: Path) -> dict[str, str]:
    # Preserve venv symlink (do not .resolve() into /usr/bin)
    python_dir = str(Path(os.path.abspath(sys.executable)).parent)
    os.environ["PATH"] = python_dir + os.pathsep + os.environ.get("PATH", "")
    os.environ["PROJECT_PATH"] = str(project)
    os.environ["MPLBACKEND"] = "Agg"
    os.environ["MPLCONFIGDIR"] = str(project / ".matplotlib")
    os.environ["PYTHONHASHSEED"] = "0"
    os.environ["PYTHONPATH"] = str(project) + os.pathsep + os.environ.get("PYTHONPATH", "")
    sys.path.insert(0, str(project))
    return {
        "python": sys.executable,
        "matplotlib_backend": "Agg",
        "staged_sitecustomize": True,
    }


def load_evaluator_factories(selected: tuple[str, ...]) -> dict[str, Callable[[], Any]]:
    if not selected:
        return {}
    from chart2code.utils.evaluator.chart_type_evaluator import ChartTypeEvaluator
    from chart2code.utils.evaluator.color_evaluator import ColorEvaluator
    from chart2code.utils.evaluator.layout_evaluator import LayoutEvaluator
    from chart2code.utils.evaluator.text_evaluator import TextEvaluator

    factories = {
        "text": lambda: TextEvaluator(use_position=False, use_axs=False),
        "color": ColorEvaluator,
        "type": ChartTypeEvaluator,
        "layout": LayoutEvaluator,
    }
    return {name: factories[name] for name in selected}


def run_execution(code: Path, work: Path, timeout: int) -> dict[str, Any]:
    output = work / "render.pdf"
    wrapper = work / "render.py"
    wrapper.write_text(
        "import runpy\n"
        "import matplotlib\n"
        "matplotlib.use('Agg')\n"
        "import matplotlib.pyplot as plt\n"
        f"runpy.run_path({str(code)!r}, run_name='__main__')\n"
        f"plt.savefig({str(output)!r}, bbox_inches='tight')\n",
        encoding="utf-8",
    )
    environment = {
        "PATH": os.environ["PATH"],
        "MPLBACKEND": "Agg",
        "MPLCONFIGDIR": str(work / ".matplotlib"),
        "PYTHONHASHSEED": "0",
        "PYTHONPATH": os.environ["PYTHONPATH"],
    }
    process = subprocess.run(
        [sys.executable, str(wrapper)],
        cwd=work,
        env=environment,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return {
        "success": process.returncode == 0 and output.is_file() and output.stat().st_size > 0,
        "returncode": process.returncode,
        "pdf_bytes": output.stat().st_size if output.is_file() else 0,
        "stdout_tail": process.stdout[-1000:],
        "stderr_tail": process.stderr[-2000:],
    }


def evaluate_record(
    record: dict[str, Any],
    data_root: Path,
    prediction_root: Path,
    project: Path,
    evaluator_factories: dict[str, Callable[[], Any]],
    timeout: int,
) -> dict[str, Any]:
    prediction = prediction_root / record["prediction"]
    reference = data_root / record["ground_truth"]
    if not prediction.is_file() or not reference.is_file():
        raise FileNotFoundError(f"prediction={prediction} reference={reference}")
    sample_name = record["sample_id"].replace(":", "_").replace("/", "_")
    work = project / "evaluation" / sample_name
    generated_dir = work / "generated"
    reference_dir = work / "reference"
    execution_dir = work / "execution"
    generated_dir.mkdir(parents=True)
    reference_dir.mkdir(parents=True)
    execution_dir.mkdir(parents=True)
    basename = reference.name
    staged_prediction = generated_dir / basename
    staged_reference = reference_dir / basename
    shutil.copy2(prediction, staged_prediction)
    shutil.copy2(reference, staged_reference)

    try:
        execution = run_execution(staged_prediction, execution_dir, timeout)
    except subprocess.TimeoutExpired as error:
        execution = {
            "success": False,
            "returncode": None,
            "pdf_bytes": 0,
            "stdout_tail": (error.stdout or "")[-1000:] if isinstance(error.stdout, str) else "",
            "stderr_tail": "execution timed out",
        }

    metric_names = tuple(evaluator_factories)
    metrics = {name: 0.0 for name in metric_names}
    errors: dict[str, str] = {}
    if execution["success"]:
        for name, factory in evaluator_factories.items():
            redundant_pdf = project / Path(basename).with_suffix(".pdf")
            redundant_pdf.unlink(missing_ok=True)
            try:
                evaluator = factory()
                evaluator(str(staged_prediction), str(staged_reference))
                metrics[name] = float(evaluator.metrics["f1"])
            except Exception as error:  # native metrics are reported per sample instead of aborting the run
                errors[name] = f"{type(error).__name__}: {error}"
            finally:
                redundant_pdf.unlink(missing_ok=True)
    else:
        errors = {name: "skipped_after_execution_failure" for name in metric_names}
    return {
        "sample_id": record["sample_id"],
        "execution": execution,
        "metrics": metrics,
        "metric_errors": errors,
    }


def aggregate_results(
    results: list[dict[str, Any]], metric_names: tuple[str, ...] = METRIC_NAMES
) -> dict[str, Any]:
    count = len(results)
    return {
        "count": count,
        "execution_rate": (
            sum(bool(result["execution"]["success"]) for result in results) / count if count else 0.0
        ),
        "means": {
            name: sum(result["metrics"][name] for result in results) / count if count else 0.0
            for name in metric_names
        },
        "metric_error_counts": {
            name: sum(name in result["metric_errors"] for result in results) for name in metric_names
        },
    }


def merge_shard_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge complete modulo shards and recompute every aggregate from records."""

    if not reports:
        raise ValueError("No ChartMimic metric shard reports were provided")
    first = reports[0]
    shard_count = first.get("shard", {}).get("num_shards")
    expected_count = first.get("shard", {}).get("total_record_count")
    if not isinstance(shard_count, int) or shard_count <= 0:
        raise RuntimeError("Metric report is missing a valid shard.num_shards")
    if not isinstance(expected_count, int) or expected_count < 0:
        raise RuntimeError("Metric report is missing a valid shard.total_record_count")
    if len(reports) != shard_count:
        raise RuntimeError(f"Expected {shard_count} shard reports, received {len(reports)}")

    compatibility_keys = (
        "schema_version",
        "benchmark",
        "source_revision",
        "source_identity",
        "high_level_external_judge",
        "judge_policy",
        "metrics",
        "prediction_manifest",
        "evaluation_identity",
    )
    indices: set[int] = set()
    sample_ids: set[str] = set()
    results: list[dict[str, Any]] = []
    for report in reports:
        for key in compatibility_keys:
            if report.get(key) != first.get(key):
                raise RuntimeError(f"Metric shard reports disagree on {key}")
        shard = report.get("shard", {})
        if shard.get("strategy") != "record_index_modulo":
            raise RuntimeError(f"Unexpected metric shard strategy: {shard.get('strategy')!r}")
        if shard.get("num_shards") != shard_count:
            raise RuntimeError("Metric shard reports disagree on num_shards")
        if shard.get("total_record_count") != expected_count:
            raise RuntimeError("Metric shard reports disagree on total_record_count")
        index = shard.get("index")
        if not isinstance(index, int) or index < 0 or index >= shard_count or index in indices:
            raise RuntimeError(f"Invalid or duplicate metric shard index: {index!r}")
        indices.add(index)
        if report.get("count") != len(report.get("results", [])):
            raise RuntimeError(f"Metric shard {index} count does not match its results")
        for result in report["results"]:
            record_index = result.get("record_index")
            if not isinstance(record_index, int) or record_index % shard_count != index:
                raise RuntimeError(
                    f"Result {result.get('sample_id')!r} does not belong to metric shard {index}"
                )
            sample_id = result.get("sample_id")
            if not isinstance(sample_id, str) or sample_id in sample_ids:
                raise RuntimeError(f"Invalid or duplicate metric sample_id: {sample_id!r}")
            sample_ids.add(sample_id)
            results.append(result)

    if indices != set(range(shard_count)):
        raise RuntimeError(f"Metric shard indices are incomplete: {sorted(indices)}")
    if len(results) != expected_count:
        raise RuntimeError(f"Expected {expected_count} metric results, received {len(results)}")
    results.sort(key=lambda result: result["record_index"])
    if [result["record_index"] for result in results] != list(range(expected_count)):
        raise RuntimeError("Metric shard reports do not cover every record index exactly once")

    merged = {key: first[key] for key in compatibility_keys}
    merged.update(
        {
            "environment": {
                "merged_from_shards": [
                    {
                        "index": report["shard"]["index"],
                        "environment": report.get("environment", {}),
                    }
                    for report in sorted(reports, key=lambda report: report["shard"]["index"])
                ]
            },
            "shard": {
                "strategy": "merged_record_index_modulo",
                "num_shards": shard_count,
                "total_record_count": expected_count,
            },
            "results": results,
        }
    )
    merged.update(aggregate_results(results, tuple(first["metrics"])))
    return merged


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=os.environ.get("CHARTMIMIC_SOURCE_ROOT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--metric", action="append", choices=METRIC_NAMES)
    parser.add_argument("--execution-only", action="store_true")
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.source_root is None:
        raise ValueError("CHARTMIMIC_SOURCE_ROOT must be set")
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    if args.execution_only and args.metric:
        raise ValueError("--execution-only cannot be combined with --metric")
    selected_metrics = () if args.execution_only else tuple(args.metric or METRIC_NAMES)
    manifest = json.loads((args.prediction_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("benchmark") != "chartmimic_direct":
        raise RuntimeError(f"Prediction benchmark={manifest.get('benchmark')!r}")
    if manifest.get("missing") and not args.allow_partial:
        raise RuntimeError(f"Prediction manifest is incomplete: {len(manifest['missing'])} missing")
    records = json.loads((args.prediction_dir / "predictions.json").read_text(encoding="utf-8"))
    if args.num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {args.num_shards}")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"shard_index must be in [0, {args.num_shards}), got {args.shard_index}"
        )
    indexed_records = [
        (record_index, record)
        for record_index, record in enumerate(records)
        if record_index % args.num_shards == args.shard_index
    ]

    with tempfile.TemporaryDirectory(prefix="qwen3vl-chartmimic-metrics-") as directory:
        project = Path(directory) / "ChartMimic"
        source_identity = stage_compatible_source(args.source_root, project)
        environment = configure_environment(project)
        previous_cwd = Path.cwd()
        os.chdir(project)
        try:
            factories = load_evaluator_factories(selected_metrics)
            results = []
            for record_index, record in indexed_records:
                result = evaluate_record(
                    record,
                    args.data_root,
                    args.prediction_dir,
                    project,
                    factories,
                    args.timeout,
                )
                result["record_index"] = record_index
                results.append(result)
        finally:
            os.chdir(previous_cwd)
    aggregate = aggregate_results(results, selected_metrics)
    adapter_dir = Path(__file__).resolve().parent
    report = {
        "schema_version": 1,
        "benchmark": "chartmimic_direct",
        "source_revision": SOURCE_REVISION,
        "source_identity": source_identity,
        "environment": environment,
        "high_level_external_judge": None,
        "judge_policy": "legacy citation-only; missing or failed judge is N/A, never zero",
        "metrics": list(selected_metrics),
        "prediction_manifest": manifest,
        "evaluation_identity": {
            "git_sha": os.environ.get("UNICODER_EVALUATION_SHA"),
            "chartmimic_metrics_sha256": sha256_file(Path(__file__).resolve()),
            "chartmimic_compat_sha256": sha256_file(adapter_dir / "chartmimic_compat.py"),
        },
        "shard": {
            "strategy": "record_index_modulo",
            "index": args.shard_index,
            "num_shards": args.num_shards,
            "total_record_count": len(records),
        },
        **aggregate,
        "results": results,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("benchmark", "count", "execution_rate", "means", "metric_error_counts")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
