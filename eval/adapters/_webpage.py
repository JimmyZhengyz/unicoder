# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Shared conversion utilities for screenshot-to-HTML benchmark adapters."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


FENCE = re.compile(r"```(?:html)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)


def normalize_html_response(response: str) -> str:
    match = FENCE.search(response)
    html = match.group(1) if match else response
    html = html.strip()
    if not html:
        return ""
    lower = html.lower()
    starts = [index for marker in ("<!doctype", "<html") if (index := lower.find(marker)) >= 0]
    if starts:
        html = html[min(starts) :]
    return html.strip() + "\n"


def load_examples(data_root: Path, benchmark: str) -> dict[str, dict[str, Any]]:
    examples_path = data_root / "examples.jsonl"
    examples: dict[str, dict[str, Any]] = {}
    with examples_path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if record.get("benchmark") != benchmark:
                raise ValueError(f"{examples_path}:{line_number} has benchmark={record.get('benchmark')!r}")
            sample_id = record["sample_id"]
            if sample_id in examples:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            examples[sample_id] = record
    return examples


def convert_predictions(data_root: Path, predictions: Path, output_dir: Path, benchmark: str) -> dict[str, Any]:
    examples = load_examples(data_root, benchmark)
    output_dir.mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    records: list[dict[str, Any]] = []
    with predictions.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            prediction = json.loads(line)
            sample_id = prediction.get("sample_id")
            if sample_id not in examples:
                raise ValueError(f"{predictions}:{line_number} has unknown sample_id={sample_id!r}")
            if sample_id in seen:
                raise ValueError(f"duplicate prediction for {sample_id}")
            seen.add(sample_id)
            output_name = hashlib_safe_name(sample_id) + ".html"
            html_path = output_dir / output_name
            html_path.write_text(normalize_html_response(prediction.get("response", "")), encoding="utf-8")
            example = examples[sample_id]
            records.append(
                {
                    "sample_id": sample_id,
                    "prediction": html_path.name,
                    "image": example["image"],
                    "ground_truth": example["ground_truth"],
                }
            )
    missing = sorted(examples.keys() - seen)
    manifest = {"benchmark": benchmark, "prediction_count": len(records), "expected_count": len(examples), "missing": missing}
    (output_dir / "predictions.json").write_text(json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    (output_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def hashlib_safe_name(sample_id: str) -> str:
    # Keep names human-readable while preventing a sample id from creating paths.
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._")


def main_for(benchmark: str) -> int:
    parser = argparse.ArgumentParser(description=f"Convert {benchmark} JSONL responses to evaluator-ready HTML files")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True, help="JSONL records with sample_id and response")
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    manifest = convert_predictions(args.data_root, args.predictions, args.output_dir, benchmark)
    print(json.dumps(manifest, indent=2))
    return 0 if not manifest["missing"] else 1
