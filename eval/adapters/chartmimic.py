#!/usr/bin/env python3
# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Convert ChartMimic JSONL model responses into evaluator-ready Python files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


PYTHON_FENCE = re.compile(r"```(?:python|py)?\s*(.*?)```", re.IGNORECASE | re.DOTALL)
CODE_PROFILES = ("recoverable_release_wrapper", "raw")


def normalize_python_response(response: str) -> str:
    match = PYTHON_FENCE.search(response)
    code = (match.group(1) if match else response).strip()
    return code + "\n" if code else ""


def wrap_recoverable_release_code(code: str, output_pdf: str) -> str:
    """Apply the released ChartMimic wrapper used by the historical pipeline.

    The release removed model-provided save/show calls, caught generation-code
    exceptions, and emitted one PDF from the surviving figure.  Reproducing
    that behavior is necessary because the native metrics instrument PDF
    rendering inside the submitted code rather than the external sanity
    renderer used by :mod:`chartmimic_metrics`.
    """

    code = re.sub(r"plt\.savefig\(.*\n*", "", code, flags=re.DOTALL)
    code = re.sub(r"plt\.show\(.*\n*", "", code, flags=re.DOTALL)
    indented = code.strip().replace("\n", "\n    ")
    return (
        f"try:\n    {indented}\n"
        "except Exception as e:\n"
        "    pass\n"
        f"plt.savefig({output_pdf!r})\n"
    )


def load_examples(data_root: Path) -> dict[str, dict[str, Any]]:
    examples: dict[str, dict[str, Any]] = {}
    with (data_root / "examples.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if record.get("benchmark") != "chartmimic_direct":
                raise ValueError(f"examples.jsonl:{line_number} has invalid benchmark")
            sample_id = record["sample_id"]
            if sample_id in examples:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            examples[sample_id] = record
    return examples


def safe_name(sample_id: str) -> str:
    return re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._")


def convert_predictions(
    data_root: Path,
    predictions: Path,
    output_dir: Path,
    code_profile: str = "recoverable_release_wrapper",
) -> dict[str, Any]:
    if code_profile not in CODE_PROFILES:
        raise ValueError(f"Unsupported ChartMimic code profile: {code_profile!r}")
    examples = load_examples(data_root)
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
            output_name = safe_name(sample_id) + ".py"
            example = examples[sample_id]
            code = normalize_python_response(prediction.get("response", ""))
            if code_profile == "recoverable_release_wrapper":
                output_pdf = Path(example["ground_truth"]).with_suffix(".pdf").name
                code = wrap_recoverable_release_code(code, output_pdf)
            (output_dir / output_name).write_text(
                code, encoding="utf-8"
            )
            records.append(
                {
                    "sample_id": sample_id,
                    "prediction": output_name,
                    "image": example["image"],
                    "ground_truth": example["ground_truth"],
                }
            )
    missing = sorted(examples.keys() - seen)
    manifest = {
        "benchmark": "chartmimic_direct",
        "prediction_count": len(records),
        "expected_count": len(examples),
        "missing": missing,
        "code_profile": code_profile,
    }
    (output_dir / "predictions.json").write_text(
        json.dumps(records, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    (output_dir / "manifest.json").write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return manifest


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument(
        "--code-profile",
        choices=CODE_PROFILES,
        default="recoverable_release_wrapper",
    )
    args = parser.parse_args()
    manifest = convert_predictions(
        args.data_root,
        args.predictions,
        args.output_dir,
        code_profile=args.code_profile,
    )
    print(json.dumps(manifest, indent=2))
    return 0 if not manifest["missing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
