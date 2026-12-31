#!/usr/bin/env python3
# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Convert UniSVG JSONL model responses into normalized ISVGEN SVG files."""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


COMPLETE_SVG = re.compile(r"<svg\b[^>]*>.*?</svg\s*>", re.IGNORECASE | re.DOTALL)
OPEN_SVG = re.compile(r"<svg\b[^>]*>.*", re.IGNORECASE | re.DOTALL)
BLANK_SVG = '<svg xmlns="http://www.w3.org/2000/svg" width="336" height="336"></svg>\n'


def repair_svg(svg: str) -> str:
    svg = re.sub(r"<[^>]*$", "", svg)
    open_tags = [
        match.group(1)
        for match in re.finditer(r"<([a-zA-Z]+)[^>]*>", svg)
        if not match.group(0).rstrip().endswith("/>")
    ]
    close_tags = re.findall(r"</([a-zA-Z]+)>", svg)
    stack = []
    for tag in open_tags:
        if tag not in close_tags:
            stack.append(tag)
        else:
            close_tags.remove(tag)
    while stack:
        svg += f"</{stack.pop()}>"
    if not svg.strip().lower().endswith("</svg>"):
        svg += "</svg>"
    return svg.strip() + "\n"


def normalize_svg_response(response: str) -> tuple[str, str]:
    complete = COMPLETE_SVG.search(response)
    if complete:
        return complete.group(0).strip() + "\n", "complete"
    opened = OPEN_SVG.search(response)
    if opened:
        return repair_svg(opened.group(0)), "repaired"
    return BLANK_SVG, "blank_fallback"


def safe_name(sample_id: str) -> str:
    name = re.sub(r"[^A-Za-z0-9._-]+", "_", sample_id).strip("._")
    if not name:
        raise ValueError(f"Unsafe empty sample name: {sample_id!r}")
    return name


def load_examples(data_root: Path) -> dict[str, dict[str, Any]]:
    examples: dict[str, dict[str, Any]] = {}
    with (data_root / "examples.jsonl").open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            record = json.loads(line)
            if record.get("benchmark") != "unisvg_isvgen":
                raise ValueError(f"examples.jsonl:{line_number} has invalid benchmark")
            sample_id = record["sample_id"]
            if sample_id in examples:
                raise ValueError(f"duplicate sample_id: {sample_id}")
            examples[sample_id] = record
    return examples


def convert_predictions(data_root: Path, predictions: Path, output_dir: Path) -> dict[str, Any]:
    examples = load_examples(data_root)
    output_dir.mkdir(parents=True, exist_ok=True)
    records = []
    seen: set[str] = set()
    output_names: set[str] = set()
    with predictions.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            prediction = json.loads(line)
            sample_id = prediction.get("sample_id")
            if sample_id not in examples:
                raise ValueError(f"{predictions}:{line_number} has unknown sample_id={sample_id!r}")
            if sample_id in seen:
                raise ValueError(f"duplicate prediction for {sample_id}")
            seen.add(sample_id)
            output_name = safe_name(sample_id) + ".svg"
            if output_name in output_names:
                raise ValueError(f"sanitized filename collision: {output_name}")
            output_names.add(output_name)
            svg, extraction = normalize_svg_response(str(prediction.get("response", "")))
            (output_dir / output_name).write_text(svg, encoding="utf-8")
            example = examples[sample_id]
            records.append(
                {
                    "sample_id": sample_id,
                    "prediction": output_name,
                    "image": example["image"],
                    "source_image_path": example["metadata"]["source_image_path"],
                    "extraction": extraction,
                }
            )
    missing = sorted(examples.keys() - seen)
    manifest = {
        "benchmark": "unisvg_isvgen",
        "prediction_count": len(records),
        "expected_count": len(examples),
        "missing": missing,
        "extraction_counts": {
            name: sum(record["extraction"] == name for record in records)
            for name in ("complete", "repaired", "blank_fallback")
        },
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
    args = parser.parse_args()
    manifest = convert_predictions(args.data_root, args.predictions, args.output_dir)
    print(json.dumps(manifest, indent=2))
    return 0 if not manifest["missing"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
