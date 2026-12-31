#!/usr/bin/env python3
# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Strictly merge deterministic UniSVG metric shards."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from unisvg_metrics import merge_shard_reports


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--inputs", type=Path, nargs="+", required=True)
    parser.add_argument("--output", type=Path, required=True)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    reports = [json.loads(path.read_text(encoding="utf-8")) for path in args.inputs]
    report = merge_shard_reports(reports)
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(
        json.dumps(
            {
                key: report[key]
                for key in (
                    "benchmark",
                    "count",
                    "execution_rate",
                    "valid_svg_rate",
                    "means",
                    "metric_error_count",
                )
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
