#!/usr/bin/env python3
# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Hash-gated compatibility helpers for the pinned ChartMimic evaluator."""

from __future__ import annotations

import hashlib
import shutil
import subprocess
from pathlib import Path
from typing import Any


SOURCE_REVISION = "92ba5b97b908c607f630c3ffbb5043de9de62b76"
COLOR_PREFIX_RELATIVE = Path("chart2code/utils/evaluator/color_evaluator_prefix.py")
COLOR_PREFIX_SHA256 = "c2b96e2674e628b066f0c227e105e70fd66d6f9164cc605c3effb36801f9f92c"
TEXT_EVALUATOR_RELATIVE = Path("chart2code/utils/evaluator/text_evaluator.py")
# Hash of the file in the clean pinned upstream checkout.  The vendored copy in
# this repository differs only in its obsolete __main__ example paths and is
# intentionally not accepted as the formal source artifact.
TEXT_EVALUATOR_SHA256 = "0e1558800d789004e87fc1b88441e570d60532c260d56f6926de3c6b050ea9f9"
TEXT_COORDINATE_EXPRESSION = "drawed_texts.append( (x, y, x_rel, y_rel, s) )"
TEXT_COORDINATE_REPLACEMENT = (
    "drawed_texts.append( (float(x), float(y), float(x_rel), float(y_rel), s) )"
)


def patch_color_prefix_source(
    source: str,
    expected_sha256: str = COLOR_PREFIX_SHA256,
) -> str:
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(f"ChartMimic color prefix sha256={digest}; expected {expected_sha256}")
    if source.count("_makeline") != 4:
        raise RuntimeError("ChartMimic _makeline patch no longer applies exactly four times")
    patched = source.replace("_makeline", "_make_line")
    compile(patched, str(COLOR_PREFIX_RELATIVE), "exec")
    return patched


def patch_text_evaluator_source(
    source: str,
    expected_sha256: str = TEXT_EVALUATOR_SHA256,
) -> str:
    """Keep logged coordinates evaluable with NumPy 2 scalar reprs."""

    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    if digest != expected_sha256:
        raise RuntimeError(f"ChartMimic text evaluator sha256={digest}; expected {expected_sha256}")
    if source.count(TEXT_COORDINATE_EXPRESSION) != 1:
        raise RuntimeError("ChartMimic text-coordinate patch no longer applies exactly once")
    patched = source.replace(TEXT_COORDINATE_EXPRESSION, TEXT_COORDINATE_REPLACEMENT)
    compile(patched, str(TEXT_EVALUATOR_RELATIVE), "exec")
    return patched


def matplotlib_sitecustomize_source() -> str:
    """Return the narrow public-name alias removed by newer Matplotlib."""

    return (
        "from matplotlib.legend import Legend\n"
        "if not hasattr(Legend, 'legendHandles'):\n"
        "    Legend.legendHandles = property(lambda self: self.legend_handles)\n"
    )


def stage_compatible_source(source_root: Path, destination: Path) -> dict[str, Any]:
    source_root = source_root.expanduser().resolve()
    process = subprocess.run(
        ["git", "-c", f"safe.directory={source_root}", "-C", str(source_root), "rev-parse", "HEAD"],
        capture_output=True,
        text=True,
        timeout=30,
    )
    if process.returncode:
        raise RuntimeError(f"Unable to read ChartMimic revision: {process.stderr.strip()[-1000:]}")
    revision = process.stdout.strip()
    if revision != SOURCE_REVISION:
        raise RuntimeError(f"ChartMimic source revision={revision!r}; expected {SOURCE_REVISION}")
    shutil.copytree(source_root, destination, ignore=shutil.ignore_patterns(".git"))
    prefix = destination / COLOR_PREFIX_RELATIVE
    prefix.write_text(patch_color_prefix_source(prefix.read_text(encoding="utf-8")), encoding="utf-8")
    text_evaluator = destination / TEXT_EVALUATOR_RELATIVE
    text_evaluator.write_text(
        patch_text_evaluator_source(text_evaluator.read_text(encoding="utf-8")),
        encoding="utf-8",
    )
    sitecustomize = destination / "sitecustomize.py"
    if sitecustomize.exists():
        raise RuntimeError("Pinned ChartMimic source unexpectedly contains sitecustomize.py")
    sitecustomize.write_text(matplotlib_sitecustomize_source(), encoding="utf-8")
    return {
        "source_revision": revision,
        "color_prefix_sha256": COLOR_PREFIX_SHA256,
        "text_evaluator_sha256": TEXT_EVALUATOR_SHA256,
        "runtime_patches": [
            "replace four Matplotlib _makeline references with _make_line in staged copy",
            "serialize logged text coordinates as builtin floats for NumPy 2 compatibility",
            "restore the removed Legend.legendHandles read alias in staged sitecustomize.py",
        ],
    }
