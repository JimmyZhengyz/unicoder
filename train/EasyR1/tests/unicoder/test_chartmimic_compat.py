# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.adapters.chartmimic_compat import (  # noqa: E402
    matplotlib_sitecustomize_source,
    patch_color_prefix_source,
    patch_text_evaluator_source,
)


def test_matplotlib_private_api_patch_is_exact_and_compilable():
    source = "\n".join(
        [
            "def _makeline(): pass",
            "a = _makeline",
            "b = '_makeline'",
            "c = '_makeline'",
        ]
    )
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    patched = patch_color_prefix_source(source, expected_sha256=digest)
    assert patched.count("_make_line") == 4
    assert "_makeline" not in patched


def test_matplotlib_private_api_patch_rejects_drift():
    with pytest.raises(RuntimeError, match="sha256"):
        patch_color_prefix_source("unexpected source")


def test_text_coordinate_patch_is_exact_and_compilable():
    source = "drawed_texts.append( (x, y, x_rel, y_rel, s) )\n"
    digest = hashlib.sha256(source.encode("utf-8")).hexdigest()
    patched = patch_text_evaluator_source(source, expected_sha256=digest)
    assert "float(x)" in patched
    assert "float(x_rel)" in patched


def test_text_coordinate_patch_rejects_drift():
    with pytest.raises(RuntimeError, match="sha256"):
        patch_text_evaluator_source("unexpected source")


def test_legend_compatibility_alias_reads_public_new_name():
    namespace: dict[str, object] = {}
    exec(matplotlib_sitecustomize_source(), namespace)

    class Example:
        legend_handles = ["one", "two"]

    descriptor = namespace["Legend"].legendHandles
    assert descriptor.__get__(Example(), Example) == ["one", "two"]
