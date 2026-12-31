# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import hashlib
import sys
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.research.check_evaluation_runtime import _verify_file  # noqa: E402


def test_metric_weight_verification_checks_size_and_sha(tmp_path):
    weight = tmp_path / "weight.bin"
    weight.write_bytes(b"pinned-weight")
    digest = hashlib.sha256(weight.read_bytes()).hexdigest()
    details = _verify_file(weight, weight.stat().st_size, digest)
    assert details["sha256"] == digest
    with pytest.raises(ValueError, match="bytes="):
        _verify_file(weight, weight.stat().st_size + 1, digest)
    with pytest.raises(ValueError, match="sha256="):
        _verify_file(weight, weight.stat().st_size, "0" * 64)
