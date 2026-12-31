# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import importlib.util
import json
import sys
import zipfile
from pathlib import Path

import pytest


REPO_ROOT = Path(__file__).resolve().parents[4]
PREPARER = REPO_ROOT / "eval" / "research" / "prepare_benchmarks.py"
WEBPAGE = REPO_ROOT / "eval" / "adapters" / "_webpage.py"


def load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    assert spec.loader is not None
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def test_archive_paths_reject_traversal():
    module = load_module("prepare_benchmarks", PREPARER)
    assert module.safe_relative_path("images/a.png") == Path("images/a.png")
    with pytest.raises(ValueError, match="unsafe archive member"):
        module.safe_relative_path("../outside.png")
    with pytest.raises(ValueError, match="unsafe archive member"):
        module.safe_relative_path("/outside.png")


def test_screenbench_preparation_pairs_archives_and_writes_manifest(tmp_path):
    module = load_module("prepare_benchmarks_screen", PREPARER)
    (tmp_path / "README.md").write_text("fixture", encoding="utf-8")
    with zipfile.ZipFile(tmp_path / "HTML.zip", "w") as bundle:
        bundle.writestr("HTML/desktop/page-1.html", "<html>fixture</html>")
    with zipfile.ZipFile(tmp_path / "image.zip", "w") as bundle:
        bundle.writestr("image/desktop/page-1.png", b"not-a-real-png")

    registry = {
        "benchmarks": {
            "screenbench": {
                "dataset": "fixture/screenbench",
                "dataset_revision": "a" * 40,
                "source_revision": "b" * 40,
                "split": "fixture",
                "sample_count": 1,
                "required_files": ["README.md", "HTML.zip", "image.zip"],
                "domain": "webpage",
                "prompt": {"text": "prompt", "sha256": "unused"},
            }
        }
    }
    registry_path = tmp_path / "registry.json"
    registry_path.write_text(json.dumps(registry), encoding="utf-8")

    manifest = module.prepare("screenbench", tmp_path, registry_path)
    assert manifest["sample_count"] == 1
    record = json.loads((tmp_path / "examples.jsonl").read_text(encoding="utf-8"))
    assert record["sample_id"] == "screenbench:desktop/page-1"
    assert (tmp_path / record["image"]).is_file()
    assert (tmp_path / record["ground_truth"]).is_file()


def test_webpage_adapter_strips_markdown_fence_and_prose():
    module = load_module("webpage_adapter", WEBPAGE)
    response = "Here is the result:\n```html\n<!doctype html><html><body>ok</body></html>\n```"
    assert module.normalize_html_response(response) == "<!doctype html><html><body>ok</body></html>\n"


def test_design2code_ignores_unpaired_rick_placeholder(tmp_path):
    module = load_module("prepare_benchmarks_design", PREPARER)
    (tmp_path / "42.html").write_text("<html></html>", encoding="utf-8")
    (tmp_path / "42.png").write_bytes(b"fixture")
    (tmp_path / "rick.jpg").write_bytes(b"placeholder")
    benchmark = {
        "domain": "webpage",
        "split": "fixture",
        "prompt": {"text": "prompt", "sha256": "unused"},
    }
    records = module.prepare_design2code(tmp_path, tmp_path / "prepared", benchmark)
    assert [record["sample_id"] for record in records] == ["design2code:42"]
