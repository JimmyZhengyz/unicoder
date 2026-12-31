# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import json
import sys
from pathlib import Path


REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))

from eval.adapters.unisvg import BLANK_SVG, convert_predictions, normalize_svg_response  # noqa: E402
from eval.research.unisvg_identity_smoke import prepare as prepare_identity  # noqa: E402


def test_svg_normalization_is_compatible_and_fail_closed():
    complete, status = normalize_svg_response("before <svg><rect/></svg> after")
    assert complete == "<svg><rect/></svg>\n"
    assert status == "complete"
    repaired, status = normalize_svg_response("```svg\n<svg><g><rect/>")
    assert repaired.endswith("</g></svg>\n")
    assert status == "repaired"
    blank, status = normalize_svg_response("not SVG")
    assert blank == BLANK_SVG
    assert status == "blank_fallback"


def test_unisvg_prediction_conversion(tmp_path):
    data = tmp_path / "data"
    output = tmp_path / "output"
    data.mkdir()
    (data / "examples.jsonl").write_text(
        json.dumps(
            {
                "benchmark": "unisvg_isvgen",
                "sample_id": "unisvg_isvgen:one",
                "image": "prepared/one.png",
                "metadata": {"source_image_path": "one.png"},
            }
        )
        + "\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "predictions.jsonl"
    predictions.write_text(
        json.dumps({"sample_id": "unisvg_isvgen:one", "response": "<svg><circle/></svg>"}) + "\n",
        encoding="utf-8",
    )
    manifest = convert_predictions(data, predictions, output)
    assert manifest["missing"] == []
    assert manifest["extraction_counts"] == {"complete": 1, "repaired": 0, "blank_fallback": 0}
    record = json.loads((output / "predictions.json").read_text(encoding="utf-8"))[0]
    assert (output / record["prediction"]).read_text(encoding="utf-8") == "<svg><circle/></svg>\n"


def test_identity_control_embeds_the_reference_png(tmp_path):
    data = tmp_path / "data"
    image = data / "prepared" / "one.png"
    image.parent.mkdir(parents=True)
    from PIL import Image

    Image.new("RGB", (2, 3), "red").save(image)
    (data / "examples.jsonl").write_text(
        json.dumps({"sample_id": "unisvg_isvgen:one", "image": "prepared/one.png"}) + "\n",
        encoding="utf-8",
    )
    predictions = tmp_path / "identity.jsonl"
    report = prepare_identity(data, predictions)
    record = json.loads(predictions.read_text(encoding="utf-8"))
    assert report["size"] == "2x3"
    assert record["sample_id"] == "unisvg_isvgen:one"
    assert "data:image/png;base64," in record["response"]
