# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""End-to-end unit tests for run_downstream_val.py (P0-1 copy/safe_resolve, P0-2 quartile stratification, P0-3 provenance)."""

from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parents[4]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "train" / "EasyR1" / "scripts" / "unicoder" / "cloud"))

import run_downstream_val as rdv  # noqa: E402
from eval.adapters.unisvg import convert_predictions as convert_unisvg  # noqa: E402
from eval.adapters.unisvg_metrics import native_image_metrics, safe_resolve  # noqa: E402


def _make_fake_svg_suite(suite_dir: Path, n: int = 100) -> Path:
    cat_dir = suite_dir / "val_svg"
    cat_dir.mkdir(parents=True, exist_ok=True)
    recs = []
    for i in range(n):
        key = f"vs_{i:04d}"
        img_p = cat_dir / f"{key}.png"
        svg_p = cat_dir / f"{key}.svg"
        Image.new("RGB", (64, 64), ((i * 7) % 256, 80, 160)).save(img_p)
        # Strictly ascending GT lengths across Q1..Q4
        pad = "L10 10 " * (i + 1)
        svg_p.write_text(f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><path d="M0 0 {pad}"/></svg>\n')
        recs.append({
            "sample_id": f"val_svg:{key}",
            "category": "val_svg",
            "benchmark": "unisvg_isvgen",
            "domain": "svg",
            "image": img_p.name,
            "ground_truth": svg_p.name,
            "metadata": {"source_image_path": img_p.name},
            "prompt": "Generate SVG.",
            "decoding": {"temperature": 0.7, "top_p": 0.9, "max_tokens": 8192},
        })
    (cat_dir / "examples.jsonl").write_text("\n".join(json.dumps(r) for r in recs) + "\n", encoding="utf-8")
    return cat_dir


def test_p0_1_and_p0_2_subset_copy_safe_resolve_and_quartile_balance(tmp_path):
    suite_dir = tmp_path / "suite"
    _make_fake_svg_suite(suite_dir, n=100)

    # P0-2: Stratified 32 selection must pick exact 8+8+8+8 across Q1..Q4 and persist immutable manifest
    manifest, mpath, msha = rdv.load_or_create_subset_manifest(suite_dir, ["val_svg"], max_samples=32, seed=42)
    cat_meta = manifest["categories"]["val_svg"]
    assert cat_meta["count"] == 32
    assert cat_meta["quartile_counts"] == {"Q1": 8, "Q2": 8, "Q3": 8, "Q4": 8}
    # Second load returns exact same immutable manifest & SHA-256
    manifest2, _, msha2 = rdv.load_or_create_subset_manifest(suite_dir, ["val_svg"], max_samples=32, seed=999)
    assert msha2 == msha
    assert manifest2["categories"]["val_svg"]["sample_ids"] == cat_meta["sample_ids"]

    # P0-1: Materialize subset via real copies (no symlinks!), verify adapter -> safe_resolve -> native metric
    out_dir = tmp_path / "arm_A"
    # Pre-seed a broken legacy symlink to confirm cleanup
    stale_dir = out_dir / "_subset_data" / "val_svg"
    stale_dir.mkdir(parents=True)
    (stale_dir / "vs_0000.png").symlink_to(tmp_path / "nonexistent.png")

    sub_dir = rdv._materialize_cat_dir(suite_dir, out_dir, "val_svg", max_samples=32, subset_manifest=manifest)
    for item in sub_dir.iterdir():
        assert not item.is_symlink(), f"Unexpected symlink in subset dir: {item}"

    # Write fake predictions for all 32 subset IDs and run real unisvg adapter + safe_resolve + native metric
    pred_path = out_dir / "val_svg" / "predictions.jsonl"
    pred_path.parent.mkdir(parents=True, exist_ok=True)
    pred_lines = [
        json.dumps({
            "sample_id": sid,
            "response": '<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 64 64"><rect width="64" height="64" fill="red"/></svg>',
        })
        for sid in cat_meta["sample_ids"]
    ]
    pred_path.write_text("\n".join(pred_lines) + "\n", encoding="utf-8")

    prep_dir = out_dir / "val_svg" / "prepared_preds"
    conv_manifest = convert_unisvg(sub_dir, pred_path, prep_dir)
    assert conv_manifest["prediction_count"] == 32
    assert conv_manifest["missing"] == []

    records = json.loads((prep_dir / "predictions.json").read_text(encoding="utf-8"))
    assert len(records) == 32
    for rec in records:
        # Must pass untouched strict safe_resolve() without ValueError("Path escapes root")
        img_resolved = safe_resolve(sub_dir, rec["image"])
        svg_resolved = safe_resolve(prep_dir, rec["prediction"])
        assert img_resolved.is_file() and svg_resolved.is_file()
    # Native metric check on first resolved image
    im0 = Image.open(safe_resolve(sub_dir, records[0]["image"]))
    m = native_image_metrics(im0, im0)
    assert m["ssim"] == pytest.approx(1.0)


def test_p0_3_provenance_validation_and_skip_inference_guard(tmp_path, monkeypatch):
    suite_dir = tmp_path / "suite"
    _make_fake_svg_suite(suite_dir, n=16)
    out_dir = tmp_path / "run_v2a"
    cat_out = out_dir / "val_svg"
    cat_out.mkdir(parents=True)
    sids = [f"val_svg:vs_{i:04d}" for i in range(4)]
    pred_p = cat_out / "predictions.jsonl"
    pred_p.write_text(
        "\n".join(json.dumps({"sample_id": sid, "response": "<svg></svg>"}) for sid in sids) + "\n",
        encoding="utf-8",
    )

    # Validation rejects missing or duplicate IDs
    assert rdv._validate_predictions_jsonl(pred_p, sids)["count"] == 4
    with pytest.raises(RuntimeError, match="Prediction integrity mismatch"):
        rdv._validate_predictions_jsonl(pred_p, sids + ["val_svg:vs_0004"])

    dup_p = tmp_path / "dup.jsonl"
    dup_p.write_text(
        "\n".join(json.dumps({"sample_id": sids[0], "response": "<svg></svg>"}) for _ in range(2)) + "\n",
        encoding="utf-8",
    )
    with pytest.raises(RuntimeError, match="duplicate sample_id"):
        rdv._validate_predictions_jsonl(dup_p, sids[:2])

    # Write immutable inference_manifest.json recording real v2a checkpoint & paper_prompt1
    inf_manifest = {
        "schema_version": 1,
        "suite": suite_dir.name,
        "model_name": "v2a_s20",
        "model_path": "/root/autodl-tmp/unicoder/exports/rework_full_v2a_s1_step20",
        "prompt_style": "paper_prompt1",
        "decoding_overrides": {"presence_penalty": 0.8},
        "seed": 42,
        "max_samples": 4,
        "subset_manifest_sha256": "abc123",
        "categories": {
            "val_svg": {
                "expected_count": 4,
                "sample_ids": sids,
                "sample_ids_sha256": "def456",
                "predictions_sha256": rdv._sha256_file(pred_p),
                "prompt_sample0_sha256": "p_hash",
                "effective_sampling_params": {"temperature": 0.7, "presence_penalty": 0.8},
            }
        },
    }
    (out_dir / "inference_manifest.json").write_text(json.dumps(inf_manifest, indent=2), encoding="utf-8")

    # Scoring with --skip-inference must reject conflicting --model-path (e.g. accidental Base path)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_downstream_val.py",
            "--storage-root", str(tmp_path),
            "--suite-dir", str(suite_dir),
            "--output-dir", str(out_dir),
            "--categories", "val_svg",
            "--model-path", "/mnt/nvme1/unicoder/models/Qwen3-VL-8B-Instruct",
            "--skip-inference",
        ],
    )
    with pytest.raises(RuntimeError, match="conflicts with inference_manifest.json"):
        rdv.main()

    # Scoring with --skip-inference (no --model-path) preserves true v2a_s20 provenance untouched
    monkeypatch.setattr(
        rdv,
        "_score_category",
        lambda *a, **kw: {"count": 4, "score": 0.77, "raw_svg_complete_rate": 0.75},
    )
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "run_downstream_val.py",
            "--storage-root", str(tmp_path),
            "--suite-dir", str(suite_dir),
            "--output-dir", str(out_dir),
            "--categories", "val_svg",
            "--score-device", "cpu",
            "--skip-inference",
        ],
    )
    assert rdv.main() == 0
    summary = json.loads((out_dir / "downstream_val_summary.json").read_text(encoding="utf-8"))
    assert summary["model_name"] == "v2a_s20"
    assert summary["model_path"] == "/root/autodl-tmp/unicoder/exports/rework_full_v2a_s1_step20"
    assert summary["prompt_style"] == "paper_prompt1"
    assert summary["decoding_overrides"] == {"presence_penalty": 0.8}
    assert summary["max_samples"] == 4
    assert summary["categories"]["val_svg"]["prompt_sample0_sha256"] == "p_hash"


def test_readonly_workers_never_rematerialize_and_reject_mismatched_order(tmp_path, monkeypatch):
    suite_dir = tmp_path / "suite"
    _make_fake_svg_suite(suite_dir, n=40)
    manifest, _, _ = rdv.load_or_create_subset_manifest(suite_dir, ["val_svg"], max_samples=32, seed=42)
    out_dir = tmp_path / "run_readonly"
    rdv._materialize_cat_dir(suite_dir, out_dir, "val_svg", max_samples=32, subset_manifest=manifest)

    # Guarantee worker NEVER calls _materialize_cat_dir (no concurrent examples.jsonl.tmp race!)
    def _forbid_materialize(*args, **kwargs):
        raise AssertionError("Worker must be read-only and never call _materialize_cat_dir")

    monkeypatch.setattr(rdv, "_materialize_cat_dir", _forbid_materialize)

    # Corrupt order in examples.jsonl -> worker MUST fail closed before initializing vLLM
    sub_ex = out_dir / "_subset_data" / "val_svg" / "examples.jsonl"
    lines = [l for l in sub_ex.read_text(encoding="utf-8").splitlines() if l.strip()]
    sub_ex.write_text("\n".join(reversed(lines)) + "\n", encoding="utf-8")

    # Stub transformers/vllm so check runs cleanly without GPU
    import types
    monkeypatch.setitem(sys.modules, "transformers", types.SimpleNamespace(AutoProcessor=object))
    monkeypatch.setitem(sys.modules, "vllm", types.SimpleNamespace(LLM=object, SamplingParams=object))
    with pytest.raises(RuntimeError, match="Prepared subset differs from manifest"):
        rdv._run_vllm_worker(
            rank=0,
            world_size=4,
            model_path=tmp_path,
            suite_dir=suite_dir,
            output_dir=out_dir,
            categories=["val_svg"],
            batch_size=8,
            seed=42,
            max_samples=32,
            subset_manifest=manifest,
        )
