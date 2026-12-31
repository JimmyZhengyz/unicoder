#!/usr/bin/env python3
# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Run pinned ISVGEN rendering and native-compatible UniSVG image metrics."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from skimage.metrics import structural_similarity


SOURCE_REVISION = "9117dc28aa83123c6f50fc98aacabdd8772fc912"
UPSTREAM_EVALUATOR_SHA256 = "acb83b9f1dd36ba49e38ce5d33ca0c44e0e41e6be721f87b3a1f6115be143d05"
METRIC_NAMES = ("ssim", "psnr", "psnr_float", "lpips", "clip_score", "score")


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_source(path: Path) -> dict[str, str]:
    digest = sha256_file(path)
    if digest != UPSTREAM_EVALUATOR_SHA256:
        raise RuntimeError(f"UniSVG evaluator SHA-256={digest}; expected {UPSTREAM_EVALUATOR_SHA256}")
    return {"revision": SOURCE_REVISION, "evaluation_py_sha256": digest}


def safe_resolve(root: Path, relative: str) -> Path:
    root = root.expanduser().resolve()
    candidate = (root / relative).resolve()
    if not candidate.is_relative_to(root):
        raise ValueError(f"Path escapes root: {relative!r}")
    return candidate


def cairosvg_environment(native_runtime: Path) -> tuple[dict[str, str], Path]:
    runtime = native_runtime.expanduser().resolve()
    library_dir = runtime / "lib"
    missing = [
        name for name in ("libcairo.so.2", "libpango-1.0.so.0") if not (library_dir / name).is_file()
    ]
    if missing:
        raise RuntimeError(f"Pinned native runtime {runtime} is missing libraries: {missing}")
    environment = dict(os.environ)
    existing = environment.get("LD_LIBRARY_PATH")
    environment["LD_LIBRARY_PATH"] = str(library_dir) + (f":{existing}" if existing else "")
    return environment, runtime


def probe_cairosvg_runtime(python: Path, native_runtime: Path, timeout: int) -> dict[str, str]:
    # Preserve venv symlink (do not .resolve() into system python3.12 bypassing pyvenv.cfg)
    python = Path(os.path.abspath(os.path.expanduser(str(python))))
    if not python.is_file():
        raise RuntimeError(f"Pinned CairoSVG Python is unavailable: {python}")
    environment, runtime = cairosvg_environment(native_runtime)
    code = (
        "import cairocffi,cairosvg,json,sys; "
        "print(json.dumps({'python':sys.version.split()[0],"
        "'cairosvg':cairosvg.__version__,'cairocffi':cairocffi.__version__,"
        "'libcairo':cairocffi.cairo_version_string()}))"
    )
    process = subprocess.run(
        [str(python), "-c", code], capture_output=True, text=True, timeout=timeout, env=environment
    )
    if process.returncode != 0:
        raise RuntimeError(f"Pinned CairoSVG runtime failed: {process.stderr[-2000:]}")
    try:
        versions = json.loads(process.stdout.strip().splitlines()[-1])
    except (IndexError, json.JSONDecodeError) as exception:
        raise RuntimeError(f"Invalid CairoSVG runtime probe: {process.stdout[-2000:]}") from exception
    return {"executable": str(python), "native_runtime": str(runtime), **versions}


def render_svg(
    svg: Path, png: Path, timeout: int, cairosvg_python: Path, native_runtime: Path
) -> dict[str, Any]:
    png.parent.mkdir(parents=True, exist_ok=True)
    code = (
        "import cairosvg,sys; "
        "cairosvg.svg2png(url=sys.argv[1],write_to=sys.argv[2],output_width=336,"
        "output_height=336,background_color='white')"
    )
    environment, _ = cairosvg_environment(native_runtime)
    process = subprocess.run(
        [os.path.abspath(os.path.expanduser(str(cairosvg_python))), "-c", code, str(svg), str(png)],
        capture_output=True,
        text=True,
        timeout=timeout,
        env=environment,
    )
    success = process.returncode == 0 and png.is_file() and png.stat().st_size > 0
    return {
        "success": success,
        "returncode": process.returncode,
        "png_bytes": png.stat().st_size if png.is_file() else 0,
        "stderr_tail": process.stderr[-2000:],
    }


def native_image_metrics(reference: Image.Image, candidate: Image.Image) -> dict[str, float]:
    left = np.asarray(reference.convert("RGB"), dtype=np.uint8)
    right = np.asarray(candidate.convert("RGB"), dtype=np.uint8)
    if left.shape != right.shape:
        raise ValueError(f"image shape mismatch: reference={left.shape} candidate={right.shape}")
    minimum = min(*left.shape[:2], *right.shape[:2])
    win_size = min(7, minimum // 2 * 2 + 1)
    ssim = float(structural_similarity(left, right, win_size=win_size, channel_axis=2))
    legacy_mse = float(np.mean((left - right) ** 2))
    psnr = 0.0 if legacy_mse == 0 else 10.0 * math.log10((255.0**2) / legacy_mse)
    delta = left.astype(np.float32) - right.astype(np.float32)
    float_mse = float(np.mean(delta**2))
    psnr_float = 100.0 if float_mse == 0 else 10.0 * math.log10((255.0**2) / float_mse)
    return {"ssim": ssim, "psnr": psnr, "psnr_float": psnr_float}


class LearnedMetrics:
    def __init__(self, clip_root: Path, lpips_weight: Path, torch_home: Path, device: str):
        os.environ["TORCH_HOME"] = str(torch_home.expanduser().resolve())
        import lpips
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.torch = torch
        self.device = device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu")
        self.lpips = lpips.LPIPS(
            net="alex", model_path=str(lpips_weight.expanduser().resolve()), verbose=False
        ).to(self.device).eval()
        clip_root = clip_root.expanduser().resolve()
        self.clip = CLIPModel.from_pretrained(clip_root, local_files_only=True).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(clip_root, local_files_only=True, use_fast=False)

    def _lpips_tensor(self, image: Image.Image):
        array = np.asarray(image.convert("RGB"), dtype=np.float32) / 127.5 - 1.0
        return self.torch.from_numpy(array).permute(2, 0, 1).unsqueeze(0).to(self.device)

    def __call__(self, reference: Image.Image, candidate: Image.Image) -> dict[str, float]:
        with self.torch.inference_mode():
            lpips_value = float(self.lpips(self._lpips_tensor(reference), self._lpips_tensor(candidate)).item())
            inputs = self.processor(images=[reference.convert("RGB"), candidate.convert("RGB")], return_tensors="pt")
            pixels = inputs["pixel_values"].to(self.device)
            features = self.clip.get_image_features(pixel_values=pixels)
            if not isinstance(features, self.torch.Tensor):
                features = getattr(features, "image_embeds", None) or getattr(features, "pooler_output", features)
            features = features / features.norm(p=2, dim=-1, keepdim=True)
            clip_score = float((features[0] * features[1]).sum().item())
        score = 0.2 * native_image_metrics(reference, candidate)["ssim"] + 0.2 * (1 - lpips_value) + 0.6 * clip_score
        return {"lpips": lpips_value, "clip_score": clip_score, "score": score}


def aggregate_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    count = len(results)
    return {
        "count": count,
        "execution_rate": sum(result["render"]["success"] for result in results) / count if count else 0.0,
        "valid_svg_rate": sum(result["extraction"] != "blank_fallback" for result in results) / count if count else 0.0,
        "means": {
            name: sum(result["metrics"][name] for result in results) / count if count else 0.0
            for name in METRIC_NAMES
        },
        "metric_error_count": sum(bool(result["metric_error"]) for result in results),
    }


def merge_shard_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge complete modulo shards and recompute aggregates from sample records."""

    if not reports:
        raise ValueError("No UniSVG metric shard reports were provided")
    first = reports[0]
    shard_count = first.get("shard", {}).get("num_shards")
    expected_count = first.get("shard", {}).get("total_record_count")
    if not isinstance(shard_count, int) or shard_count <= 0:
        raise RuntimeError("Metric report is missing a valid shard.num_shards")
    if not isinstance(expected_count, int) or expected_count < 0:
        raise RuntimeError("Metric report is missing a valid shard.total_record_count")
    if len(reports) != shard_count:
        raise RuntimeError(f"Expected {shard_count} shard reports, received {len(reports)}")

    compatibility_keys = (
        "schema_version",
        "benchmark",
        "source",
        "cairosvg_runtime",
        "metric_policy",
    )
    indices: set[int] = set()
    sample_ids: set[str] = set()
    results: list[dict[str, Any]] = []
    for report in reports:
        for key in compatibility_keys:
            if report.get(key) != first.get(key):
                raise RuntimeError(f"Metric shard reports disagree on {key}")
        shard = report.get("shard", {})
        if shard.get("strategy") != "record_index_modulo":
            raise RuntimeError(f"Unexpected metric shard strategy: {shard.get('strategy')!r}")
        if shard.get("num_shards") != shard_count:
            raise RuntimeError("Metric shard reports disagree on num_shards")
        if shard.get("total_record_count") != expected_count:
            raise RuntimeError("Metric shard reports disagree on total_record_count")
        index = shard.get("index")
        if not isinstance(index, int) or index < 0 or index >= shard_count or index in indices:
            raise RuntimeError(f"Invalid or duplicate metric shard index: {index!r}")
        indices.add(index)
        if report.get("count") != len(report.get("results", [])):
            raise RuntimeError(f"Metric shard {index} count does not match its results")
        for result in report["results"]:
            record_index = result.get("record_index")
            if not isinstance(record_index, int) or record_index % shard_count != index:
                raise RuntimeError(
                    f"Result {result.get('sample_id')!r} does not belong to metric shard {index}"
                )
            sample_id = result.get("sample_id")
            if not isinstance(sample_id, str) or sample_id in sample_ids:
                raise RuntimeError(f"Invalid or duplicate metric sample_id: {sample_id!r}")
            sample_ids.add(sample_id)
            results.append(result)

    if indices != set(range(shard_count)):
        raise RuntimeError(f"Metric shard indices are incomplete: {sorted(indices)}")
    if len(results) != expected_count:
        raise RuntimeError(f"Expected {expected_count} metric results, received {len(results)}")
    results.sort(key=lambda result: result["record_index"])
    if [result["record_index"] for result in results] != list(range(expected_count)):
        raise RuntimeError("Metric shard reports do not cover every record index exactly once")

    merged = {key: first[key] for key in compatibility_keys}
    merged.update(
        {
            "shard": {
                "strategy": "merged_record_index_modulo",
                "num_shards": shard_count,
                "total_record_count": expected_count,
            },
            "results": results,
        }
    )
    merged.update(aggregate_results(results))
    return merged


def parse_args() -> argparse.Namespace:
    script = Path(__file__).resolve()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--render-dir", type=Path, required=True)
    parser.add_argument("--clip-model", type=Path, default=os.environ.get("UNISVG_CLIP_MODEL"))
    parser.add_argument("--lpips-weight", type=Path, default=os.environ.get("LPIPS_LINEAR_WEIGHT"))
    parser.add_argument("--torch-home", type=Path, default=os.environ.get("TORCH_HOME"))
    parser.add_argument("--cairosvg-python", type=Path, default=os.environ.get("CAIROSVG_PYTHON"))
    parser.add_argument("--native-runtime", type=Path, default=os.environ.get("UNICODER_NATIVE_RUNTIME"))
    parser.add_argument("--source-evaluator", type=Path, default=script.parents[1] / "unisvg.github.io" / "evaluation.py")
    parser.add_argument("--device", default="auto", choices=("auto", "cpu", "cuda"))
    parser.add_argument("--timeout", type=int, default=60)
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not all(
        (args.clip_model, args.lpips_weight, args.torch_home, args.cairosvg_python, args.native_runtime)
    ):
        raise ValueError(
            "Pinned CLIP, LPIPS, TORCH_HOME, CairoSVG Python, and native runtime paths are required"
        )
    if args.timeout <= 0:
        raise ValueError("--timeout must be positive")
    source = validate_source(args.source_evaluator)
    cairosvg_runtime = probe_cairosvg_runtime(
        args.cairosvg_python, args.native_runtime, args.timeout
    )
    manifest = json.loads((args.prediction_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest.get("benchmark") != "unisvg_isvgen":
        raise RuntimeError(f"Prediction benchmark={manifest.get('benchmark')!r}")
    if manifest.get("missing") and not args.allow_partial:
        raise RuntimeError(f"Prediction manifest is incomplete: {len(manifest['missing'])} missing")
    records = json.loads((args.prediction_dir / "predictions.json").read_text(encoding="utf-8"))
    if args.num_shards <= 0:
        raise ValueError(f"num_shards must be positive, got {args.num_shards}")
    if args.shard_index < 0 or args.shard_index >= args.num_shards:
        raise ValueError(
            f"shard_index must be in [0, {args.num_shards}), got {args.shard_index}"
        )
    indexed_records = [
        (record_index, record)
        for record_index, record in enumerate(records)
        if record_index % args.num_shards == args.shard_index
    ]
    learned = LearnedMetrics(args.clip_model, args.lpips_weight, args.torch_home, args.device)
    results = []
    for record_index, record in indexed_records:
        svg = safe_resolve(args.prediction_dir, record["prediction"])
        reference_path = safe_resolve(args.data_root, record["image"])
        rendered = args.render_dir.expanduser().resolve() / f"{svg.stem}.png"
        try:
            render = render_svg(
                svg, rendered, args.timeout, args.cairosvg_python, args.native_runtime
            )
        except subprocess.TimeoutExpired:
            render = {"success": False, "returncode": None, "png_bytes": 0, "stderr_tail": "render timed out"}
        metrics = {"ssim": 0.0, "psnr": 0.0, "psnr_float": 0.0, "lpips": 1.0, "clip_score": 0.0, "score": 0.0}
        error = None
        if render["success"]:
            try:
                with Image.open(reference_path) as handle:
                    reference = handle.convert("RGB")
                with Image.open(rendered) as handle:
                    candidate = handle.convert("RGB")
                metrics.update(native_image_metrics(reference, candidate))
                metrics.update(learned(reference, candidate))
            except Exception as exception:
                error = f"{type(exception).__name__}: {exception}"
        else:
            error = "skipped_after_render_failure"
        results.append(
            {
                "record_index": record_index,
                "sample_id": record["sample_id"],
                "extraction": record["extraction"],
                "render": render,
                "metrics": metrics,
                "metric_error": error,
            }
        )
    report = {
        "schema_version": 1,
        "benchmark": "unisvg_isvgen",
        "source": source,
        "cairosvg_runtime": cairosvg_runtime,
        "metric_policy": {
            "psnr": "legacy-compatible uint8 subtraction; identical-image infinity is reported as zero",
            "psnr_float": "corrected float32 diagnostic",
            "score": "0.2*ssim + 0.2*(1-lpips) + 0.6*clip_score",
        },
        "shard": {
            "strategy": "record_index_modulo",
            "index": args.shard_index,
            "num_shards": args.num_shards,
            "total_record_count": len(records),
        },
        **aggregate_results(results),
        "results": results,
    }
    output = args.output.expanduser().resolve()
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("benchmark", "count", "execution_rate", "valid_svg_rate", "means", "metric_error_count")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
