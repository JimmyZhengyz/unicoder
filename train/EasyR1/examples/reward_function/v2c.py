# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Unified three-domain (Python Chart / SVG / HTML Webpage) visual-to-code reward."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import torch
from PIL import Image

try:
    import cairosvg
except (ImportError, OSError):
    cairosvg = None
    print("Warning: CairoSVG or its native Cairo library is unavailable. SVG rendering will fail.")

from examples.reward_function.html_renderer import (
    PersistentPlaywrightPool,
    is_non_blank_image,
    render_html_batch,
)
from examples.reward_function.local_attribute_extractor import (
    extract_attributes_batch_via_api,
    get_time_shared_gpu_worker,
    parse_llm_attribute_json,
)
from examples.reward_function.python_renderer import render_python_batch, render_python_single
from examples.reward_function.symbolic_attributes import (
    empty_attributes,
    extract_deterministic_attributes,
    extract_deterministic_with_diagnostics,
    infer_language,
    merge_attributes,
    needs_llm_fallback,
    soft_recall,
)
from examples.reward_function.symbolic_attributes_v2 import (
    extract_deterministic_with_diagnostics_v2,
)

CODE_EXEC_TIMEOUT = int(os.getenv("UNICODER_CODE_EXEC_TIMEOUT", "10"))
REWARD_NAME = "visual_coding"
REWARD_TYPE = "batch"

_CLIP_MODEL = None
_CLIP_PROCESSOR = None
_GT_ATTR_CACHE: dict[str, dict[str, list[str]]] = {}


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_clip_model():
    """Lazy load in-process CLIP model (used when time-shared GPU subprocess is disabled)."""
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is None:
        from transformers import CLIPModel, CLIPProcessor

        model_name = os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32")
        local_files_only = _env_flag(
            "CLIP_LOCAL_FILES_ONLY",
            default=Path(model_name).expanduser().exists() or _env_flag("TRANSFORMERS_OFFLINE"),
        )
        try:
            print(f"[V2C] Loading CLIP model: {model_name} (local_files_only={local_files_only})...")
            _CLIP_MODEL = CLIPModel.from_pretrained(model_name, local_files_only=local_files_only).to(
                "cuda" if torch.cuda.is_available() else "cpu"
            )
            _CLIP_PROCESSOR = CLIPProcessor.from_pretrained(model_name, local_files_only=local_files_only)
            _CLIP_MODEL.eval()
            print("[V2C] CLIP model loaded successfully.")
        except Exception as exc:
            print(f"[V2C] Error loading CLIP model: {exc}")
            return None, None
    return _CLIP_MODEL, _CLIP_PROCESSOR


def extract_code(response: str) -> Tuple[str, str]:
    """Extract code block from markdown response and classify as html/python/svg/unknown."""
    text = response or ""

    # 1. Explicit HTML markdown block (check before SVG so inline <svg> inside HTML stays HTML)
    match_html = re.search(r"```(?:html|htm)\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if match_html:
        return match_html.group(1).strip(), "html"

    # 2. Explicit Python markdown block
    match_py = re.search(r"```(?:python|py)\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if match_py:
        return match_py.group(1).strip(), "python"

    # 3. Explicit SVG / XML markdown block
    match_svg = re.search(r"```(?:svg|xml)\s*(.*?)\s*```", text, re.IGNORECASE | re.DOTALL)
    if match_svg:
        snippet = match_svg.group(1).strip()
        low = snippet.lower()
        if "<!doctype html" in low or "<html" in low:
            return snippet, "html"
        return snippet, "svg"

    # 4. Generic fenced block
    match_generic = re.search(r"```\s*(.*?)\s*```", text, re.DOTALL)
    if match_generic:
        code = match_generic.group(1).strip()
        low = code.lower()
        if "<!doctype html" in low or "<html" in low or "<body" in low:
            return code, "html"
        if "import matplotlib" in code or "plt." in code or "import seaborn" in code:
            return code, "python"
        if "<svg" in low:
            return code, "svg"
        if "<div" in low and "</div>" in low:
            return code, "html"
        return code, "unknown"

    # 5. Raw unfenced responses
    low_resp = text.lower()
    if "<!doctype html" in low_resp or "<html" in low_resp:
        start_candidates = [low_resp.find(m) for m in ("<!doctype html", "<html") if low_resp.find(m) >= 0]
        start = min(start_candidates)
        end_idx = low_resp.rfind("</html>")
        snippet = text[start : end_idx + len("</html>")] if end_idx >= start else text[start:]
        return snippet.strip(), "html"

    if "<svg" in low_resp:
        match_raw_svg = re.search(r"(<svg\b.*?</svg\s*>)", text, re.IGNORECASE | re.DOTALL)
        if match_raw_svg:
            return match_raw_svg.group(1).strip(), "svg"
        start = low_resp.find("<svg")
        return text[start:].strip(), "svg"

    if "import matplotlib" in text or "plt." in text or "import seaborn" in text:
        return text.strip(), "python"

    return text.strip(), "unknown"


def infer_expected_language(gt_code: str, source: Optional[str] = None) -> str:
    """Infer expected domain language from sample source metadata or ground truth code."""
    if source:
        src = str(source).strip().lower()
        if any(k in src for k in ("web2code", "design2code", "screenbench", "html", "web")):
            return "html"
        if any(k in src for k in ("svg", "unisvg")):
            return "svg"
        if any(k in src for k in ("chart", "msrl", "plot", "python")):
            return "python"
    if gt_code:
        extracted, lang = extract_code(gt_code)
        if lang != "unknown":
            return lang
        return infer_language(extracted)
    return "unknown"


def render_svg(
    svg_code: str,
    require_complete: bool = True,
    require_non_blank: bool = True,
) -> Optional[Image.Image]:
    """Render SVG string to white-background RGB PIL Image with closure & blank gates."""
    if cairosvg is None:
        return None
    snippet = (svg_code or "").strip()
    if not snippet:
        return None
    low = snippet.lower()
    if os.getenv("UNICODER_RENDER_ISOLATION") == "1" and re.search(
        r"(?i)<!|(?:href|src)\s*=|@import|url\s*\(\s*['\"]?(?!#)|<(?:script|foreignobject|image)\b", snippet
    ):
        return None
    if require_complete and ("<svg" not in low or "</svg>" not in low):
        return None
    try:
        png_data = cairosvg.svg2png(
            bytestring=snippet.encode("utf-8"),
            output_width=336,
            output_height=336,
            background_color="white",
        )
        with Image.open(io.BytesIO(png_data)) as img:
            rendered = img.convert("RGB")
        if require_non_blank and not is_non_blank_image(rendered):
            return None
        return rendered
    except Exception:
        return None


def execution_reward(code: str, language: str) -> Tuple[float, Optional[Image.Image]]:
    """Single-item execution entry point kept for smoke tests and backward compatibility."""
    if not (code or "").strip():
        return 0.0, None
    if language == "svg":
        img = render_svg(code)
        return (1.0, img) if img is not None else (0.0, None)
    if language == "html":
        score, img, _ = render_html_batch([code])[0]
        return score, img
    if language == "python":
        score, img, _ = render_python_single(code, timeout_s=CODE_EXEC_TIMEOUT)
        return score, img
    return 0.0, None


def load_image(img: Any) -> Optional[Image.Image]:
    """Convert various image formats (PIL, dict, bytes, path, numpy array) to RGB PIL Image."""
    if img is None:
        return None
    if isinstance(img, Image.Image):
        return img.convert("RGB")
    if isinstance(img, dict):
        if img.get("bytes"):
            return Image.open(io.BytesIO(img["bytes"])).convert("RGB")
        if img.get("path"):
            return Image.open(img["path"]).convert("RGB")
        if img.get("images"):
            return load_image(img["images"])
        if img.get("videos"):
            return load_image(img["videos"])
        return None
    if isinstance(img, (str, Path)):
        try:
            return Image.open(img).convert("RGB")
        except Exception:
            return None
    if isinstance(img, (list, tuple)) and len(img) > 0:
        return load_image(img[0])
    if isinstance(img, np.ndarray):
        if img.dtype == np.object_ or np.issubdtype(img.dtype, np.str_) or img.dtype.kind == "U":
            return load_image(img.flatten()[0]) if img.size > 0 else None
        if img.ndim >= 2 and img.shape[-1] in (1, 3, 4):
            return Image.fromarray(img).convert("RGB")
        return load_image(img.flatten()[0]) if img.size > 0 else None
    return None


def compute_clip_scores_batch(
    pairs: list[tuple[Image.Image, Image.Image]],
    use_time_shared_gpu: bool = False,
    batch_size: int = 64,
) -> list[float]:
    """Compute CLIP cosine similarities in batches on GPU (time-shared or in-process)."""
    if not pairs:
        return []
    if use_time_shared_gpu:
        try:
            return get_time_shared_gpu_worker().compute_clip_batch(pairs)
        except Exception as exc:
            raise RuntimeError("CLIP worker failed, refusing to mix rewards") from exc

    model, processor = get_clip_model()
    if model is None or processor is None:
        return [0.0] * len(pairs)

    scores: list[float] = []
    try:
        for start in range(0, len(pairs), batch_size):
            chunk = pairs[start : start + batch_size]
            gen_imgs = [p[0].convert("RGB") for p in chunk]
            gt_imgs = [p[1].convert("RGB") for p in chunk]
            inputs = processor(images=gen_imgs + gt_imgs, return_tensors="pt", padding=True)
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                feats = model.get_image_features(**inputs)
            if not isinstance(feats, torch.Tensor):
                feats = getattr(feats, "image_embeds", None) or getattr(feats, "pooler_output", feats)
            feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
            half = len(chunk)
            sims = torch.cosine_similarity(feats[:half], feats[half:], dim=-1)
            scores.extend(max(0.0, float(v)) for v in sims.detach().cpu().tolist())
    except Exception as exc:
        print(f"[V2C] Batched CLIP calculation failed: {exc}")
        return [0.0] * len(pairs)
    return scores


def clip_reward(generated_img: Image.Image, gt_image: Any) -> float:
    """Single-pair CLIP similarity helper."""
    if generated_img is None:
        return 0.0
    gt_pil = load_image(gt_image)
    if gt_pil is None:
        return 0.0
    return compute_clip_scores_batch([(generated_img, gt_pil)], use_time_shared_gpu=False)[0]


def _normalize_attributes(attributes: dict) -> dict[str, list[str]]:
    normalized = empty_attributes()
    normalized["text"] = sorted(
        {str(v).lower().strip() for v in attributes.get("text", []) if str(v).strip()}
    )
    normalized["color"] = sorted(
        {str(v).upper().strip() for v in attributes.get("color", []) if str(v).strip()}
    )
    for key in ("geometry", "structure"):
        normalized[key] = sorted(
            {str(v).lower().strip() for v in attributes.get(key, []) if str(v).strip()}
        )
    return normalized


def _ground_truth_cache_path(code: str, backend: str) -> Optional[Path]:
    cache_root = os.getenv("ATTRIBUTE_GT_CACHE")
    if not cache_root:
        return None
    digest = hashlib.sha256(f"{backend}\0{code}".encode("utf-8", errors="replace")).hexdigest()
    return Path(cache_root).expanduser().resolve() / digest[:2] / f"{digest}.json"


def _read_cached_attributes(code: str, backend: str) -> Optional[dict[str, list[str]]]:
    cache_path = _ground_truth_cache_path(code, backend)
    if cache_path is None or not cache_path.is_file():
        return None
    try:
        return _normalize_attributes(json.loads(cache_path.read_text(encoding="utf-8")))
    except (OSError, ValueError, TypeError):
        return None


def _write_cached_attributes(code: str, backend: str, attributes: dict[str, list[str]]) -> None:
    cache_path = _ground_truth_cache_path(code, backend)
    if cache_path is None:
        return
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = cache_path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
    tmp.write_text(json.dumps(attributes, sort_keys=True) + "\n", encoding="utf-8")
    os.replace(tmp, cache_path)


def _extract_llm_batch(
    items: list[tuple[str, str]],
    llm_mode: str,
    max_parallel_api: int = 8,
) -> list[dict[str, list[str]]]:
    if not items:
        return []
    if llm_mode == "local_gpu_offload":
        try:
            return get_time_shared_gpu_worker().extract_attributes_batch(items)
        except Exception as exc:
            raise RuntimeError("Attribute worker failed, refusing to mix rewards") from exc
            return [empty_attributes() for _ in items]
    if llm_mode == "api":
        return extract_attributes_batch_via_api(items, max_parallel=max_parallel_api)
    return [empty_attributes() for _ in items]


def extract_attributes_batch(
    codes_and_langs: list[tuple[str, str]],
    backend: str = "hybrid",
    llm_mode: str = "local_gpu_offload",
    max_parallel_api: int = 8,
    parser_version: str = "v1",
) -> tuple[list[dict[str, list[str]]], list[bool]]:
    """Batch-extract symbolic attributes across Python/SVG/HTML with Hybrid LLM fallback."""
    if backend not in {"api", "deterministic", "hybrid"}:
        raise ValueError(f"Unknown attribute backend: {backend}")
    if parser_version not in {"v1", "v2"}:
        raise ValueError(f"Unknown attribute parser_version: {parser_version!r}")

    det_extractor = (
        extract_deterministic_with_diagnostics_v2
        if parser_version == "v2"
        else extract_deterministic_with_diagnostics
    )

    det_list: list[dict[str, list[str]]] = []
    fallback_indices: list[int] = []
    fallback_items: list[tuple[str, str]] = []
    fallback_flags: list[bool] = [False] * len(codes_and_langs)

    for idx, (code, lang) in enumerate(codes_and_langs):
        if not (code or "").strip():
            det_list.append(empty_attributes())
            continue
        if backend == "api":
            det_list.append(empty_attributes())
            fallback_indices.append(idx)
            fallback_items.append((code, lang))
            fallback_flags[idx] = True
            continue
        det, diag = det_extractor(code, language=lang if lang != "unknown" else None)
        det_list.append(det)
        if backend == "hybrid" and needs_llm_fallback(
            code, diag["language"], det, has_dynamic_expr=bool(diag["has_dynamic_expr"])
        ):
            fallback_indices.append(idx)
            fallback_items.append((code, diag["language"]))
            fallback_flags[idx] = True

    if fallback_items:
        llm_outputs = _extract_llm_batch(fallback_items, llm_mode=llm_mode, max_parallel_api=max_parallel_api)
        for idx, llm_attr in zip(fallback_indices, llm_outputs):
            if backend == "hybrid":
                det_list[idx] = merge_attributes(det_list[idx], llm_attr)
            else:
                det_list[idx] = _normalize_attributes(llm_attr)

    return det_list, fallback_flags


def extract_attributes(code: str, backend: str = "hybrid") -> dict[str, list[str]]:
    llm_mode = os.getenv("ATTRIBUTE_LLM_MODE", "local_gpu_offload" if os.getenv("ATTRIBUTE_MODEL_PATH") else "api")
    lang = infer_language(code)
    attrs, _ = extract_attributes_batch([(code, lang)], backend=backend, llm_mode=llm_mode)
    return attrs[0]


def attribute_reward(gen_code: str, gt_code: str, backend: Optional[str] = None) -> float:
    """Single-pair attribute Soft Recall helper."""
    if not gen_code or not gt_code:
        return 0.0
    resolved_backend = backend or os.getenv("ATTRIBUTE_BACKEND", "hybrid")
    gt_hash = hashlib.sha256(f"{resolved_backend}\0{gt_code}".encode("utf-8", errors="replace")).hexdigest()
    gt_attrs = _GT_ATTR_CACHE.get(gt_hash) or _read_cached_attributes(gt_code, resolved_backend)
    if gt_attrs is None:
        gt_attrs = extract_attributes(gt_code, backend=resolved_backend)
        _write_cached_attributes(gt_code, resolved_backend, gt_attrs)
    _GT_ATTR_CACHE[gt_hash] = gt_attrs
    gen_attrs = extract_attributes(gen_code, backend=resolved_backend)
    score, _ = soft_recall(gen_attrs, gt_attrs)
    return score


def calculate_soft_recall(pred_list: list, gt_list: list) -> float:
    if not gt_list:
        return 1.0
    if not pred_list:
        return 0.0
    matched = sum(1 for item in gt_list if item in pred_list)
    return matched / len(gt_list)


_HTML_1920_POOL_LOCK = threading.Lock()
_HTML_1920_POOL: Optional[PersistentPlaywrightPool] = None


def _get_html_1920_pool() -> PersistentPlaywrightPool:
    global _HTML_1920_POOL
    if _HTML_1920_POOL is None:
        with _HTML_1920_POOL_LOCK:
            if _HTML_1920_POOL is None:
                workers = max(1, int(os.getenv("UNICODER_HTML_RENDER_WORKERS", "8")))
                _HTML_1920_POOL = PersistentPlaywrightPool(
                    num_workers=workers, viewport_width=1920, viewport_height=1080
                )
    return _HTML_1920_POOL


def _is_wide_1920_gt(gt_image: Any) -> bool:
    if gt_image is None:
        return False
    im = load_image(gt_image)
    if im is None:
        return False
    return im.size[0] >= 1600


def _ink_overlap(predicted: Image.Image, target: Image.Image) -> float:
    """Multi-scale agreement of RGB ink against white (8x8, 16x16, 32x32)."""
    scores = []
    for n in (8, 16, 32):
        a, b = (
            1.0 - np.asarray(img.convert("RGB").resize((n, n), Image.Resampling.BOX), dtype=np.float32) / 255.0
            for img in (predicted, target)
        )
        scores.append(float(np.minimum(a, b).sum()) / max(float(np.maximum(a, b).sum()), 1e-7))
    return float(np.mean(scores))


def _svg_probe(scores, records, inputs, group_size, attr_weight):
    """Annotate raw SVG groups only. No code, image, or sample ID is logged."""
    if not group_size or group_size <= 1:
        return
    if len(scores) % group_size:
        return  # validation may use n=1 rather than the training group size
    for start in range(0, len(scores), group_size):
        ids = range(start, start + group_size)
        if not all(records[i]["expected_lang"] == "svg" for i in ids):
            continue
        if len({records[i]["gt_code"] for i in ids}) != 1 or not records[start]["gt_code"]:
            continue
        if any(inputs[i].get("ground_truth") != inputs[start].get("ground_truth") for i in ids):
            continue
        valid = [i for i in ids if scores[i]["execution"] > 0]
        log = scores[start]
        log["probe_svg_all_failed"] = float(not valid)
        log["probe_svg_valid_frac"] = len(valid) / group_size
        if len(valid) < 2:
            continue
        gt = load_image(records[start]["gt_image"])
        if gt is None or any(records[i]["gen_image"] is None for i in valid):
            log["probe_svg_missing_image"] = 1.0
            continue
        log["probe_svg_missing_image"] = 0.0
        attr = np.asarray([scores[i]["attribute"] for i in valid])
        overlap = np.asarray([_ink_overlap(records[i]["gen_image"], gt) for i in valid])
        old = np.asarray([scores[i]["overall"] for i in valid])
        shadow = old + float(attr_weight) * 0.5 * (overlap - attr)
        a, b = np.triu_indices(len(valid), 1)
        log["probe_svg_attr_tie"] = float(np.mean(np.abs(attr[a] - attr[b]) < 1e-7))
        log["probe_svg_ink_mean"] = float(overlap.mean())
        log["probe_svg_orig_std"] = float(old.std())
        log["probe_svg_candidate_std"] = float(shadow.std())
        log["probe_svg_winner_change"] = float(shadow.argmax() != old.argmax())


def compute_score(
    reward_inputs: List[Dict[str, Any]],
    weight_exec: float = 0.1,
    weight_clip: float = 0.7,
    weight_attr: float = 0.2,
    weight_spatial: float = 0.0,
    enable_attr_reward: bool = True,
    attribute_backend: Optional[str] = None,
    attribute_llm_mode: Optional[str] = None,
    attribute_parser_version: str = "v1",
    enforce_domain_match: bool = True,
    use_time_shared_gpu: Optional[bool] = None,
    max_parallel_api: int = 8,
    svg_probe_group_size: int = 0,
) -> List[Dict[str, float]]:
    """Compute unified three-domain RL reward for a rollout batch."""
    if not reward_inputs:
        return []

    resolved_backend = attribute_backend or os.getenv("ATTRIBUTE_BACKEND", "hybrid")
    cache_backend_key = (
        resolved_backend if attribute_parser_version == "v1" else f"{resolved_backend}_{attribute_parser_version}"
    )
    resolved_llm_mode = attribute_llm_mode or os.getenv(
        "ATTRIBUTE_LLM_MODE",
        "local_gpu_offload" if os.getenv("ATTRIBUTE_MODEL_PATH") else "api",
    )
    resolved_time_shared = (
        use_time_shared_gpu
        if use_time_shared_gpu is not None
        else _env_flag("UNICODER_TIME_SHARED_REWARD_GPU", default=bool(os.getenv("ATTRIBUTE_MODEL_PATH")))
    )

    # 1. Extract code and classify domain language
    records: list[dict[str, Any]] = []
    py_indices: list[int] = []
    svg_indices: list[int] = []
    html_indices: list[int] = []

    for idx, inp in enumerate(reward_inputs):
        response_text = str(inp.get("response", ""))
        gt_raw = str(inp.get("ground_truth", ""))
        gt_code, _ = extract_code(gt_raw)
        gt_image = inp.get("images", inp.get("multi_modal_data", None))
        source = inp.get("source")

        gen_code, gen_lang = extract_code(response_text)
        expected_lang = infer_expected_language(gt_raw, source=source)
        domain_ok = (not enforce_domain_match) or expected_lang == "unknown" or (gen_lang == expected_lang)

        rec: dict[str, Any] = {
            "gen_code": gen_code,
            "gen_lang": gen_lang,
            "gt_code": gt_code,
            "expected_lang": expected_lang,
            "domain_ok": domain_ok,
            "gt_image": gt_image,
            "gen_image": None,
            "score_exec": 0.0,
            "score_clip": 0.0,
            "score_attr": 0.0,
            "score_spatial": 0.0,
            "attr_fallback": 0.0,
        }
        records.append(rec)

        if domain_ok and gen_code:
            if gen_lang == "python":
                py_indices.append(idx)
            elif gen_lang == "svg":
                svg_indices.append(idx)
            elif gen_lang == "html":
                html_indices.append(idx)

    # A reference repeats across all rollouts of its prompt. Cache only within
    # this call, keyed by the identity of the live, immutable input object.
    start_render = time.monotonic()
    shared_rgb = _env_flag("UNICODER_SHARED_RGB", default=False)
    gt_cache = {}

    def load_gt(value):
        if not shared_rgb:
            return load_image(value)
        if id(value) not in gt_cache:
            gt_cache[id(value)] = load_image(value)
        return gt_cache[id(value)]

    def render_charts():
        if py_indices:
            py_res = render_python_batch([records[i]["gen_code"] for i in py_indices], timeout_s=CODE_EXEC_TIMEOUT)
            for i, (score_exec, img, _) in zip(py_indices, py_res):
                records[i]["score_exec"] = score_exec
                records[i]["gen_image"] = img

    def render_vectors():
        if svg_indices:
            svg_workers = max(1, min(int(os.getenv("UNICODER_SVG_RENDER_WORKERS", "8")), len(svg_indices)))
            with ThreadPoolExecutor(max_workers=svg_workers) as executor:
                svg_imgs = list(executor.map(lambda i: render_svg(records[i]["gen_code"]), svg_indices))
            for i, img in zip(svg_indices, svg_imgs):
                if img is not None:
                    records[i]["score_exec"] = 1.0
                    records[i]["gen_image"] = img

    def render_pages():
        if html_indices:
            std_html_idx, wide_html_idx = [], []
            for i in html_indices:
                ref = load_gt(records[i]["gt_image"])
                target = wide_html_idx if ref is not None and ref.width >= 1600 else std_html_idx
                target.append(i)
            if std_html_idx:
                html_res = render_html_batch([records[i]["gen_code"] for i in std_html_idx])
                for i, (score_exec, img, _) in zip(std_html_idx, html_res):
                    records[i]["score_exec"] = score_exec
                    records[i]["gen_image"] = img
            if wide_html_idx:
                html_res_w = render_html_batch(
                    [records[i]["gen_code"] for i in wide_html_idx], pool=_get_html_1920_pool()
                )
                for i, (score_exec, img, _) in zip(wide_html_idx, html_res_w):
                    records[i]["score_exec"] = score_exec
                    records[i]["gen_image"] = img

    # Keep Playwright on its original owner thread. Every task writes only
    # to its own indices. A worker error aborts the batch, never drops a row.
    if _env_flag("UNICODER_PARALLEL_RENDER", default=False):
        with ThreadPoolExecutor(max_workers=2) as pool:
            charts = pool.submit(render_charts)
            vectors = pool.submit(render_vectors)
            render_pages()
            charts.result()
            vectors.result()
    else:
        render_charts()
        render_vectors()
        render_pages()
    start_clip = time.monotonic()

    # 3. Batched CLIP similarity for valid renders
    clip_indices: list[int] = []
    clip_pairs: list[tuple[Image.Image, Image.Image]] = []
    for idx, rec in enumerate(records):
        if rec["score_exec"] > 0.0 and rec["gen_image"] is not None and rec["gt_image"] is not None:
            gt_pil = load_gt(rec["gt_image"])
            if gt_pil is not None:
                clip_indices.append(idx)
                clip_pairs.append((rec["gen_image"], gt_pil))

    if clip_pairs:
        clip_scores = compute_clip_scores_batch(clip_pairs, use_time_shared_gpu=resolved_time_shared)
        for idx, sim in zip(clip_indices, clip_scores):
            records[idx]["score_clip"] = sim
        if weight_spatial > 0.0:
            for idx, (gen_im, gt_im) in zip(clip_indices, clip_pairs):
                records[idx]["score_spatial"] = _ink_overlap(gen_im, gt_im)

    start_attributes = time.monotonic()

    element_mode = os.getenv("UNICODER_ELEMENT_RECALL", "historical")
    if element_mode not in ("historical", "unbound", "bound"):
        raise ValueError("Unsupported element recall mode")
    if element_mode != "historical":
        from examples.reward_function.element_recall import compare_sets, make_sets, reference_roles, visible_roles

    # 4. Hybrid Symbolic Attribute Reward (cached GT + batched unresolved generated code)
    if enable_attr_reward and weight_attr > 0.0:
        # 4a. Resolve GT attributes from memory / disk cache first; batch-extract misses once.
        gt_attrs_by_idx: dict[int, dict[str, list[str]]] = {}
        missing_gt_hashes: dict[str, tuple[str, str]] = {}
        idx_to_gt_hash: dict[int, str] = {}

        for idx, rec in enumerate(records):
            gt_code = rec["gt_code"]
            if not gt_code:
                gt_attrs_by_idx[idx] = empty_attributes()
                continue
            gt_hash = hashlib.sha256(f"{cache_backend_key}\0{gt_code}".encode("utf-8", errors="replace")).hexdigest()
            idx_to_gt_hash[idx] = gt_hash
            cached = _GT_ATTR_CACHE.get(gt_hash) or _read_cached_attributes(gt_code, cache_backend_key)
            if cached is not None:
                _GT_ATTR_CACHE[gt_hash] = cached
                gt_attrs_by_idx[idx] = cached
            elif gt_hash not in missing_gt_hashes:
                lang = rec["expected_lang"] if rec["expected_lang"] != "unknown" else infer_language(gt_code)
                missing_gt_hashes[gt_hash] = (gt_code, lang)

        if missing_gt_hashes:
            hashes = list(missing_gt_hashes.keys())
            miss_items = [missing_gt_hashes[h] for h in hashes]
            extracted_gt, _ = extract_attributes_batch(
                miss_items,
                backend=resolved_backend,
                llm_mode=resolved_llm_mode,
                max_parallel_api=max_parallel_api,
                parser_version=attribute_parser_version,
            )
            for h, (gt_code, _), attrs in zip(hashes, miss_items, extracted_gt):
                _GT_ATTR_CACHE[h] = attrs
                _write_cached_attributes(gt_code, cache_backend_key, attrs)
            for idx, h in idx_to_gt_hash.items():
                if idx not in gt_attrs_by_idx:
                    gt_attrs_by_idx[idx] = _GT_ATTR_CACHE[h]

        # 4b. Batch-extract attributes ONLY for executable, domain-matched generated responses
        # (ensures broken/unclosed HTML/SVG/Python receives zero attribute leakage and avoids wasting 3B compute)
        gen_indices: list[int] = []
        gen_items: list[tuple[str, str]] = []
        for idx, rec in enumerate(records):
            if rec["score_exec"] > 0.0 and rec["domain_ok"] and rec["gen_code"]:
                gen_indices.append(idx)
                gen_items.append((rec["gen_code"], rec["gen_lang"]))

        if gen_items:
            gen_attrs_list, fb_flags = extract_attributes_batch(
                gen_items,
                backend=resolved_backend,
                llm_mode=resolved_llm_mode,
                max_parallel_api=max_parallel_api,
                parser_version=attribute_parser_version,
            )
            for idx, gen_attrs, used_fb in zip(gen_indices, gen_attrs_list, fb_flags):
                score_attr, _ = soft_recall(gen_attrs, gt_attrs_by_idx[idx])
                if element_mode != "historical":
                    rec = records[idx]
                    predicted = make_sets(gen_attrs, visible_roles(rec["gen_lang"], rec["gen_image"]))
                    reference = make_sets(gt_attrs_by_idx[idx], reference_roles(rec["gt_code"]))
                    if element_mode=="unbound" and rec["gen_lang"]=="html" and rec["expected_lang"]=="html":
                        from examples.reward_function.web_position import apply_record
                        reference,predicted=apply_record(rec,reference,predicted)
                    records[idx]["historical_attr"] = float(score_attr)
                    for slot, arm in enumerate(("unbound", "bound")):
                        value, precision, redundancy, size = compare_sets(reference[slot], predicted[slot])
                        rec[arm] = float(value)
                        if element_mode == arm:
                            score_attr = value
                            rec["attribute_precision"] = precision
                            rec["redundancy"] = redundancy
                            rec["empty_expected"] = float(size == 0)
                records[idx]["score_attr"] = float(score_attr)
                records[idx]["attr_fallback"] = 1.0 if used_fb else 0.0

    # 5. Release time-shared GPU memory before FSDP actor update resumes
    if resolved_time_shared:
        get_time_shared_gpu_worker().offload()

    # 6. Assemble per-item score dicts with NaN-free per-domain diagnostics
    scores: List[Dict[str, float]] = []
    for rec in records:
        total = (
            (weight_exec * rec["score_exec"])
            + (weight_clip * rec["score_clip"])
            + (weight_attr * rec["score_attr"])
            + (weight_spatial * rec["score_spatial"])
        )
        entry: Dict[str, float] = {
            "overall": float(total),
            "execution": float(rec["score_exec"]),
            "clip": float(rec["score_clip"]),
            "attribute": float(rec["score_attr"]),
            "domain_match": 1.0 if rec["domain_ok"] else 0.0,
            "attr_llm_fallback": float(rec["attr_fallback"]),
        }
        if weight_spatial > 0.0:
            entry["spatial"] = float(rec["score_spatial"])
        for wk in ("web_applied","web_missing","web_anchor_count","web_extra_share"):
            entry[wk]=float(rec.get(wk,0.))
        if element_mode != "historical":
            for key in ("unbound", "bound", "historical_attr", "attribute_precision", "redundancy", "empty_expected"):
                entry[key] = float(rec.get(key, 0.0))
        exp_lang = rec["expected_lang"]
        if exp_lang == "python":
            entry["exec_chart"] = float(rec["score_exec"])
        elif exp_lang == "svg":
            entry["exec_svg"] = float(rec["score_exec"])
        elif exp_lang == "html":
            entry["exec_html"] = float(rec["score_exec"])
        scores.append(entry)

    if svg_probe_group_size:
        _svg_probe(scores, records, reward_inputs, svg_probe_group_size, weight_attr)
    if _env_flag("UNICODER_REWARD_TIMINGS", default=False):
        print(
            "[reward_batch] "
            f"n={len(records)} charts={len(py_indices)} svg={len(svg_indices)} html={len(html_indices)} "
            f"render_s={start_clip - start_render:.2f} clip_s={start_attributes - start_clip:.2f} "
            f"attribute_s={time.monotonic() - start_attributes:.2f} pairs={len(clip_pairs)} "
            f"cached_targets={len(gt_cache)}",
            flush=True,
        )
    if clip_pairs and hasattr(clip_scores, 'receipt_dir'):
        from examples.reward_function.parity_contract import shadow
        shadow(scores, clip_indices, clip_scores, (weight_exec, weight_clip, weight_attr, weight_spatial))
    return scores
