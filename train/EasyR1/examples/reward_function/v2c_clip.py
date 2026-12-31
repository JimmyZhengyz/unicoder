# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

import re
import io
import os
import ast
import signal
from pathlib import Path
from typing import List, Dict, Any, Tuple, Optional

import torch
import numpy as np
from PIL import Image

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt

try:
    import cairosvg
except (ImportError, OSError):
    cairosvg = None
    print("Warning: CairoSVG or its native Cairo library is unavailable. SVG rendering will be disabled.")

from transformers import CLIPModel, CLIPProcessor

_CLIP_MODEL = None
_CLIP_PROCESSOR = None

CODE_EXEC_TIMEOUT = 10


def _env_flag(name: str, default: bool = False) -> bool:
    value = os.getenv(name)
    if value is None:
        return default
    return value.strip().lower() in {"1", "true", "yes", "on"}


def get_clip_model():
    """Lazy load CLIP model"""
    global _CLIP_MODEL, _CLIP_PROCESSOR
    if _CLIP_MODEL is None:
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
        except Exception as e:
            print(f"Error loading CLIP model: {e}")
            return None, None
        _CLIP_MODEL.eval()
    return _CLIP_MODEL, _CLIP_PROCESSOR


def extract_code(response: str) -> Tuple[str, str]:
    """
    Extract code block from markdown response and determine language.
    Returns: (code, language) where language is 'python', 'svg', or 'unknown'
    """
    # 1. Python
    pattern_py = r"```python\s*(.*?)\s*```"
    match_py = re.search(pattern_py, response, re.DOTALL)
    if match_py:
        return match_py.group(1), 'python'

    # 2. SVG/XML
    pattern_svg = r"```(?:svg|xml)\s*(.*?)\s*```"
    match_svg = re.search(pattern_svg, response, re.DOTALL)
    if match_svg:
        return match_svg.group(1), 'svg'

    # 3. raw <svg> tag
    if "<svg" in response and "</svg>" in response:
        match_raw = re.search(r'(<svg.*?</svg>)', response, re.DOTALL)
        if match_raw:
            return match_raw.group(1), 'svg'

    # 4. Fallback: try generic code block
    pattern_generic = r"```\s*(.*?)\s*```"
    match_generic = re.search(pattern_generic, response, re.DOTALL)
    if match_generic:
        code = match_generic.group(1)
        if "import matplotlib" in code or "plt." in code:
            return code, 'python'
        if "<svg" in code:
            return code, 'svg'
        return code, 'unknown'

    # If no markdown blocks, return the whole response with best guess
    if "import matplotlib" in response or "plt." in response:
        return response, 'python'
    if "<svg" in response:
        return response, 'svg'

    return response, 'unknown'


def render_svg(svg_code: str) -> Optional[Image.Image]:
    """Render SVG string to PIL Image"""
    if cairosvg is None:
        return None
    try:
        png_data = cairosvg.svg2png(bytestring=svg_code.encode('utf-8'))
        return Image.open(io.BytesIO(png_data)).convert("RGB")
    except Exception:
        return None


def execution_reward(code: str, language: str) -> Tuple[float, Optional[Image.Image]]:
    if not code.strip():
        return 0.0, None

    if language == 'svg':
        img = render_svg(code)
        return (1.0, img) if img else (0.0, None)

    # Python execution
    plt.clf()
    plt.close('all')
    buffer = io.BytesIO()

    def timeout_handler(signum, frame):
        raise TimeoutError("Code execution timed out")

    try:
        ast.parse(code)

        old_handler = signal.signal(signal.SIGALRM, timeout_handler)
        signal.alarm(CODE_EXEC_TIMEOUT)

        try:
            local_scope = {'plt': plt, 'np': np}
            exec(code, local_scope)
        finally:
            signal.alarm(0)
            signal.signal(signal.SIGALRM, old_handler)

        if plt.get_fignums():
            plt.savefig(buffer, format='png', bbox_inches='tight')
            buffer.seek(0)
            img = Image.open(buffer).convert("RGB")
            plt.close('all')
            return 1.0, img
        else:
            return 0.0, None

    except Exception:
        return 0.0, None
    finally:
        plt.close('all')


def load_image(img: Any) -> Optional[Image.Image]:
    """Convert various image formats to PIL Image."""
    if img is None:
        return None

    if isinstance(img, Image.Image):
        return img.convert("RGB")

    if isinstance(img, dict):
        if 'bytes' in img and img['bytes']:
            return Image.open(io.BytesIO(img['bytes'])).convert("RGB")
        if 'path' in img and img['path']:
            return Image.open(img['path']).convert("RGB")
        if 'images' in img and img['images']:
            return load_image(img['images'])
        return None

    if isinstance(img, str):
        try:
            return Image.open(img).convert("RGB")
        except:
            return None

    if isinstance(img, (list, tuple)) and len(img) > 0:
        return load_image(img[0])

    if isinstance(img, np.ndarray):
        if img.dtype == np.object_ or np.issubdtype(img.dtype, np.str_) or img.dtype.kind == 'U':
            return load_image(img.flatten()[0]) if img.size > 0 else None
        elif img.ndim >= 2 and img.shape[-1] in [1, 3, 4]:
            return Image.fromarray(img).convert("RGB")
        else:
            return load_image(img.flatten()[0]) if img.size > 0 else None

    return None


def clip_reward(generated_img: Image.Image, gt_image: Any) -> float:
    """Compute cosine similarity between generated image and ground truth image using CLIP."""
    if generated_img is None:
        return 0.0

    gt_img_pil = load_image(gt_image)
    if gt_img_pil is None:
        return 0.0

    model, processor = get_clip_model()
    if model is None:
        return 0.0

    try:
        inputs = processor(images=[generated_img, gt_img_pil], return_tensors="pt", padding=True)
        inputs = {k: v.to(model.device) for k, v in inputs.items()}

        with torch.no_grad():
            image_features = model.get_image_features(**inputs)

        image_features = image_features / image_features.norm(p=2, dim=-1, keepdim=True)
        similarity = torch.cosine_similarity(image_features[0].unsqueeze(0), image_features[1].unsqueeze(0))

        return max(0.0, similarity.item())
    except Exception as e:
        print(f"CLIP calculation failed: {e}")
        return 0.0


def compute_score(inputs: List[Dict[str, Any]]) -> List[Dict[str, float]]:
    results = []

    for i, item in enumerate(inputs):
        response = item.get("response", "")
        gt_image = item.get("images", None)

        result = {
            "overall": 0.0,
            "score_exec": 0.0,
            "score_clip": 0.0,
        }

        # Extract code
        code, language = extract_code(response)

        # Execution Reward
        score_exec, gen_image = execution_reward(code, language)
        result["score_exec"] = score_exec

        # CLIP Reward (only if execution succeeded)
        if gen_image is not None and gt_image is not None:
            result["score_clip"] = clip_reward(gen_image, gt_image)

        # Change weights HERE
        result["overall"] = 0.4 * result["score_exec"] + 0.6 * result["score_clip"]

        results.append(result)

    return results
