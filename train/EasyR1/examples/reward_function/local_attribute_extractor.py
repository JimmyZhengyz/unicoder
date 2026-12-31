# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Time-shared local GPU (CPU-offloaded) and OpenAI-compatible API extractors.

Ray assigns ``CUDA_VISIBLE_DEVICES=""`` to CPU-only reward actors
(``num_gpus=0``).  To run CLIP and Qwen2.5-3B-Instruct on GPU 0 during the
post-rollout window without claiming an extra GPU in Ray's resource pool,
``TimeSharedGPUWorker`` spawns a dedicated helper subprocess whose
``CUDA_VISIBLE_DEVICES`` is explicitly set from ``UNICODER_REWARD_GPU_DEVICE``
(default ``"0"``).  After every reward batch both models are moved back to CPU
RAM and ``torch.cuda.empty_cache()`` is invoked so FSDP/vLLM retains full VRAM.
"""

from __future__ import annotations

import ast
import atexit
import base64
import io
import json
import os
import re
import subprocess
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from examples.reward_function.symbolic_attributes import (
    ATTRIBUTE_KEYS,
    empty_attributes,
    normalize_color,
    normalize_text,
)


API_CALL_TIMEOUT = 30
MAX_CODE_CHARS_FOR_LLM = 6000


def build_three_domain_attribute_prompt(code: str, language: str) -> str:
    snippet = (code or "")[:MAX_CODE_CHARS_FOR_LLM]
    return (
        f"Analyze the following {language.upper()} visual-to-code snippet (Python Matplotlib, SVG, or HTML/CSS) "
        "and extract discrete visual attributes:\n"
        '1. "text": visible titles, axis labels, legends, headings, buttons, or text strings.\n'
        '2. "color": explicit hex colors (convert named colors to #RRGGBB, e.g., red -> #FF0000).\n'
        '3. "geometry": key coordinate limits, viewBox, figure size, or major width/height values.\n'
        '4. "structure": chart types (bar/line/scatter/pie), SVG primitives, or semantic HTML/CSS layout tags.\n\n'
        f"Code:\n{snippet}\n\n"
        'Return ONLY a compact JSON object with keys "text", "color", "geometry", "structure" '
        "(each a list of strings)."
    )


def parse_llm_attribute_json(response: str) -> dict[str, list[str]]:
    if not response:
        return empty_attributes()
    match = re.search(r"\{.*\}", response, re.DOTALL)
    if not match:
        return empty_attributes()
    raw = match.group(0)
    data: Any = None
    try:
        data = json.loads(raw)
    except json.JSONDecodeError:
        try:
            data = ast.literal_eval(raw)
        except Exception:
            cleaned = re.sub(r"'(\w+)'\s*:", r'"\1":', raw).replace("'", '"')
            try:
                data = json.loads(cleaned)
            except Exception:
                return empty_attributes()

    if not isinstance(data, dict):
        return empty_attributes()

    out = empty_attributes()
    for val in data.get("text", []) if isinstance(data.get("text"), list) else []:
        norm = normalize_text(val)
        if norm:
            out["text"].append(norm)
    for val in data.get("color", []) if isinstance(data.get("color"), list) else []:
        norm = normalize_color(val)
        if norm:
            out["color"].append(norm)
        elif str(val).strip():
            out["color"].append(str(val).upper().strip())
    for key in ("geometry", "structure"):
        items = data.get(key, [])
        if isinstance(items, list):
            for val in items:
                norm = normalize_text(val)
                if norm:
                    out[key].append(norm)
    return {k: sorted(set(v)) for k, v in out.items()}


def extract_attributes_batch_via_api(
    items: list[tuple[str, str]],
    max_parallel: int = 8,
) -> list[dict[str, list[str]]]:
    """Call an OpenAI-compatible endpoint (self-hosted vLLM or DashScope Bailian)."""
    if not items:
        return []

    api_key = os.getenv("ATTRIBUTE_API_KEY") or os.getenv("DASHSCOPE_API_KEY")
    base_url = os.getenv("ATTRIBUTE_API_BASE_URL")
    model_name = os.getenv("ATTRIBUTE_MODEL_NAME", "qwen2.5-3b-instruct")
    if not api_key or not base_url:
        print(
            "[AttributeExtractor] ATTRIBUTE_API_KEY or ATTRIBUTE_API_BASE_URL missing; "
            "returning empty API attributes."
        )
        return [empty_attributes() for _ in items]

    try:
        from openai import OpenAI
    except ImportError:
        print("[AttributeExtractor] openai package not installed; returning empty API attributes.")
        return [empty_attributes() for _ in items]

    def _call_one(item: tuple[str, str]) -> dict[str, list[str]]:
        code, lang = item
        prompt = build_three_domain_attribute_prompt(code, lang)
        client = OpenAI(api_key=api_key, base_url=base_url, timeout=API_CALL_TIMEOUT)
        for attempt in range(3):
            try:
                resp = client.chat.completions.create(
                    model=model_name,
                    messages=[
                        {
                            "role": "system",
                            "content": "Extract visual attributes from code and reply with valid JSON only.",
                        },
                        {"role": "user", "content": prompt},
                    ],
                    temperature=0.0,
                    max_tokens=512,
                )
                content = resp.choices[0].message.content or ""
                parsed = parse_llm_attribute_json(content)
                if any(parsed.values()) or attempt == 2:
                    return parsed
            except Exception as exc:
                if attempt == 2:
                    print(f"[AttributeExtractor] API failed after 3 attempts: {exc}")
        return empty_attributes()

    workers = max(1, min(max_parallel, len(items)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(executor.map(_call_one, items))


def _encode_pil_png_b64(img: Image.Image) -> str:
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


class TimeSharedGPUWorker:
    """Persistent GPU-visible subprocess serving batched CLIP and Qwen2.5-3B extraction.

    Models live in host CPU RAM between reward steps and move to GPU only during
    active inference calls, freeing VRAM before FSDP/vLLM resumes.
    """

    def __init__(
        self,
        gpu_device: str = "0",
        clip_model_path: Optional[str] = None,
        attr_model_path: Optional[str] = None,
        attr_batch_size: Optional[int] = None,
        clip_batch_size: int = 64,
    ) -> None:
        self.gpu_device = str(gpu_device)
        self.clip_model_path = clip_model_path
        self.attr_model_path = attr_model_path
        resolved_attr_bs = attr_batch_size if attr_batch_size is not None else int(os.getenv("UNICODER_ATTR_BATCH_SIZE", "64"))
        self.attr_batch_size = max(1, int(resolved_attr_bs))
        self.clip_batch_size = max(1, int(clip_batch_size))
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None

    def _ensure_started(self) -> subprocess.Popen[str]:
        if self._proc is not None and self._proc.poll() is None:
            return self._proc
        env = dict(os.environ)
        env["CUDA_VISIBLE_DEVICES"] = self.gpu_device
        env["TOKENIZERS_PARALLELISM"] = "false"
        # Ensure EasyR1 root is importable inside subprocess
        easyr1_root = str(Path(__file__).resolve().parents[2])
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{easyr1_root}{os.pathsep}{existing_pp}" if existing_pp else easyr1_root

        cmd = [
            sys.executable,
            "-u",
            "-m",
            "examples.reward_function.local_attribute_extractor",
            "--serve-stdio",
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=sys.stderr,
            text=True,
            bufsize=1,
            env=env,
        )
        atexit.register(self.close)
        return self._proc

    def _rpc(self, payload: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            proc = self._ensure_started()
            assert proc.stdin is not None and proc.stdout is not None
            proc.stdin.write(json.dumps(payload) + "\n")
            proc.stdin.flush()
            line = proc.stdout.readline()
            if not line:
                raise RuntimeError("TimeSharedGPUWorker exited unexpectedly")
            resp = json.loads(line)
            if not resp.get("ok"):
                raise RuntimeError(f"TimeSharedGPUWorker error: {resp.get('error')}")
            return resp

    def compute_clip_batch(self, pairs: list[tuple[Image.Image, Image.Image]]) -> list[float]:
        if not pairs:
            return []
        if os.getenv("UNICODER_SHARED_RGB") == "1":
            from examples.reward_function.clip_transport import shared_rgb

            with shared_rgb(pairs) as batch:
                if batch is not None:
                    reply = self._rpc({
                        "op": "clip_shared_rgb",
                        "model_path": self.clip_model_path or os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32"),
                        "batch_size": self.clip_batch_size,
                        "batch": batch,
                    })
                    if len(reply["scores"]) != len(pairs):
                        raise RuntimeError("Missing CLIP scores")
                    return [float(x) for x in reply["scores"]]
        encoded = [(_encode_pil_png_b64(gen), _encode_pil_png_b64(gt)) for gen, gt in pairs]
        resp = self._rpc(
            {
                "op": "clip_batch",
                "model_path": self.clip_model_path or os.getenv("CLIP_MODEL_NAME", "openai/clip-vit-base-patch32"),
                "batch_size": self.clip_batch_size,
                "pairs": encoded,
            }
        )
        return [float(x) for x in resp["scores"]]

    def extract_attributes_batch(self, items: list[tuple[str, str]]) -> list[dict[str, list[str]]]:
        if not items:
            return []
        model_path = self.attr_model_path or os.getenv("ATTRIBUTE_MODEL_PATH") or os.getenv("ATTRIBUTE_MODEL_NAME")
        if not model_path:
            return [empty_attributes() for _ in items]
        resp = self._rpc(
            {
                "op": "attr_batch",
                "model_path": model_path,
                "batch_size": self.attr_batch_size,
                "items": [{"code": code, "language": lang} for code, lang in items],
            }
        )
        return [dict(item) for item in resp["attributes"]]

    def offload(self) -> None:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                return
            try:
                assert self._proc.stdin is not None and self._proc.stdout is not None
                self._proc.stdin.write(json.dumps({"op": "offload"}) + "\n")
                self._proc.stdin.flush()
                self._proc.stdout.readline()
            except Exception:
                pass

    def close(self) -> None:
        with self._lock:
            if self._proc is None:
                return
            try:
                if self._proc.poll() is None and self._proc.stdin is not None:
                    self._proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                    self._proc.stdin.flush()
                    self._proc.wait(timeout=5)
            except Exception:
                try:
                    self._proc.terminate()
                except Exception:
                    pass
            finally:
                self._proc = None


class InProcessLocalExtractor:
    """Direct in-process CLIP + Qwen2.5-3B extractor with explicit CPU offloading."""

    def __init__(self, device: Optional[str] = None) -> None:
        import torch

        self.device = device or ("cuda:0" if torch.cuda.is_available() else "cpu")
        self._clip_model = None
        self._clip_processor = None
        self._clip_model_id: Optional[str] = None
        self._attr_model = None
        self._attr_tokenizer = None
        self._attr_model_id: Optional[str] = None

    def _ensure_clip(self, model_path: str) -> None:
        if self._clip_model is not None and self._clip_model_id == model_path:
            return
        from transformers import CLIPModel, CLIPProcessor

        local_only = Path(model_path).expanduser().exists() or os.getenv("TRANSFORMERS_OFFLINE", "").lower() in {"1", "true"}
        self._clip_model = CLIPModel.from_pretrained(model_path, local_files_only=local_only)
        self._clip_processor = CLIPProcessor.from_pretrained(model_path, local_files_only=local_only)
        self._clip_model.eval()
        self._clip_model_id = model_path

    def _ensure_attr(self, model_path: str) -> None:
        if self._attr_model is not None and self._attr_model_id == model_path:
            return
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        local_only = Path(model_path).expanduser().exists() or os.getenv("TRANSFORMERS_OFFLINE", "").lower() in {"1", "true"}
        self._attr_tokenizer = AutoTokenizer.from_pretrained(
            model_path, local_files_only=local_only, padding_side="left"
        )
        if self._attr_tokenizer.pad_token is None:
            self._attr_tokenizer.pad_token = self._attr_tokenizer.eos_token
        dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
        self._attr_model = AutoModelForCausalLM.from_pretrained(
            model_path, torch_dtype=dtype, local_files_only=local_only
        )
        self._attr_model.eval()
        self._attr_model_id = model_path

    def compute_clip_batch(
        self,
        pairs: list[tuple[Image.Image, Image.Image]],
        model_path: str,
        batch_size: int = 64,
    ) -> list[float]:
        import torch

        if not pairs:
            return []
        self._ensure_clip(model_path)
        if os.getenv('UNICODER_P16_CLIP_CACHE')=='1':
            from examples.reward_function.vision import score
            self._clip_model.to(self.device)
            try:
                return score(self._clip_model,self._clip_processor,pairs,self.device,"grid",True,32)
            finally:
                self.offload_clip()
        assert self._clip_model is not None and self._clip_processor is not None
        scores: list[float] = []
        self._clip_model.to(self.device)
        try:
            for start in range(0, len(pairs), batch_size):
                chunk = pairs[start : start + batch_size]
                gen_imgs = [p[0].convert("RGB") for p in chunk]
                gt_imgs = [p[1].convert("RGB") for p in chunk]
                inputs = self._clip_processor(images=gen_imgs + gt_imgs, return_tensors="pt", padding=True)
                inputs = {k: v.to(self.device) for k, v in inputs.items()}
                with torch.no_grad():
                    feats = self._clip_model.get_image_features(**inputs)
                if not isinstance(feats, torch.Tensor):
                    feats = getattr(feats, "image_embeds", None) or getattr(feats, "pooler_output", feats)
                feats = feats / feats.norm(p=2, dim=-1, keepdim=True).clamp(min=1e-8)
                half = len(chunk)
                sims = torch.cosine_similarity(feats[:half], feats[half:], dim=-1)
                scores.extend(max(0.0, float(v)) for v in sims.detach().cpu().tolist())
        finally:
            self.offload_clip()
        return scores

    def extract_attributes_batch(
        self,
        items: list[tuple[str, str]],
        model_path: str,
        batch_size: int = 8,
    ) -> list[dict[str, list[str]]]:
        import torch

        if not items:
            return []
        self._ensure_attr(model_path)
        assert self._attr_model is not None and self._attr_tokenizer is not None
        results: list[dict[str, list[str]]] = []
        self._attr_model.to(self.device)
        try:
            prompts = []
            for code, lang in items:
                messages = [
                    {
                        "role": "system",
                        "content": "Extract visual attributes from code and reply with valid JSON only.",
                    },
                    {"role": "user", "content": build_three_domain_attribute_prompt(code, lang)},
                ]
                prompts.append(
                    self._attr_tokenizer.apply_chat_template(
                        messages, tokenize=False, add_generation_prompt=True
                    )
                )
            max_in_len = int(os.getenv("UNICODER_ATTR_MAX_INPUT_TOKENS", "1536"))
            max_new_tok = int(os.getenv("UNICODER_ATTR_MAX_NEW_TOKENS", "160"))
            for start in range(0, len(prompts), batch_size):
                chunk = prompts[start : start + batch_size]
                enc = self._attr_tokenizer(
                    chunk, return_tensors="pt", padding=True, truncation=True, max_length=max_in_len
                )
                enc = {k: v.to(self.device) for k, v in enc.items()}
                input_len = enc["input_ids"].shape[1]
                with torch.inference_mode():
                    generated = self._attr_model.generate(
                        **enc,
                        max_new_tokens=max_new_tok,
                        do_sample=False,
                        pad_token_id=self._attr_tokenizer.pad_token_id,
                    )
                decoded = self._attr_tokenizer.batch_decode(
                    generated[:, input_len:], skip_special_tokens=True
                )
                for text in decoded:
                    results.append(parse_llm_attribute_json(text))
        finally:
            self.offload_attr()
        return results

    def offload_clip(self) -> None:
        import torch

        if self._clip_model is not None:
            self._clip_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def offload_attr(self) -> None:
        import torch

        if self._attr_model is not None:
            self._attr_model.to("cpu")
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def offload_all(self) -> None:
        self.offload_clip()
        self.offload_attr()


_GLOBAL_GPU_WORKER: Optional[TimeSharedGPUWorker] = None
_GLOBAL_GPU_LOCK = threading.Lock()


def get_time_shared_gpu_worker() -> TimeSharedGPUWorker:
    global _GLOBAL_GPU_WORKER
    if _GLOBAL_GPU_WORKER is None:
        with _GLOBAL_GPU_LOCK:
            if _GLOBAL_GPU_WORKER is None:
                _GLOBAL_GPU_WORKER = TimeSharedGPUWorker(
                    gpu_device=os.getenv("UNICODER_REWARD_GPU_DEVICE", "0"),
                    clip_model_path=os.getenv("CLIP_MODEL_NAME"),
                    attr_model_path=os.getenv("ATTRIBUTE_MODEL_PATH"),
                    attr_batch_size=int(os.getenv("UNICODER_ATTR_BATCH_SIZE", "64")),
                    clip_batch_size=int(os.getenv("UNICODER_CLIP_BATCH_SIZE", "64")),
                )
                devices=os.getenv("UNICODER_P16_ATTR_WORKERS","").split(",")
                if len(devices)>1:
                    from examples.reward_function.accelerated import ParallelFallback
                    origin=_GLOBAL_GPU_WORKER
                    if devices[0]!=origin.gpu_device or len(set(devices))!=len(devices) or any(not d.isdecimal() for d in devices):
                        raise ValueError("invalid attribute assignment")
                    copies=[origin]+[TimeSharedGPUWorker(d,origin.clip_model_path,origin.attr_model_path,origin.attr_batch_size,origin.clip_batch_size) for d in devices[1:]]
                    _GLOBAL_GPU_WORKER=ParallelFallback(copies,origin.attr_batch_size)
    return _GLOBAL_GPU_WORKER


def _serve_stdio() -> None:
    extractor = InProcessLocalExtractor()
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            req = json.loads(line)
            op = req.get("op")
            if op == "shutdown":
                extractor.offload_all()
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
                break
            elif op == "offload":
                extractor.offload_all()
                sys.stdout.write(json.dumps({"ok": True}) + "\n")
                sys.stdout.flush()
            elif op in ("clip_batch", "clip_shared_rgb"):
                if op == "clip_shared_rgb":
                    from examples.reward_function.clip_transport import read_shared_rgb

                    pairs = read_shared_rgb(req["batch"])
                else:
                    pairs = []
                    for gen_b64, gt_b64 in req["pairs"]:
                        gen_img = Image.open(io.BytesIO(base64.b64decode(gen_b64))).convert("RGB")
                        gt_img = Image.open(io.BytesIO(base64.b64decode(gt_b64))).convert("RGB")
                        pairs.append((gen_img, gt_img))
                scores = extractor.compute_clip_batch(
                    pairs,
                    model_path=req["model_path"],
                    batch_size=int(req.get("batch_size", 64)),
                )
                sys.stdout.write(json.dumps({"ok": True, "scores": scores}) + "\n")
                sys.stdout.flush()
            elif op == "attr_batch":
                items = [(it["code"], it["language"]) for it in req["items"]]
                attrs = extractor.extract_attributes_batch(
                    items,
                    model_path=req["model_path"],
                    batch_size=int(req.get("batch_size", 64)),
                )
                sys.stdout.write(json.dumps({"ok": True, "attributes": attrs}) + "\n")
                sys.stdout.flush()
            else:
                sys.stdout.write(json.dumps({"ok": False, "error": f"Unknown op: {op}"}) + "\n")
                sys.stdout.flush()
        except Exception as exc:
            sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}: {exc}"}) + "\n")
            sys.stdout.flush()


if __name__ == "__main__":
    if "--serve-stdio" in sys.argv:
        _serve_stdio()
