#!/usr/bin/env python3
# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Run the pinned Design2Code evaluator without mutating benchmark data."""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import json
import os
import shlex
import shutil
import signal
import sys
import tempfile
import types
from pathlib import Path
from typing import Any, Callable

from PIL import Image


VISUAL_SCORE_SHA256 = "be04fc266b8a992f224afd11771d1f9b7ff9a30eefb3a9f65e8c6762115d1f54"
BROKEN_BLOCK = """    for k, predict_blocks in enumerate(predict_blocks_list):
         if len(predict_blocks) == 0:
                print("[Warning] No detected blocks in: ", predict_img_list[k])
                final_clip_score = calculate_clip_similarity_with_blocks(predict_img_list[k], original_img, predict_blocks, original_blocks)
                return_score_list.append([0.0, 0.2 * final_clip_score, (0.0, 0.0, 0.0, 0.0, final_clip_score)])
                continue
            elif len(original_blocks) == 0:
                print("[Warning] No detected blocks in: ", original_img)
                final_clip_score = calculate_clip_similarity_with_blocks(predict_img_list[k], original_img, predict_blocks, original_blocks)
                return_score_list.append([0.0, 0.2 * final_clip_score, (0.0, 0.0, 0.0, 0.0, final_clip_score)])
                continue
"""
FIXED_BLOCK = """    for k, predict_blocks in enumerate(predict_blocks_list):
        if len(predict_blocks) == 0:
            print("[Warning] No detected blocks in: ", predict_img_list[k])
            final_clip_score = calculate_clip_similarity_with_blocks(predict_img_list[k], original_img, predict_blocks, original_blocks)
            return_score_list.append([0.0, 0.2 * final_clip_score, (0.0, 0.0, 0.0, 0.0, final_clip_score)])
            continue
        elif len(original_blocks) == 0:
            print("[Warning] No detected blocks in: ", original_img)
            final_clip_score = calculate_clip_similarity_with_blocks(predict_img_list[k], original_img, predict_blocks, original_blocks)
            return_score_list.append([0.0, 0.2 * final_clip_score, (0.0, 0.0, 0.0, 0.0, final_clip_score)])
            continue
"""

BENCHMARK_RUNTIME = {
    "design2code": {"viewport": (1280, 720), "network_disabled": False},
    "screenbench": {"viewport": (1920, 1080), "network_disabled": True},
}
METRIC_NAMES = ("block_match", "text", "position", "color", "clip")
COLOR_POOL_MODES = ("native", "segmented")
SCREENSHOT_MODES = ("full_page", "viewport")
OCR_FREE_TEXT_TAGS = (
    "p", "h1", "h2", "h3", "h4", "h5", "h6", "div", "span", "a", "b", "li",
    "table", "td", "th", "button", "footer", "header", "figcaption",
)
COLOR_POOL_CAPACITY = 4096


def find_text_owner_tag_indices(html_source: str) -> tuple[int, list[int]]:
    """Return (total_text_tags, sorted indices of text_tags that own non-empty text).

    A tag owns a NavigableString if it is the nearest ancestor in OCR_FREE_TEXT_TAGS
    (skipping HTML comments and non-rendered script/style blocks).
    """
    from bs4 import BeautifulSoup, Comment

    soup = BeautifulSoup(html_source, "html.parser")
    all_tags = soup.find_all(list(OCR_FREE_TEXT_TAGS))
    tag_to_idx = {id(tag): idx for idx, tag in enumerate(all_tags)}
    owners: set[int] = set()
    for node in soup.find_all(string=True):
        if isinstance(node, Comment):
            continue
        if not str(node).strip():
            continue
        parent = node.parent
        if getattr(parent, "name", None) in {"script", "style", "noscript", "template"}:
            continue
        cur = parent
        while cur is not None:
            idx = tag_to_idx.get(id(cur))
            if idx is not None:
                owners.add(idx)
                break
            cur = cur.parent
    return len(all_tags), sorted(owners)


def partition_owner_indices(owner_indices: list[int], chunk_size: int = COLOR_POOL_CAPACITY) -> list[list[int]]:
    """Partition text-owning tag indices into strictly disjoint <=4096 chunks."""
    if chunk_size <= 0 or chunk_size > COLOR_POOL_CAPACITY:
        raise ValueError(f"chunk_size must be in [1, {COLOR_POOL_CAPACITY}], got {chunk_size}")
    return [owner_indices[i : i + chunk_size] for i in range(0, len(owner_indices), chunk_size)]


def process_html_for_chunk(
    html_source: str,
    output_file_path: str | Path,
    active_indices: set[int],
    color_pool_cls: type,
    offset: int = 0,
) -> dict[str, int]:
    """Color only active_indices using a fresh stride-16 ColorPool; non-active tags get static #FFFFFF.

    Because #FFFFFF (255,255,255) never appears in stride-16 range(10, 251, 16) and does not shift
    under offset=50, non-active tags are strictly invisible to find_different_pixels and never collide.
    """
    from bs4 import BeautifulSoup

    if len(active_indices) > COLOR_POOL_CAPACITY:
        raise ValueError(f"active_indices ({len(active_indices)}) exceeds ColorPool capacity {COLOR_POOL_CAPACITY}")

    soup = BeautifulSoup(html_source, "html.parser")

    def update_style(element: Any, property_name: str, value: Any) -> None:
        important_value = f"{value} !important"
        styles = element.attrs.get("style", "").split(";")
        updated_styles = [s for s in styles if not s.strip().startswith(property_name) and len(s.strip()) > 0]
        updated_styles.append(f"{property_name}: {important_value}")
        element["style"] = "; ".join(updated_styles).strip()

    for element in soup.find_all(True):
        update_style(element, "background-color", "rgba(255, 255, 255, 0.0)")

    color_pool = color_pool_cls(offset)
    all_tags = soup.find_all(list(OCR_FREE_TEXT_TAGS))
    assigned = 0
    used_colors: set[str] = set()
    for idx, tag in enumerate(all_tags):
        if idx in active_indices:
            hex_color = color_pool.pop_color()
            used_colors.add(hex_color)
            update_style(tag, "color", f"#{hex_color}")
            assigned += 1
        else:
            update_style(tag, "color", "#FFFFFF")
        update_style(tag, "opacity", 1.0)

    Path(output_file_path).write_text(str(soup), encoding="utf-8")
    return {"total_tags": len(all_tags), "assigned": assigned, "unique_colors": len(used_colors)}


def _fast_find_different_pixels(image1_path: str, image2_path: str) -> Any:
    """Exact vectorized equivalent of ocr_free_utils.find_different_pixels (100x faster on 1920x6000 pages)."""
    import numpy as np

    with Image.open(image1_path) as im1, Image.open(image2_path) as im2:
        if im1.size != im2.size:
            return None
        a1 = np.asarray(im1.convert("RGB"), dtype=np.int16)
        a2 = np.asarray(im2.convert("RGB"), dtype=np.int16)
    shifted = (a1 + 50) % 256
    mask = np.all(np.abs(shifted - a2) <= 8, axis=-1)
    ys, xs = np.where(mask)
    if ys.size == 0:
        return None
    return np.column_stack((ys, xs))


def _fast_get_blocks_from_diff_pixels(
    ocr_module: Any, image_path: str, html_text_color_tree: list[Any], different_pixels: Any
) -> list[dict[str, Any]]:
    """Exact vectorized equivalent of ocr_free_utils.get_blocks_from_image_diff_pixels."""
    import cv2
    import numpy as np

    image = cv2.imread(image_path)
    if image is None or different_pixels is None or len(different_pixels) == 0:
        return []
    orig_image = cv2.imread(image_path.replace("_p.png", ".png"))
    x_w, y_w = image.shape[0], image.shape[1]
    ys = different_pixels[:, 0]
    xs = different_pixels[:, 1]
    diff_bgr = image[ys, xs].astype(np.int16)
    orig_bgr = orig_image[ys, xs] if orig_image is not None else None

    blocks: list[dict[str, Any]] = []
    for item in html_text_color_tree:
        try:
            hx = str(item[1]).lstrip("#")
            rgb = (int(hx[0:2], 16), int(hx[2:4], 16), int(hx[4:6], 16))
            bgr = np.array((rgb[2], rgb[1], rgb[0]), dtype=np.int16)
        except Exception:
            continue
        lower = np.clip(bgr - 4, 0, 255)
        upper = np.clip(bgr + 4, 0, 255)
        sel = np.all((diff_bgr >= lower) & (diff_bgr <= upper), axis=1)
        if not np.any(sel):
            continue
        sel_ys = ys[sel]
        sel_xs = xs[sel]
        x_min, x_max = int(sel_ys.min()), int(sel_ys.max())
        y_min, y_max = int(sel_xs.min()), int(sel_xs.max())
        if orig_bgr is not None:
            avg_bgr = np.mean(orig_bgr[sel], axis=0).astype(int)
            avg_color = (int(avg_bgr[2]), int(avg_bgr[1]), int(avg_bgr[0]))
        else:
            avg_color = ocr_module.average_color(image_path.replace("_p.png", ".png"), different_pixels[sel])
        blocks.append(
            {
                "text": str(item[0]).lower(),
                "bbox": (
                    y_min / y_w,
                    x_min / x_w,
                    (y_max - y_min + 1) / y_w,
                    (x_max - x_min + 1) / x_w,
                ),
                "color": avg_color,
            }
        )
    return blocks


def install_segmented_color_pool(ocr_module: Any) -> None:
    """Wrap ocr_free_utils.get_blocks_ocr_free with zero-collision segmented multi-pass coloring.

    When a page has <=4096 text_tags, delegates directly to the untouched upstream implementation
    (bit-for-bit identical). When >4096, partitions text-owning tags into disjoint <=4096 chunks,
    rendering each chunk with the exact original stride-16 ColorPool and merging extracted blocks.
    """
    orig_get_blocks = ocr_module.get_blocks_ocr_free
    ocr_dir = Path(ocr_module.__file__).resolve().parent
    ocr_module._segmented_error_count = 0

    def segmented_get_blocks_ocr_free(image_path: str) -> list[dict[str, Any]]:
        html_path, p_html, p_html_1, p_png, p_png_1 = ocr_module.get_itermediate_names(image_path)
        html_source = Path(html_path).read_text(encoding="utf-8", errors="replace")
        total_tags, owners = find_text_owner_tag_indices(html_source)
        if total_tags <= COLOR_POOL_CAPACITY:
            return orig_get_blocks(image_path)
        if not owners:
            return []

        chunks = partition_owner_indices(owners, COLOR_POOL_CAPACITY)
        all_blocks: list[dict[str, Any]] = []
        for chunk_idx, chunk in enumerate(chunks):
            active_set = set(chunk)
            process_html_for_chunk(html_source, p_html, active_set, ocr_module.ColorPool, offset=0)
            process_html_for_chunk(html_source, p_html_1, active_set, ocr_module.ColorPool, offset=50)
            ocr_module.os.system(f"python3 {ocr_dir}/screenshot_single.py --html {p_html} --png {p_png}")
            ocr_module.os.system(f"python3 {ocr_dir}/screenshot_single.py --html {p_html_1} --png {p_png_1}")
            try:
                different_pixels = _fast_find_different_pixels(p_png, p_png_1)
                if different_pixels is None:
                    continue
                tree = ocr_module.flatten_tree(ocr_module.extract_text_with_color(p_html))
                chunk_tree = [
                    item for item in tree
                    if isinstance(item, (tuple, list)) and len(item) >= 2 and str(item[1]).strip().lower() != "#ffffff"
                ]
                if not chunk_tree:
                    continue
                try:
                    blocks = _fast_get_blocks_from_diff_pixels(ocr_module, p_png, chunk_tree, different_pixels)
                    all_blocks.extend(blocks)
                except Exception as exc:
                    ocr_module._segmented_error_count += 1
                    print(
                        f"[Warning] segmented ColorPool chunk {chunk_idx} failed on {image_path}: "
                        f"{type(exc).__name__}: {exc}",
                        file=sys.stderr,
                    )
                    continue
            finally:
                ocr_module.os.system(f"rm {p_html} {p_png} {p_html_1} {p_png_1}")
        return all_blocks

    ocr_module.get_blocks_ocr_free = segmented_get_blocks_ocr_free


class MetricRecordTimeout(TimeoutError):
    """Raised when one benchmark record exceeds its wall-clock metric budget."""


class ScreenshotCaptureError(RuntimeError):
    """Raised when Chromium cannot capture a screenshot for a degenerate HTML page."""


def patch_visual_score_source(source: str) -> str:
    if source.count(BROKEN_BLOCK) != 1:
        raise RuntimeError("Design2Code visual_score indentation patch no longer applies exactly once")
    patched = source.replace(BROKEN_BLOCK, FIXED_BLOCK)
    compile(patched, "Design2Code/metrics/visual_score.py", "exec")
    return patched


def configure_process_environment() -> dict[str, Any]:
    # Preserve venv symlink (do not .resolve() into /usr/bin)
    python_dir = str(Path(os.path.abspath(sys.executable)).parent)
    os.environ["PATH"] = python_dir + os.pathsep + os.environ.get("PATH", "")
    native_value = os.environ.get("PLAYWRIGHT_NATIVE_RUNTIME")
    library_paths: list[str] = []
    if native_value:
        root = Path(native_value).expanduser().resolve()
        library_paths = [
            str(root / "lib"),
            str(root / "x86_64-conda-linux-gnu/sysroot/usr/lib64"),
        ]
        os.environ["LD_LIBRARY_PATH"] = os.pathsep.join(
            library_paths + ([os.environ["LD_LIBRARY_PATH"]] if os.environ.get("LD_LIBRARY_PATH") else [])
        )
    return {"python": sys.executable, "playwright_library_paths": library_paths}


def load_native_evaluator(
    source_root: Path,
    clip_weight: Path,
    system_handler: Callable[[str], int] | None = None,
    color_pool_mode: str = "native",
) -> tuple[Callable[[list[Any], bool], Any], Callable[[list[Any], bool], Any]]:
    if color_pool_mode not in COLOR_POOL_MODES:
        raise ValueError(f"Unsupported color_pool_mode: {color_pool_mode!r}")
    package_root = source_root.expanduser().resolve() / "Design2Code"
    visual_score = package_root / "metrics" / "visual_score.py"
    digest = hashlib.sha256(visual_score.read_bytes()).hexdigest()
    if digest != VISUAL_SCORE_SHA256:
        raise RuntimeError(f"visual_score.py sha256={digest}; expected {VISUAL_SCORE_SHA256}")
    sys.path.insert(0, str(source_root.expanduser().resolve()))
    import clip

    original_load = clip.load

    def pinned_load(name: str, *args: Any, **kwargs: Any):
        if name != "ViT-B/32":
            raise RuntimeError(f"Unexpected Design2Code CLIP model request: {name!r}")
        return original_load(str(clip_weight.expanduser().resolve()), *args, **kwargs)

    clip.load = pinned_load
    try:
        module_name = "Design2Code.metrics.visual_score"
        module = types.ModuleType(module_name)
        module.__file__ = str(visual_score)
        module.__package__ = "Design2Code.metrics"
        sys.modules[module_name] = module
        source = patch_visual_score_source(visual_score.read_text(encoding="utf-8"))
        exec(compile(source, str(visual_score), "exec"), module.__dict__)
    finally:
        clip.load = original_load
    if system_handler is not None:
        module.os = types.SimpleNamespace(system=system_handler)
        ocr_module = sys.modules.get("Design2Code.metrics.ocr_free_utils")
        if ocr_module is None:
            raise RuntimeError("Design2Code OCR-free metric module was not imported")
        ocr_module.os = types.SimpleNamespace(system=system_handler)
    if color_pool_mode == "segmented":
        ocr_module = sys.modules.get("Design2Code.metrics.ocr_free_utils")
        if ocr_module is None:
            raise RuntimeError("Design2Code OCR-free metric module was not imported")
        install_segmented_color_pool(ocr_module)
        module.get_blocks_ocr_free = ocr_module.get_blocks_ocr_free
    native_evaluator = module.visual_eval_v3_multi

    def non_destructive_evaluator(input_list: list[Any], debug: bool = False) -> Any:
        """Evaluate a fresh staged copy without the destructive dedup heuristics."""

        original_pre_process = module.pre_process
        module.pre_process = module.make_html
        try:
            return native_evaluator(input_list, debug)
        finally:
            module.pre_process = original_pre_process

    return native_evaluator, non_destructive_evaluator


class PlaywrightRenderer:
    """Reuse one pinned Chromium process while isolating every rendered page."""

    def __init__(self, viewport: tuple[int, int], network_disabled: bool, *, full_page: bool = True):
        self.viewport = viewport
        self.network_disabled = network_disabled
        self.full_page = full_page
        self._playwright = None
        self._browser = None
        self._timeout_error_type = None
        self.navigation_timeout_count = 0

    def __enter__(self) -> "PlaywrightRenderer":
        from playwright.sync_api import TimeoutError as PlaywrightTimeoutError, sync_playwright

        self._playwright = sync_playwright().start()
        self._browser = self._playwright.chromium.launch(headless=True)
        self._timeout_error_type = PlaywrightTimeoutError
        return self

    def __exit__(self, *args: Any) -> None:
        if self._browser is not None:
            self._browser.close()
        if self._playwright is not None:
            self._playwright.stop()

    def __call__(self, html: Path, output: Path) -> None:
        if self._browser is None:
            raise RuntimeError("PlaywrightRenderer must be entered before use")
        context = self._browser.new_context(
            viewport={"width": self.viewport[0], "height": self.viewport[1]}
        )
        try:
            page = context.new_page()
            if self.network_disabled:
                page.route(
                    "**/*",
                    lambda route: route.abort()
                    if route.request.url.startswith(("http://", "https://"))
                    else route.continue_(),
                )
            if self._timeout_error_type is None:
                from playwright.sync_api import TimeoutError as PlaywrightTimeoutError

                self._timeout_error_type = PlaywrightTimeoutError
            try:
                page.goto(html.resolve().as_uri(), timeout=60_000, wait_until="load")
            except self._timeout_error_type:
                ready_state = page.evaluate("document.readyState")
                if ready_state not in {"interactive", "complete"}:
                    raise
                page.evaluate("window.stop()")
                self.navigation_timeout_count += 1
            try:
                page.screenshot(path=str(output), full_page=self.full_page, animations="disabled", timeout=60_000)
            except Exception as err:
                if "Unable to capture screenshot" not in str(err):
                    raise
                if not self.full_page:
                    raise ScreenshotCaptureError(str(err)) from err
                try:
                    page.screenshot(path=str(output), full_page=False, animations="disabled", timeout=60_000)
                except Exception as err2:
                    if "Unable to capture screenshot" in str(err2):
                        raise ScreenshotCaptureError(str(err2)) from err2
                    raise
        finally:
            context.close()


def evaluator_system_handler(renderer: Callable[[Path, Path], None]) -> Callable[[str], int]:
    """Replace evaluator screenshot and cleanup subprocesses with safe calls."""

    def handle(command: str) -> int:
        parts = shlex.split(command)
        if (
            len(parts) == 6
            and parts[0] == "python3"
            and Path(parts[1]).name == "screenshot_single.py"
            and parts[2] == "--html"
            and parts[4] == "--png"
        ):
            renderer(Path(parts[3]), Path(parts[5]))
            return 0
        if len(parts) >= 2 and parts[0] == "rm":
            for value in parts[1:]:
                Path(value).unlink(missing_ok=True)
            return 0
        raise RuntimeError(f"Unexpected Design2Code system command: {command!r}")

    return handle


def evaluate_record(
    record: dict[str, Any],
    data_root: Path,
    prediction_root: Path,
    evaluator: Callable[[list[Any], bool], Any],
    *,
    fallback_evaluator: Callable[[list[Any], bool], Any] | None = None,
    raw_renderer: Callable[[Path, Path], None] | None = None,
) -> dict[str, Any]:
    prediction = prediction_root / record["prediction"]
    reference = data_root / record["ground_truth"]
    if not prediction.is_file() or not reference.is_file():
        raise FileNotFoundError(f"prediction={prediction} reference={reference}")
    try:
        raw, processed_prediction_is_white = evaluate_staged(
            prediction,
            reference,
            data_root,
            evaluator,
        )
    except (NotImplementedError, ScreenshotCaptureError) as exc:
        return metric_error_result(record["sample_id"], exc)
    preprocess_fallback = False
    if processed_prediction_is_white:
        if raw_renderer is None:
            raise RuntimeError(
                f"Design2Code preprocessing produced an all-white prediction for "
                f"{record['sample_id']}, but no raw renderer was provided to distinguish "
                "model output from evaluator corruption"
            )
        try:
            raw_prediction_is_white = render_raw_prediction(prediction, data_root, raw_renderer)
        except ScreenshotCaptureError as exc:
            return metric_error_result(record["sample_id"], exc)
        if raw_prediction_is_white:
            return {
                "sample_id": record["sample_id"],
                "metrics": {
                    "block_match": 0.0,
                    "text": 0.0,
                    "position": 0.0,
                    "color": 0.0,
                    "clip": 0.0,
                },
                "score": 0.0,
                "render_status": "all_white_prediction",
                "preprocess_fallback": False,
            }
        if fallback_evaluator is None:
            raise RuntimeError(
                f"Design2Code destructive preprocessing blanked visible prediction "
                f"{record['sample_id']}, but no non-destructive fallback is configured"
            )
        try:
            raw, fallback_prediction_is_white = evaluate_staged(
                prediction,
                reference,
                data_root,
                fallback_evaluator,
            )
        except (NotImplementedError, ScreenshotCaptureError) as exc:
            return metric_error_result(record["sample_id"], exc)
        if fallback_prediction_is_white:
            raise RuntimeError(
                f"Design2Code non-destructive fallback still rendered visible raw prediction "
                f"{record['sample_id']} as all white"
            )
        preprocess_fallback = True

    result = parse_native_result(record["sample_id"], raw)
    result["render_status"] = "ok"
    result["preprocess_fallback"] = preprocess_fallback
    return result


def metric_error_result(sample_id: str, exc: BaseException) -> dict[str, Any]:
    return {
        "sample_id": sample_id,
        "metrics": {name: 0.0 for name in METRIC_NAMES},
        "score": 0.0,
        "render_status": "metric_error",
        "preprocess_fallback": False,
        "metric_error": {
            "type": type(exc).__name__,
            "message": str(exc),
        },
    }


@contextlib.contextmanager
def metric_record_timeout(seconds: int):
    if seconds <= 0:
        yield
        return
    previous_handler = signal.getsignal(signal.SIGALRM)

    def raise_timeout(signum, frame):
        raise MetricRecordTimeout(f"metric record exceeded {seconds}s")

    signal.signal(signal.SIGALRM, raise_timeout)
    signal.alarm(seconds)
    try:
        yield
    finally:
        signal.alarm(0)
        signal.signal(signal.SIGALRM, previous_handler)


def evaluate_staged(
    prediction: Path,
    reference: Path,
    data_root: Path,
    evaluator: Callable[[list[Any], bool], Any],
) -> tuple[Any, bool]:
    with tempfile.TemporaryDirectory(prefix="qwen3vl-design2code-metric-") as directory:
        work = Path(directory)
        staged_prediction = work / "prediction.html"
        staged_reference = work / "reference.html"
        shutil.copy2(prediction, staged_prediction)
        shutil.copy2(reference, staged_reference)
        placeholder = data_root / "rick.jpg"
        if placeholder.is_file():
            shutil.copy2(placeholder, work / "rick.jpg")
        raw = evaluator([[str(staged_prediction)], str(staged_reference)], False)
        prediction_is_white = validate_rendered_screenshot(
            staged_prediction.with_suffix(".png"), allow_all_white=True
        )
        validate_rendered_screenshot(staged_reference.with_suffix(".png"))
    return raw, prediction_is_white


def render_raw_prediction(
    prediction: Path,
    data_root: Path,
    renderer: Callable[[Path, Path], None],
) -> bool:
    with tempfile.TemporaryDirectory(prefix="qwen3vl-design2code-raw-") as directory:
        work = Path(directory)
        staged_prediction = work / "prediction.html"
        rendered_prediction = work / "prediction.png"
        shutil.copy2(prediction, staged_prediction)
        placeholder = data_root / "rick.jpg"
        if placeholder.is_file():
            shutil.copy2(placeholder, work / "rick.jpg")
        renderer(staged_prediction, rendered_prediction)
        return validate_rendered_screenshot(rendered_prediction, allow_all_white=True)


def parse_native_result(sample_id: str, raw: Any) -> dict[str, Any]:
    if not isinstance(raw, list) or len(raw) != 1 or len(raw[0]) != 3:
        raise RuntimeError(f"Unexpected Design2Code evaluator result: {raw!r}")
    _, aggregate, components = raw[0]
    if len(components) != 5:
        raise RuntimeError(f"Unexpected Design2Code metric components: {components!r}")
    return {
        "sample_id": sample_id,
        "metrics": dict(
            zip(("block_match", "text", "position", "color", "clip"), map(float, components))
        ),
        "score": float(aggregate),
    }


def validate_rendered_screenshot(path: Path, *, allow_all_white: bool = False) -> bool:
    """Reject the blank-image fallback used by the pinned upstream renderer."""

    if not path.is_file():
        raise RuntimeError(f"Design2Code renderer did not create {path}")
    with Image.open(path) as image:
        rgb = image.convert("RGB")
        if rgb.width < 2 or rgb.height < 2:
            raise RuntimeError(f"Design2Code renderer produced invalid dimensions for {path}: {rgb.size}")
        is_all_white = all(channel == (255, 255) for channel in rgb.getextrema())
        if is_all_white and not allow_all_white:
            raise RuntimeError(
                f"Design2Code renderer produced an all-white fallback for {path}; "
                "check Chromium native libraries"
            )
        return is_all_white


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--prediction-dir", type=Path, required=True)
    parser.add_argument("--source-root", type=Path, default=os.environ.get("DESIGN2CODE_SOURCE_ROOT"))
    parser.add_argument("--clip-weight", type=Path, default=os.environ.get("DESIGN_CLIP_WEIGHT"))
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--benchmark", choices=tuple(BENCHMARK_RUNTIME), default="design2code")
    parser.add_argument("--viewport", type=int, nargs=2, metavar=("WIDTH", "HEIGHT"))
    parser.add_argument("--allow-partial", action="store_true")
    parser.add_argument("--shard-index", type=int, default=0)
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--record-timeout-seconds", type=int, default=0)
    parser.add_argument(
        "--color-pool-mode",
        choices=COLOR_POOL_MODES,
        default="native",
        help="native: frozen upstream 4096 ColorPool; segmented: diagnostic zero-collision multi-pass ColorPool",
    )
    parser.add_argument(
        "--screenshot-mode",
        choices=SCREENSHOT_MODES,
        default="full_page",
        help="full_page: frozen upstream full_page=True; viewport: diagnostic above-the-fold full_page=False",
    )
    return parser.parse_args()


def summarize_results(results: list[dict[str, Any]]) -> dict[str, Any]:
    means = {
        name: sum(result["metrics"][name] for result in results) / len(results)
        for name in METRIC_NAMES
    } if results else {name: 0.0 for name in METRIC_NAMES}
    return {
        "diagnostics": {
            "all_white_prediction_count": sum(
                result["render_status"] == "all_white_prediction" for result in results
            ),
            "metric_error_count": sum(bool(result.get("metric_error")) for result in results),
            "preprocess_fallback_count": sum(
                bool(result["preprocess_fallback"]) for result in results
            ),
            "navigation_timeout_fallback_count": sum(
                int(result.get("navigation_timeout_fallback_count", 0)) for result in results
            ),
        },
        "count": len(results),
        "means": means,
        "score": sum(result["score"] for result in results) / len(results) if results else 0.0,
    }


def progress_paths(output: Path) -> tuple[Path, Path]:
    return (
        output.with_suffix(output.suffix + ".progress.jsonl"),
        output.with_suffix(output.suffix + ".progress-config.json"),
    )


def ensure_progress_config(path: Path, payload: dict[str, Any]) -> None:
    if path.exists():
        existing = json.loads(path.read_text(encoding="utf-8"))
        if existing != payload:
            raise RuntimeError(f"Existing metric progress uses a different configuration: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    temporary.replace(path)


def load_progress(
    path: Path,
    expected_records: dict[int, dict[str, Any]],
) -> dict[int, dict[str, Any]]:
    if not path.exists():
        return {}
    results: dict[int, dict[str, Any]] = {}
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, start=1):
            result = json.loads(line)
            record_index = result.get("record_index")
            if not isinstance(record_index, int) or record_index not in expected_records:
                raise RuntimeError(f"Unexpected metric progress index at {path}:{line_number}")
            if record_index in results:
                raise RuntimeError(f"Duplicate metric progress index at {path}:{line_number}")
            if result.get("sample_id") != expected_records[record_index].get("sample_id"):
                raise RuntimeError(f"Metric progress sample mismatch at {path}:{line_number}")
            results[record_index] = result
    return results


def append_progress(path: Path, result: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(result, sort_keys=True) + "\n")
        stream.flush()
        os.fsync(stream.fileno())


def merge_shard_reports(reports: list[dict[str, Any]]) -> dict[str, Any]:
    """Merge modulo shards exactly, rejecting duplicates and incompatible runs."""

    if not reports:
        raise ValueError("No Design2Code metric shard reports were provided")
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
        "source_revision",
        "visual_score_sha256",
        "runtime_patch",
        "renderer",
    )
    indices: set[int] = set()
    results: list[dict[str, Any]] = []
    sample_ids: set[str] = set()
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
            "environment": {
                "merged_from_shards": [
                    {
                        "index": report["shard"]["index"],
                        "environment": report.get("environment", {}),
                    }
                    for report in sorted(reports, key=lambda report: report["shard"]["index"])
                ]
            },
            "shard": {
                "strategy": "merged_record_index_modulo",
                "num_shards": shard_count,
                "total_record_count": expected_count,
            },
            "results": results,
        }
    )
    merged.update(summarize_results(results))
    return merged


def main() -> int:
    args = parse_args()
    if args.source_root is None or args.clip_weight is None:
        raise ValueError("DESIGN2CODE_SOURCE_ROOT and DESIGN_CLIP_WEIGHT must be set")
    prediction_manifest = json.loads((args.prediction_dir / "manifest.json").read_text(encoding="utf-8"))
    if prediction_manifest.get("benchmark") != args.benchmark:
        raise RuntimeError(
            f"Prediction benchmark={prediction_manifest.get('benchmark')!r}; expected {args.benchmark!r}"
        )
    if prediction_manifest.get("missing") and not args.allow_partial:
        raise RuntimeError(f"Prediction manifest is incomplete: {len(prediction_manifest['missing'])} missing")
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
    environment = configure_process_environment()
    benchmark_runtime = BENCHMARK_RUNTIME[args.benchmark]
    viewport = tuple(args.viewport or benchmark_runtime["viewport"])
    if any(value <= 0 for value in viewport):
        raise ValueError(f"Invalid viewport: {viewport}")
    previous_cwd = Path.cwd()
    output = args.output.expanduser().resolve()
    progress_path, progress_config_path = progress_paths(output)
    full_page = args.screenshot_mode == "full_page"
    runtime_patch: dict[str, str] = {
        "metrics": "indentation-only patch required because the pinned upstream file does not compile",
        "renderer": "fail-closed in-process Playwright replacement for the upstream blank-image fallback",
        "preprocessing": (
            "raw-render audit; truly all-white predictions score zero, while samples made "
            "all-white only by destructive upstream preprocessing use a recorded "
            "non-destructive fallback"
        ),
    }
    if args.color_pool_mode != "native":
        runtime_patch["color_pool"] = (
            "diagnostic zero-collision segmented multi-pass ColorPool (<=4096 text-owning tags per pass)"
        )
    progress_config = {
        "schema_version": 1,
        "benchmark": args.benchmark,
        "source_revision": "7a575e4c33f417c4be5c64072b8f5798de0d0f99",
        "visual_score_sha256": VISUAL_SCORE_SHA256,
        "adapter_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "prediction_manifest_sha256": hashlib.sha256(
            (args.prediction_dir / "manifest.json").read_bytes()
        ).hexdigest(),
        "predictions_sha256": hashlib.sha256(
            (args.prediction_dir / "predictions.json").read_bytes()
        ).hexdigest(),
        "color_pool_mode": args.color_pool_mode,
        "renderer": {
            "viewport": list(viewport),
            "full_page": full_page,
            "network_disabled": benchmark_runtime["network_disabled"],
            "load_timeout_policy": "after 60s, stop only interactive/complete DOM; otherwise fail",
        },
        "shard": {
            "strategy": "record_index_modulo",
            "index": args.shard_index,
            "num_shards": args.num_shards,
            "total_record_count": len(records),
        },
    }
    ensure_progress_config(progress_config_path, progress_config)
    expected_records = {record_index: record for record_index, record in indexed_records}
    completed = load_progress(progress_path, expected_records)
    os.chdir(args.source_root.expanduser().resolve() / "Design2Code")
    try:
        with PlaywrightRenderer(viewport, benchmark_runtime["network_disabled"], full_page=full_page) as renderer:
            evaluator, fallback_evaluator = load_native_evaluator(
                args.source_root,
                args.clip_weight,
                system_handler=evaluator_system_handler(renderer),
                color_pool_mode=args.color_pool_mode,
            )
            results_by_index = dict(completed)
            for record_index, record in indexed_records:
                if record_index in results_by_index:
                    continue
                timeout_count_before = renderer.navigation_timeout_count
                try:
                    with metric_record_timeout(args.record_timeout_seconds):
                        result = evaluate_record(
                            record,
                            args.data_root,
                            args.prediction_dir,
                            evaluator,
                            fallback_evaluator=fallback_evaluator,
                            raw_renderer=renderer,
                        )
                except MetricRecordTimeout as exc:
                    result = metric_error_result(record["sample_id"], exc)
                result["record_index"] = record_index
                result["navigation_timeout_fallback_count"] = (
                    renderer.navigation_timeout_count - timeout_count_before
                )
                append_progress(progress_path, result)
                results_by_index[record_index] = result
            results = [results_by_index[record_index] for record_index, _ in indexed_records]
    finally:
        os.chdir(previous_cwd)
    report = {
        "schema_version": 1,
        "benchmark": args.benchmark,
        "source_revision": "7a575e4c33f417c4be5c64072b8f5798de0d0f99",
        "visual_score_sha256": VISUAL_SCORE_SHA256,
        "runtime_patch": runtime_patch,
        "renderer": {
            "viewport": list(viewport),
            "full_page": full_page,
            "network_disabled": benchmark_runtime["network_disabled"],
            "load_timeout_policy": (
                "after 60s, stop only an interactive/complete DOM and record the fallback; "
                "otherwise fail"
            ),
        },
        "environment": environment,
        "shard": {
            "strategy": "record_index_modulo",
            "index": args.shard_index,
            "num_shards": args.num_shards,
            "total_record_count": len(records),
        },
        "results": results,
    }
    report.update(summarize_results(results))
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({key: report[key] for key in ("benchmark", "count", "means", "score")}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
