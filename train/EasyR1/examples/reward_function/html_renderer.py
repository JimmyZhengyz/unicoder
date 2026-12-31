# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Three-domain visual blank detection and persistent Playwright HTML renderer pool.

Uses dedicated ``subprocess.Popen`` stdio workers rather than
``multiprocessing.spawn`` so it works reliably inside Ray worker actors,
``python -c`` invocations, and interactive shells without re-importing ``__main__``.
"""

from __future__ import annotations

import atexit
import base64
import io
import json
import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import Counter
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

import numpy as np
from PIL import Image


HTML_FENCE_RE = re.compile(r"```(?:html|htm)\s*(.*?)\s*```", re.IGNORECASE | re.DOTALL)
HTML_CONTENT_TAG_RE = re.compile(
    r"<(?:body|div|main|section|article|header|footer|nav|table|form|p|h[1-6]|ul|ol|canvas|svg|img|button|span|a)\b",
    re.IGNORECASE,
)


def is_non_blank_image(
    image: Optional[Image.Image],
    min_std: float = 1.5,
    min_non_bg_ratio: float = 0.001,
) -> bool:
    """Return True if an image contains meaningful non-uniform visual content."""
    if image is None:
        return False
    rgb = image.convert("RGB")
    if rgb.width < 2 or rgb.height < 2:
        return False
    if max(rgb.width, rgb.height) > 320:
        scale = 320.0 / max(rgb.width, rgb.height)
        rgb = rgb.resize(
            (max(2, int(rgb.width * scale)), max(2, int(rgb.height * scale))),
            Image.Resampling.BILINEAR,
        )
    arr = np.asarray(rgb, dtype=np.float32)
    if float(arr.std()) < min_std:
        return False
    corners = np.stack([arr[0, 0], arr[0, -1], arr[-1, 0], arr[-1, -1]], axis=0)
    bg = np.median(corners, axis=0)
    diff = np.max(np.abs(arr - bg[None, None, :]), axis=-1)
    non_bg_ratio = float(np.mean(diff > 12.0))
    return non_bg_ratio >= min_non_bg_ratio


def check_html_completeness(html: str) -> tuple[bool, list[str]]:
    """Gate truncated, empty, unclosed, or repetition-degenerated HTML before rendering."""
    reasons: list[str] = []
    text = (html or "").strip()
    if len(text) < 20:
        return False, ["empty_or_too_short"]

    lower = text.lower()
    has_html_open = "<html" in lower
    has_html_close = "</html>" in lower
    has_body_open = "<body" in lower
    has_body_close = "</body>" in lower
    has_style_open = "<style" in lower
    has_style_close = "</style>" in lower
    has_script_open = "<script" in lower
    has_script_close = "</script>" in lower

    if has_html_open and not has_html_close:
        reasons.append("missing_html_close")
    if has_body_open and not has_body_close:
        reasons.append("missing_body_close")
    if has_html_open and not has_body_open:
        reasons.append("missing_body_open")
    if has_style_open and not has_style_close:
        reasons.append("missing_style_close")
    if has_script_open and not has_script_close:
        reasons.append("missing_script_close")
    if not HTML_CONTENT_TAG_RE.search(text):
        reasons.append("missing_content_tags")

    nontrivial_lines = [line.strip() for line in text.splitlines() if len(line.strip()) >= 20]
    if len(nontrivial_lines) >= 20:
        max_consecutive = 1
        current_run = 1
        for idx in range(1, len(nontrivial_lines)):
            if nontrivial_lines[idx] == nontrivial_lines[idx - 1]:
                current_run += 1
                if current_run > max_consecutive:
                    max_consecutive = current_run
            else:
                current_run = 1
        if max_consecutive >= 12:
            reasons.append("excessive_consecutive_identical_lines")
        most_common_count = Counter(nontrivial_lines).most_common(1)[0][1]
        if most_common_count >= 20 and (most_common_count / len(nontrivial_lines)) > 0.45:
            reasons.append("excessive_repeated_nontrivial_lines")

    return len(reasons) == 0, reasons


def _find_chromium_binary() -> Optional[str]:
    explicit = os.getenv("UNICODER_CHROMIUM_PATH")
    if explicit and Path(explicit).is_file():
        return explicit
    for candidate in ("chromium", "chromium-browser", "google-chrome", "google-chrome-stable"):
        resolved = shutil.which(candidate)
        if resolved:
            return resolved
    pw_root = os.getenv("PLAYWRIGHT_BROWSERS_PATH")
    if pw_root and Path(pw_root).is_dir():
        for pattern in ("chromium-*/chrome-linux/chrome", "chromium_headless_shell-*/chrome-linux/headless_shell"):
            matches = sorted(Path(pw_root).glob(pattern), reverse=True)
            if matches and matches[0].is_file():
                return str(matches[0])
    return None


def _render_html_cli_fallback(
    html_code: str,
    viewport_width: int,
    viewport_height: int,
    timeout_s: int,
) -> tuple[Optional[Image.Image], str]:
    browser = _find_chromium_binary()
    if not browser:
        return None, "no_playwright_or_chromium_available"
    with tempfile.TemporaryDirectory(prefix="unicoder-html-render-") as tmpdir:
        root = Path(tmpdir)
        page_path = root / "index.html"
        out_path = root / "render.png"
        profile_dir = root / "profile"
        page_path.write_text(html_code, encoding="utf-8")
        cmd = [
            browser,
            "--headless=new",
            "--no-sandbox",
            "--disable-gpu",
            "--disable-dev-shm-usage",
            "--disable-background-networking",
            "--disable-default-apps",
            "--disable-extensions",
            "--hide-scrollbars",
            "--host-resolver-rules=MAP * 0.0.0.0, EXCLUDE localhost",
            f"--user-data-dir={profile_dir}",
            f"--window-size={viewport_width},{viewport_height}",
            f"--screenshot={out_path}",
            page_path.as_uri(),
        ]
        try:
            subprocess.run(
                cmd,
                check=True,
                timeout=timeout_s,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
            )
            if not out_path.is_file() or out_path.stat().st_size == 0:
                return None, "empty_screenshot"
            with Image.open(out_path) as img:
                return img.convert("RGB"), ""
        except Exception as exc:
            return None, f"cli_render_failed:{type(exc).__name__}"


class _PlaywrightStdioWorker:
    """One persistent Chromium subprocess serving JSONL render RPCs over stdio."""

    def __init__(self, width: int, height: int, timeout_s: int, recycle_after: int) -> None:
        self.width = width
        self.height = height
        self.timeout_s = timeout_s
        self.recycle_after = recycle_after
        self._lock = threading.Lock()
        self._proc: Optional[subprocess.Popen[str]] = None

    def start(self) -> tuple[bool, str]:
        env = dict(os.environ)
        easyr1_root = str(Path(__file__).resolve().parents[2])
        existing_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{easyr1_root}{os.pathsep}{existing_pp}" if existing_pp else easyr1_root
        cmd = [
            sys.executable,
            "-u",
            "-m",
            "examples.reward_function.html_renderer",
            "--serve-stdio",
            str(self.width),
            str(self.height),
            str(self.timeout_s * 1000),
            str(self.recycle_after),
        ]
        self._proc = subprocess.Popen(
            cmd,
            stdin=subprocess.PIPE,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            bufsize=1,
            env=env,
        )
        assert self._proc.stdout is not None
        ready_line = self._proc.stdout.readline()
        if not ready_line:
            err = self._proc.stderr.read() if self._proc.stderr else ""
            self.close()
            return False, (err.strip().splitlines()[-1] if err.strip() else "worker_exited_on_start")
        try:
            msg = json.loads(ready_line)
        except json.JSONDecodeError:
            self.close()
            return False, f"invalid_ready_message:{ready_line[:120]}"
        if not msg.get("ok"):
            self.close()
            return False, str(msg.get("error", "init_failed"))
        return True, "ok"

    def render(self, html_code: str) -> tuple[Optional[Image.Image], str]:
        with self._lock:
            if self._proc is None or self._proc.poll() is not None:
                ok, err = self.start()
                if not ok:
                    return None, err
            assert self._proc is not None and self._proc.stdin is not None and self._proc.stdout is not None
            try:
                self._proc.stdin.write(json.dumps({"op": "render", "html": html_code}) + "\n")
                self._proc.stdin.flush()
                line = self._proc.stdout.readline()
                if not line:
                    self.close()
                    return None, "worker_eof"
                resp = json.loads(line)
                if not resp.get("ok"):
                    return None, str(resp.get("error", "render_failed"))
                raw = base64.b64decode(resp["png_b64"])
                with Image.open(io.BytesIO(raw)) as img:
                    rendered = img.convert("RGB")
                if "roles" in resp:
                    rendered.info["owner_roles"] = resp["roles"]
                if resp.get("web_view"):
                    rendered.info["web_view"]=resp["web_view"]
                return rendered, ""
            except Exception as exc:
                self.close()
                return None, f"rpc_error:{type(exc).__name__}"

    def close(self) -> None:
        if self._proc is None:
            return
        try:
            if self._proc.poll() is None and self._proc.stdin is not None:
                self._proc.stdin.write(json.dumps({"op": "shutdown"}) + "\n")
                self._proc.stdin.flush()
                self._proc.wait(timeout=3)
        except Exception:
            try:
                self._proc.terminate()
            except Exception:
                pass
        finally:
            self._proc = None


class PersistentPlaywrightPool:
    """Thread-safe pool of persistent Playwright Chromium stdio worker subprocesses."""

    def __init__(
        self,
        num_workers: int = 4,
        viewport_width: int = 1280,
        viewport_height: int = 720,
        timeout_s: int = 8,
        recycle_after: int = 200,
    ) -> None:
        self.num_workers = max(1, int(num_workers))
        self.viewport_width = viewport_width
        self.viewport_height = viewport_height
        self.timeout_s = timeout_s
        self.recycle_after = recycle_after
        self._init_lock = threading.Lock()
        self._initialized = False
        self._playwright_available = False
        self._workers: list[_PlaywrightStdioWorker] = []

    def _ensure_started(self) -> None:
        if self._initialized:
            return
        with self._init_lock:
            if self._initialized:
                return
            started: list[_PlaywrightStdioWorker] = []
            for _ in range(self.num_workers):
                worker = _PlaywrightStdioWorker(
                    width=self.viewport_width,
                    height=self.viewport_height,
                    timeout_s=self.timeout_s,
                    recycle_after=self.recycle_after,
                )
                ok, detail = worker.start()
                if not ok:
                    for w in started:
                        w.close()
                    self._workers = []
                    self._playwright_available = False
                    self._initialized = True
                    print(f"[HTMLRenderer] Persistent Playwright unavailable ({detail}); using CLI fallback.")
                    return
                started.append(worker)
            self._workers = started
            self._playwright_available = True
            self._initialized = True
            atexit.register(self.close)

    def render_many(self, html_items: list[str]) -> list[tuple[Optional[Image.Image], str]]:
        if not html_items:
            return []
        self._ensure_started()
        if not self._playwright_available:
            with ThreadPoolExecutor(max_workers=self.num_workers) as executor:
                return list(
                    executor.map(
                        lambda code: _render_html_cli_fallback(
                            code, self.viewport_width, self.viewport_height, self.timeout_s
                        ),
                        html_items,
                    )
                )

        def _dispatch(pair: tuple[int, str]) -> tuple[Optional[Image.Image], str]:
            idx, html_code = pair
            worker = self._workers[idx % len(self._workers)]
            return worker.render(html_code)

        with ThreadPoolExecutor(max_workers=len(self._workers)) as executor:
            return list(executor.map(_dispatch, enumerate(html_items)))

    def close(self) -> None:
        with self._init_lock:
            for worker in self._workers:
                worker.close()
            self._workers = []
            self._initialized = False
            self._playwright_available = False


_GLOBAL_HTML_POOL: Optional[PersistentPlaywrightPool] = None
_GLOBAL_HTML_POOL_LOCK = threading.Lock()


def get_html_pool() -> PersistentPlaywrightPool:
    global _GLOBAL_HTML_POOL
    if _GLOBAL_HTML_POOL is None:
        with _GLOBAL_HTML_POOL_LOCK:
            if _GLOBAL_HTML_POOL is None:
                workers = int(os.getenv("UNICODER_HTML_RENDER_WORKERS", "4"))
                timeout_s = int(os.getenv("UNICODER_HTML_RENDER_TIMEOUT", "8"))
                width = int(os.getenv("UNICODER_HTML_VIEWPORT_WIDTH", "1280"))
                height = int(os.getenv("UNICODER_HTML_VIEWPORT_HEIGHT", "720"))
                _GLOBAL_HTML_POOL = PersistentPlaywrightPool(
                    num_workers=workers,
                    viewport_width=width,
                    viewport_height=height,
                    timeout_s=timeout_s,
                )
    return _GLOBAL_HTML_POOL


def render_html_batch(
    html_items: list[str],
    require_complete: bool = True,
    require_non_blank: bool = True,
    pool: Optional[PersistentPlaywrightPool] = None,
) -> list[tuple[float, Optional[Image.Image], dict[str, Any]]]:
    """Validate and render a batch of HTML snippets, returning (score_exec, image, meta)."""
    outputs: list[tuple[float, Optional[Image.Image], dict[str, Any]]] = []
    valid_indices: list[int] = []
    valid_htmls: list[str] = []

    for idx, html_code in enumerate(html_items):
        if require_complete:
            ok, reasons = check_html_completeness(html_code)
            if not ok:
                outputs.append((0.0, None, {"status": "incomplete_html", "reasons": reasons}))
                continue
        outputs.append((0.0, None, {"status": "pending"}))
        valid_indices.append(idx)
        valid_htmls.append(html_code)

    if not valid_htmls:
        return outputs

    active_pool = pool or get_html_pool()
    rendered = active_pool.render_many(valid_htmls)
    for idx, (img, err) in zip(valid_indices, rendered):
        if img is None:
            outputs[idx] = (0.0, None, {"status": "render_error", "error": err})
            continue
        if require_non_blank and not is_non_blank_image(img):
            outputs[idx] = (0.0, None, {"status": "blank_render", "reasons": ["all_white_or_blank"]})
            continue
        outputs[idx] = (1.0, img, {"status": "ok"})
    return outputs


def _serve_stdio_main(width: int, height: int, timeout_ms: int, recycle_after: int) -> None:
    try:
        from playwright.sync_api import sync_playwright
    except Exception as exc:
        sys.stdout.write(json.dumps({"ok": False, "error": f"playwright_import_failed:{exc}"}) + "\n")
        sys.stdout.flush()
        return

    playwright_ctx = None
    browser = None
    context = None
    renders_since_recycle = 0

    def _stop() -> None:
        nonlocal playwright_ctx, browser, context
        for obj in (context, browser):
            if obj is not None:
                try:
                    obj.close()
                except Exception:
                    pass
        if playwright_ctx is not None:
            try:
                playwright_ctx.stop()
            except Exception:
                pass
        context = None
        browser = None
        playwright_ctx = None

    def _start() -> None:
        nonlocal playwright_ctx, browser, context, renders_since_recycle
        _stop()
        playwright_ctx = sync_playwright().start()
        launch_kwargs: dict[str, Any] = {
            "headless": True,
            "args": [
                "--no-sandbox",
                "--disable-gpu",
                "--disable-dev-shm-usage",
                "--disable-background-networking",
                "--disable-default-apps",
                "--disable-extensions",
                "--hide-scrollbars",
            ],
        }
        executable_path = os.getenv("UNICODER_CHROMIUM_PATH")
        if executable_path and Path(executable_path).is_file():
            launch_kwargs["executable_path"] = executable_path
        browser = playwright_ctx.chromium.launch(**launch_kwargs)
        context = browser.new_context(
            viewport={"width": width, "height": height},
            java_script_enabled=os.getenv("UNICODER_RENDER_ISOLATION") != "1",
            ignore_https_errors=True,
        )

        def _block_external(route: Any) -> None:
            url = route.request.url
            if url.startswith(("http://", "https://")) or (
                os.getenv("UNICODER_RENDER_ISOLATION") == "1" and not url.startswith(("about:", "data:"))
            ):
                route.abort()
            else:
                route.continue_()

        context.route("**/*", _block_external)
        renders_since_recycle = 0

    try:
        _start()
        sys.stdout.write(json.dumps({"ok": True}) + "\n")
        sys.stdout.flush()
    except Exception as exc:
        _stop()
        sys.stdout.write(json.dumps({"ok": False, "error": f"chromium_launch_failed:{exc}"}) + "\n")
        sys.stdout.flush()
        return

    try:
        for line in sys.stdin:
            line = line.strip()
            if not line:
                continue
            req = json.loads(line)
            if req.get("op") == "shutdown":
                break
            html_code = str(req.get("html", ""))
            page = None
            try:
                if renders_since_recycle >= recycle_after or context is None:
                    _start()
                assert context is not None
                page = context.new_page()
                page.set_default_timeout(timeout_ms)
                page.set_content(html_code, wait_until="load", timeout=timeout_ms)
                page.wait_for_timeout(120)
                png_bytes = page.screenshot(type="png", full_page=False, timeout=timeout_ms)
                renders_since_recycle += 1
                b64 = base64.b64encode(png_bytes).decode("ascii")
                reply = {"ok": True, "png_b64": b64}
                if os.getenv("UNICODER_CAPTURE_ROLES") == "1":
                    from examples.reward_function.element_recall import DOM_QUERY, html_roles
                    reply["roles"] = html_roles(page.evaluate(DOM_QUERY))
                    from examples.reward_function.web_position import DOM_FACTS
                    try:
                        view=page.evaluate(DOM_FACTS)
                        view.pop("det",None)
                        reply["web_view"]=view
                    except Exception:
                        reply["web_view"]=None
                sys.stdout.write(json.dumps(reply) + "\n")
                sys.stdout.flush()
            except Exception as exc:
                sys.stdout.write(json.dumps({"ok": False, "error": f"{type(exc).__name__}:{exc}"}) + "\n")
                sys.stdout.flush()
                try:
                    _start()
                except Exception:
                    pass
            finally:
                if page is not None:
                    try:
                        page.close()
                    except Exception:
                        pass
    finally:
        _stop()


if __name__ == "__main__":
    if len(sys.argv) >= 6 and sys.argv[1] == "--serve-stdio":
        _serve_stdio_main(
            width=int(sys.argv[2]),
            height=int(sys.argv[3]),
            timeout_ms=int(sys.argv[4]),
            recycle_after=int(sys.argv[5]),
        )
