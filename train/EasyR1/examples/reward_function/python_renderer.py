# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Isolated subprocess Matplotlib/Python chart renderer for RL reward computation."""

from __future__ import annotations

import ast
import io
import json
import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Optional

from PIL import Image

from examples.reward_function.html_renderer import is_non_blank_image


_CHILD_RUNNER = r"""
import logging
import os
import sys
from pathlib import Path

os.environ["MPLBACKEND"] = "Agg"
logging.getLogger("matplotlib").setLevel(logging.ERROR)
logging.getLogger("matplotlib.font_manager").setLevel(logging.ERROR)

import warnings
warnings.filterwarnings("ignore")

import matplotlib
matplotlib.use("Agg")
import matplotlib.figure
import matplotlib.pyplot as plt
import numpy as np

code_path = Path(sys.argv[1])
out_png = Path(sys.argv[2])
work_dir = out_png.parent
os.chdir(work_dir)

captured = {"saved": False}
_bbox = None if os.getenv("UNICODER_CHART_CANVAS") == "1" else "tight"
_orig_plt_savefig = plt.savefig
_orig_fig_savefig = matplotlib.figure.Figure.savefig
_orig_close = plt.close

def _capture_fig(fig=None):
    try:
        if fig is not None:
            _orig_fig_savefig(fig, str(out_png), format="png", bbox_inches=_bbox)
            captured["saved"] = True
        elif plt.get_fignums():
            _orig_plt_savefig(str(out_png), format="png", bbox_inches=_bbox)
            captured["saved"] = True
    except Exception:
        pass

def _wrapped_plt_savefig(*args, **kwargs):
    _capture_fig(None)
    return None

def _wrapped_fig_savefig(self, *args, **kwargs):
    _capture_fig(self)
    return None

def _wrapped_close(*args, **kwargs):
    if not captured["saved"] and plt.get_fignums():
        _capture_fig(None)
    return _orig_close(*args, **kwargs)

plt.show = lambda *args, **kwargs: None
plt.savefig = _wrapped_plt_savefig
matplotlib.figure.Figure.savefig = _wrapped_fig_savefig
plt.close = _wrapped_close

code = code_path.read_text(encoding="utf-8")
if os.getenv("UNICODER_CAPTURE_ROLES") == "1":
    import json
    from examples.reward_function.element_recall import chart_roles
    _original_capture = _capture_fig

    def _capture_fig(fig=None):
        _original_capture(fig)
        if plt.get_fignums():
            f = fig if fig is not None else plt.gcf()
            f.canvas.draw()
            (work_dir / "roles.json").write_text(json.dumps(chart_roles(f)))

    if os.getenv("UNICODER_RENDER_ISOLATION") == "1":
        from training_isolation import restrict
        restrict(str(work_dir))
namespace = {"__name__": "__main__", "plt": plt, "np": np}
exec(compile(code, str(code_path), "exec"), namespace)

if not out_png.is_file() or out_png.stat().st_size == 0:
    if plt.get_fignums():
        _orig_plt_savefig(str(out_png), format="png", bbox_inches=_bbox)
if os.getenv("UNICODER_CAPTURE_ROLES") == "1" and plt.get_fignums() and not (work_dir / "roles.json").exists():
    _capture_fig(plt.gcf())
"""


_SHARED_MPLCONFIGDIR: Optional[Path] = None


def _get_shared_mplconfigdir() -> Path:
    """Reuse a single pre-warmed Matplotlib font cache across renders (10x faster)."""
    global _SHARED_MPLCONFIGDIR
    if _SHARED_MPLCONFIGDIR is None:
        env_dir = os.environ.get("MPLCONFIGDIR")
        if env_dir:
            cache = Path(env_dir).expanduser().resolve()
        else:
            cache = Path(tempfile.gettempdir()) / f"unicoder-mplcache-{os.getuid()}"
        cache.mkdir(parents=True, exist_ok=True)
        # Pre-warm fontlist once in the parent so child workers never race rebuilding it.
        if not list(cache.glob("fontlist-*.json")):
            env = dict(os.environ)
            env["MPLBACKEND"] = "Agg"
            env["MPLCONFIGDIR"] = str(cache)
            try:
                subprocess.run(
                    [sys.executable, "-c", "import matplotlib; matplotlib.use('Agg'); import matplotlib.font_manager"],
                    env=env,
                    stdout=subprocess.DEVNULL,
                    stderr=subprocess.DEVNULL,
                    timeout=30,
                )
            except Exception:
                pass
        _SHARED_MPLCONFIGDIR = cache
    return _SHARED_MPLCONFIGDIR


def render_python_single(
    code: str,
    timeout_s: int = 10,
    require_non_blank: bool = True,
) -> tuple[float, Optional[Image.Image], dict[str, Any]]:
    """Execute Matplotlib/Python code inside an isolated subprocess and capture PNG."""
    snippet = (code or "").strip()
    if not snippet:
        return 0.0, None, {"status": "empty_code"}
    try:
        ast.parse(snippet)
    except SyntaxError as exc:
        return 0.0, None, {"status": "syntax_error", "error": str(exc)}

    mpl_cache = _get_shared_mplconfigdir()
    with tempfile.TemporaryDirectory(prefix="unicoder-py-render-") as tmpdir:
        root = Path(tmpdir)
        code_file = root / "chart.py"
        out_png = root / "render.png"
        code_file.write_text(snippet, encoding="utf-8")

        env = dict(os.environ)
        env["MPLBACKEND"] = "Agg"
        env["MPLCONFIGDIR"] = str(mpl_cache)
        env["PYTHONWARNINGS"] = "ignore"
        if os.getenv("UNICODER_RENDER_ISOLATION") == "1":
            env = {k: v for k, v in env.items() if k in {
                "PATH", "PYTHONPATH", "PYTHONWARNINGS", "PYTHONDONTWRITEBYTECODE",
                "MPLBACKEND", "MPLCONFIGDIR", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
                "OMP_NUM_THREADS", "UNICODER_RENDER_ISOLATION", "UNICODER_CAPTURE_ROLES", "UNICODER_CHART_CANVAS",
            }}
            env.update(HOME=tmpdir, TMPDIR=tmpdir, CUDA_VISIBLE_DEVICES="")

        try:
            proc = subprocess.run(
                [sys.executable, "-c", _CHILD_RUNNER, str(code_file), str(out_png)],
                cwd=root,
                env=env,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.PIPE,
                text=True,
                timeout=timeout_s,
            )
        except subprocess.TimeoutExpired:
            return 0.0, None, {"status": "timeout"}
        except Exception as exc:
            return 0.0, None, {"status": "spawn_error", "error": f"{type(exc).__name__}: {exc}"}

        if proc.returncode != 0 or not out_png.is_file() or out_png.stat().st_size == 0:
            err_tail = (proc.stderr or "").strip().splitlines()
            return 0.0, None, {
                "status": "exec_error",
                "returncode": proc.returncode,
                "error": err_tail[-1] if err_tail else "no_figure",
            }

        try:
            png_bytes = out_png.read_bytes()
            with Image.open(io.BytesIO(png_bytes)) as img:
                rendered = img.convert("RGB")
            if os.getenv("UNICODER_CAPTURE_ROLES") == "1" and (root / "roles.json").is_file():
                rendered.info["owner_roles"] = json.loads((root / "roles.json").read_bytes())
        except Exception as exc:
            return 0.0, None, {"status": "png_decode_error", "error": str(exc)}

        if require_non_blank and not is_non_blank_image(rendered):
            return 0.0, None, {"status": "blank_render"}
        return 1.0, rendered, {"status": "ok"}


def render_python_batch(
    code_items: list[str],
    timeout_s: int = 10,
    max_workers: Optional[int] = None,
    require_non_blank: bool = True,
) -> list[tuple[float, Optional[Image.Image], dict[str, Any]]]:
    """Concurrently execute Python chart scripts using isolated subprocesses."""
    if not code_items:
        return []
    workers = max_workers or int(os.getenv("UNICODER_PYTHON_RENDER_WORKERS", "8"))
    workers = max(1, min(workers, len(code_items)))
    with ThreadPoolExecutor(max_workers=workers) as executor:
        return list(
            executor.map(
                lambda c: render_python_single(c, timeout_s=timeout_s, require_non_blank=require_non_blank),
                code_items,
            )
        )
