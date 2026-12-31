# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic symbolic attribute parser (v2).

Fixes the two verified blind spots of symbolic_attributes.py (v1) while remaining
strictly invariant to visually-equivalent code rewrites (positive controls):
  1. SVG: parses <path d="...">, <polygon>, <polyline>, primitives, and inherited
     <g transform/fill/stroke> via an exact 2D affine matrix stack into viewBox-normalized,
     grid-quantized geometric & color-position attributes.
  2. HTML: binds visible text to semantic landmarks (header/nav/main/aside/footer/body),
     relative document-order quartiles (q0..q3), and visual roles (heading/action/cell/item),
     while unifying inline style="..." and <style> CSS color/layout declarations.
  3. Python/Matplotlib: inherits v1 AST extraction with canonical float normalization.

Default scoring keeps exact Recall semantics (soft_recall). Optional soft_f1 is
provided separately for controlled ablation only.
"""

from __future__ import annotations

import ast
import math
import re
from typing import Any
from xml.etree import ElementTree

from bs4 import BeautifulSoup, Comment, NavigableString

from examples.reward_function.symbolic_attributes import (
    ATTRIBUTE_KEYS,
    NAMED_COLORS,
    PythonAttributeVisitor,
    TAILWIND_COLOR_RE,
    _extract_css_attributes,
    infer_language,
    merge_attributes,
    needs_llm_fallback,
    normalize_color,
    normalize_text,
    soft_recall,
)

# ---------------------------------------------------------------------------
# 2D affine transforms & SVG path / primitive geometry parser
# ---------------------------------------------------------------------------

_NUM_RE = re.compile(r"[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_PATH_TOKEN_RE = re.compile(r"[MmLlHhVvCcSsQqTtAaZz]|[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")
_TRANSFORM_RE = re.compile(r"(matrix|translate|scale|rotate|skewX|skewY)\s*\(([^)]*)\)", re.IGNORECASE)
_SVG_SHAPE_TAGS = {"path", "rect", "circle", "ellipse", "line", "polygon", "polyline"}


def _mat_identity() -> tuple[float, float, float, float, float, float]:
    return (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)


def _mat_mul(
    m1: tuple[float, float, float, float, float, float],
    m2: tuple[float, float, float, float, float, float],
) -> tuple[float, float, float, float, float, float]:
    a1, b1, c1, d1, e1, f1 = m1
    a2, b2, c2, d2, e2, f2 = m2
    return (
        a1 * a2 + c1 * b2,
        b1 * a2 + d1 * b2,
        a1 * c2 + c1 * d2,
        b1 * c2 + d1 * d2,
        a1 * e2 + c1 * f2 + e1,
        b1 * e2 + d1 * f2 + f1,
    )


def _mat_apply(m: tuple[float, float, float, float, float, float], x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return (a * x + c * y + e, b * x + d * y + f)


def _parse_transform(expr: str | None) -> tuple[float, float, float, float, float, float]:
    mat = _mat_identity()
    if not expr:
        return mat
    for fn, args_s in _TRANSFORM_RE.findall(expr):
        nums = [float(x) for x in _NUM_RE.findall(args_s)]
        fn_l = fn.lower()
        step = _mat_identity()
        if fn_l == "translate" and len(nums) >= 1:
            tx = nums[0]
            ty = nums[1] if len(nums) >= 2 else 0.0
            step = (1.0, 0.0, 0.0, 1.0, tx, ty)
        elif fn_l == "scale" and len(nums) >= 1:
            sx = nums[0]
            sy = nums[1] if len(nums) >= 2 else sx
            step = (sx, 0.0, 0.0, sy, 0.0, 0.0)
        elif fn_l == "rotate" and len(nums) >= 1:
            rad = math.radians(nums[0])
            cs, sn = math.cos(rad), math.sin(rad)
            rot = (cs, sn, -sn, cs, 0.0, 0.0)
            if len(nums) >= 3:
                cx, cy = nums[1], nums[2]
                step = _mat_mul(_mat_mul((1.0, 0.0, 0.0, 1.0, cx, cy), rot), (1.0, 0.0, 0.0, 1.0, -cx, -cy))
            else:
                step = rot
        elif fn_l == "matrix" and len(nums) >= 6:
            step = (nums[0], nums[1], nums[2], nums[3], nums[4], nums[5])
        elif fn_l == "skewx" and len(nums) >= 1:
            step = (1.0, 0.0, math.tan(math.radians(nums[0])), 1.0, 0.0, 0.0)
        elif fn_l == "skewy" and len(nums) >= 1:
            step = (1.0, math.tan(math.radians(nums[0])), 0.0, 1.0, 0.0, 0.0)
        mat = _mat_mul(mat, step)
    return mat


def _parse_float(val: str | None, default: float = 0.0) -> float:
    if not val:
        return default
    m = _NUM_RE.search(val)
    return float(m.group(0)) if m else default


def _sample_cubic(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float], p3: tuple[float, float]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for t in (0.25, 0.5, 0.75, 1.0):
        mt = 1.0 - t
        x = mt**3 * p0[0] + 3 * mt**2 * t * p1[0] + 3 * mt * t**2 * p2[0] + t**3 * p3[0]
        y = mt**3 * p0[1] + 3 * mt**2 * t * p1[1] + 3 * mt * t**2 * p2[1] + t**3 * p3[1]
        pts.append((x, y))
    return pts


def _sample_quad(p0: tuple[float, float], p1: tuple[float, float], p2: tuple[float, float]) -> list[tuple[float, float]]:
    pts: list[tuple[float, float]] = []
    for t in (0.33, 0.67, 1.0):
        mt = 1.0 - t
        x = mt**2 * p0[0] + 2 * mt * t * p1[0] + t**2 * p2[0]
        y = mt**2 * p0[1] + 2 * mt * t * p1[1] + t**2 * p2[1]
        pts.append((x, y))
    return pts


def _parse_svg_path_points(d: str) -> list[tuple[float, float]]:
    """Parse an SVG path 'd' attribute (both absolute & relative commands) into sampled (x, y) points."""
    tokens = _PATH_TOKEN_RE.findall(d or "")
    if not tokens:
        return []
    pts: list[tuple[float, float]] = []
    cx = cy = 0.0
    sx = sy = 0.0
    prev_cp: tuple[float, float] | None = None
    prev_cmd = ""
    i = 0
    cmd = ""
    n = len(tokens)

    def _is_cmd(tok: str) -> bool:
        return len(tok) == 1 and tok.isalpha()

    def _take(k: int) -> list[float] | None:
        nonlocal i
        if i + k > n:
            return None
        out = []
        for j in range(k):
            if _is_cmd(tokens[i + j]):
                return None
            out.append(float(tokens[i + j]))
        i += k
        return out

    while i < n:
        if _is_cmd(tokens[i]):
            cmd = tokens[i]
            i += 1
        elif not cmd:
            break
        elif cmd == "M":
            cmd = "L"
        elif cmd == "m":
            cmd = "l"

        if cmd in ("Z", "z"):
            cx, cy = sx, sy
            pts.append((cx, cy))
            prev_cp = None
            prev_cmd = cmd
        elif cmd in ("M", "m"):
            vals = _take(2)
            if vals is None:
                break
            cx, cy = (cx + vals[0], cy + vals[1]) if cmd == "m" else (vals[0], vals[1])
            sx, sy = cx, cy
            pts.append((cx, cy))
            prev_cp = None
            prev_cmd = cmd
        elif cmd in ("L", "l"):
            vals = _take(2)
            if vals is None:
                break
            nx, ny = (cx + vals[0], cy + vals[1]) if cmd == "l" else (vals[0], vals[1])
            pts.append(((cx + nx) * 0.5, (cy + ny) * 0.5))
            pts.append((nx, ny))
            cx, cy = nx, ny
            prev_cp = None
            prev_cmd = cmd
        elif cmd in ("H", "h"):
            vals = _take(1)
            if vals is None:
                break
            nx = cx + vals[0] if cmd == "h" else vals[0]
            pts.append(((cx + nx) * 0.5, cy))
            pts.append((nx, cy))
            cx = nx
            prev_cp = None
            prev_cmd = cmd
        elif cmd in ("V", "v"):
            vals = _take(1)
            if vals is None:
                break
            ny = cy + vals[0] if cmd == "v" else vals[0]
            pts.append((cx, (cy + ny) * 0.5))
            pts.append((cx, ny))
            cy = ny
            prev_cp = None
            prev_cmd = cmd
        elif cmd in ("C", "c"):
            vals = _take(6)
            if vals is None:
                break
            if cmd == "c":
                p1 = (cx + vals[0], cy + vals[1])
                p2 = (cx + vals[2], cy + vals[3])
                p3 = (cx + vals[4], cy + vals[5])
            else:
                p1 = (vals[0], vals[1])
                p2 = (vals[2], vals[3])
                p3 = (vals[4], vals[5])
            pts.extend(_sample_cubic((cx, cy), p1, p2, p3))
            cx, cy = p3
            prev_cp = p2
            prev_cmd = cmd
        elif cmd in ("S", "s"):
            vals = _take(4)
            if vals is None:
                break
            if prev_cmd in ("C", "c", "S", "s") and prev_cp is not None:
                p1 = (2 * cx - prev_cp[0], 2 * cy - prev_cp[1])
            else:
                p1 = (cx, cy)
            if cmd == "s":
                p2 = (cx + vals[0], cy + vals[1])
                p3 = (cx + vals[2], cy + vals[3])
            else:
                p2 = (vals[0], vals[1])
                p3 = (vals[2], vals[3])
            pts.extend(_sample_cubic((cx, cy), p1, p2, p3))
            cx, cy = p3
            prev_cp = p2
            prev_cmd = cmd
        elif cmd in ("Q", "q"):
            vals = _take(4)
            if vals is None:
                break
            if cmd == "q":
                p1 = (cx + vals[0], cy + vals[1])
                p2 = (cx + vals[2], cy + vals[3])
            else:
                p1 = (vals[0], vals[1])
                p2 = (vals[2], vals[3])
            pts.extend(_sample_quad((cx, cy), p1, p2))
            cx, cy = p2
            prev_cp = p1
            prev_cmd = cmd
        elif cmd in ("T", "t"):
            vals = _take(2)
            if vals is None:
                break
            if prev_cmd in ("Q", "q", "T", "t") and prev_cp is not None:
                p1 = (2 * cx - prev_cp[0], 2 * cy - prev_cp[1])
            else:
                p1 = (cx, cy)
            p2 = (cx + vals[0], cy + vals[1]) if cmd == "t" else (vals[0], vals[1])
            pts.extend(_sample_quad((cx, cy), p1, p2))
            cx, cy = p2
            prev_cp = p1
            prev_cmd = cmd
        elif cmd in ("A", "a"):
            vals = _take(7)
            if vals is None:
                break
            rx, ry = abs(vals[0]), abs(vals[1])
            nx, ny = (cx + vals[5], cy + vals[6]) if cmd == "a" else (vals[5], vals[6])
            mx, my = (cx + nx) * 0.5, (cy + ny) * 0.5
            pts.append((mx, my))
            # Include conservative arc bulge point if non-degenerate radii
            if rx > 0 and ry > 0:
                pts.append((nx, ny))
            else:
                pts.append((nx, ny))
            cx, cy = nx, ny
            prev_cp = None
            prev_cmd = cmd
        else:
            break
    return pts


def _extract_shape_local_points(tag: str, attrib: dict[str, str]) -> list[tuple[float, float]]:
    if tag == "path":
        return _parse_svg_path_points(attrib.get("d", ""))
    if tag == "rect":
        x = _parse_float(attrib.get("x"), 0.0)
        y = _parse_float(attrib.get("y"), 0.0)
        w = _parse_float(attrib.get("width"), 0.0)
        h = _parse_float(attrib.get("height"), 0.0)
        if w <= 0 or h <= 0:
            return []
        return [(x, y), (x + w, y), (x + w, y + h), (x, y + h), (x + 0.5 * w, y + 0.5 * h)]
    if tag == "circle":
        cx = _parse_float(attrib.get("cx"), 0.0)
        cy = _parse_float(attrib.get("cy"), 0.0)
        r = abs(_parse_float(attrib.get("r"), 0.0))
        if r <= 0:
            return []
        return [(cx - r, cy), (cx + r, cy), (cx, cy - r), (cx, cy + r), (cx, cy)]
    if tag == "ellipse":
        cx = _parse_float(attrib.get("cx"), 0.0)
        cy = _parse_float(attrib.get("cy"), 0.0)
        rx = abs(_parse_float(attrib.get("rx"), 0.0))
        ry = abs(_parse_float(attrib.get("ry"), 0.0))
        if rx <= 0 or ry <= 0:
            return []
        return [(cx - rx, cy), (cx + rx, cy), (cx, cy - ry), (cx, cy + ry), (cx, cy)]
    if tag == "line":
        x1 = _parse_float(attrib.get("x1"), 0.0)
        y1 = _parse_float(attrib.get("y1"), 0.0)
        x2 = _parse_float(attrib.get("x2"), 0.0)
        y2 = _parse_float(attrib.get("y2"), 0.0)
        return [(x1, y1), ((x1 + x2) * 0.5, (y1 + y2) * 0.5), (x2, y2)]
    if tag in ("polygon", "polyline"):
        nums = [float(v) for v in _NUM_RE.findall(attrib.get("points", ""))]
        return [(nums[i], nums[i + 1]) for i in range(0, len(nums) - 1, 2)]
    return []


def _parse_style_dict(style_str: str | None) -> dict[str, str]:
    out: dict[str, str] = {}
    if not style_str:
        return out
    for part in style_str.split(";"):
        if ":" in part:
            k, v = part.split(":", 1)
            out[k.strip().lower()] = v.split("!")[0].strip()
    return out


def _qbin(val: float, bins: int = 8) -> int:
    clamped = max(0.0, min(1.0, val))
    return min(bins, max(0, int(round(clamped * bins))))


def _area_bucket(area_frac: float) -> str:
    if area_frac < 0.01:
        return "xs"
    if area_frac < 0.05:
        return "sm"
    if area_frac < 0.20:
        return "md"
    if area_frac < 0.50:
        return "lg"
    return "xl"


def extract_svg_attributes_v2(code: str) -> tuple[dict[str, set[str]], bool]:
    """Extract syntax-invariant SVG geometry, color-position bindings, and structure."""
    attributes: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
    has_dynamic = False
    try:
        root = ElementTree.fromstring(code)
    except ElementTree.ParseError:
        _extract_css_attributes(code, attributes)
        return attributes, True

    # Determine viewBox / canvas dimensions for coordinate normalization
    vb_raw = None
    for k, v in root.attrib.items():
        if k.rsplit("}", 1)[-1].lower() == "viewbox":
            vb_raw = v
            break
    vb_nums = [float(x) for x in _NUM_RE.findall(vb_raw or "")]
    if len(vb_nums) >= 4 and vb_nums[2] > 0 and vb_nums[3] > 0:
        vx, vy, vw, vh = vb_nums[0], vb_nums[1], vb_nums[2], vb_nums[3]
    else:
        rw = _parse_float(root.attrib.get("width"), 0.0)
        rh = _parse_float(root.attrib.get("height"), 0.0)
        vx, vy = 0.0, 0.0
        vw, vh = (rw if rw > 0 else 0.0), (rh if rh > 0 else 0.0)

    shapes: list[tuple[list[tuple[float, float]], str | None, str | None]] = []

    def _walk(
        el: ElementTree.Element,
        parent_mat: tuple[float, float, float, float, float, float],
        parent_fill: str | None,
        parent_stroke: str | None,
    ) -> None:
        nonlocal has_dynamic
        tag = el.tag.rsplit("}", 1)[-1].lower()
        # Omit pure grouping tag <g> from structure so wrapping in redundant <g> is invariant
        if tag not in {"g", "defs"}:
            attributes["structure"].add(tag)
        if tag == "style" and el.text:
            _extract_css_attributes(el.text, attributes)
            return
        if tag in {"defs", "clippath", "mask", "lineargradient", "radialgradient"}:
            # Capture gradient stop colors without polluting geometry with non-rendered defs
            for sub in el.iter():
                for sk, sv in sub.attrib.items():
                    if sk.rsplit("}", 1)[-1].lower() == "stop-color":
                        nc = normalize_color(sv)
                        if nc:
                            attributes["color"].add(nc)
                st = _parse_style_dict(sub.attrib.get("style"))
                if "stop-color" in st:
                    nc = normalize_color(st["stop-color"])
                    if nc:
                        attributes["color"].add(nc)
            return

        attrib = {k.rsplit("}", 1)[-1].lower(): v for k, v in el.attrib.items()}
        style_map = _parse_style_dict(attrib.get("style"))
        if attrib.get("style"):
            _extract_css_attributes(attrib["style"], attributes)

        local_mat = _parse_transform(attrib.get("transform"))
        cur_mat = _mat_mul(parent_mat, local_mat)

        fill_raw = style_map.get("fill", attrib.get("fill"))
        stroke_raw = style_map.get("stroke", attrib.get("stroke"))
        if fill_raw and fill_raw.strip().startswith("url("):
            has_dynamic = True
        if stroke_raw and stroke_raw.strip().startswith("url("):
            has_dynamic = True

        if fill_raw is None:
            cur_fill = parent_fill
        elif fill_raw.strip().lower() in {"none", "transparent"}:
            cur_fill = None
        else:
            cur_fill = normalize_color(fill_raw)

        if stroke_raw is None:
            cur_stroke = parent_stroke
        elif stroke_raw.strip().lower() in {"none", "transparent"}:
            cur_stroke = None
        else:
            cur_stroke = normalize_color(stroke_raw)

        for col in (cur_fill, cur_stroke):
            if col:
                attributes["color"].add(col)

        if el.text and normalize_text(el.text):
            attributes["text"].add(normalize_text(el.text))
        if el.tail and normalize_text(el.tail):
            attributes["text"].add(normalize_text(el.tail))

        if tag in _SVG_SHAPE_TAGS:
            # Treat <rect> rewritten as equivalent <path> uniformly in structure via "shape"
            local_pts = _extract_shape_local_points(tag, attrib)
            if local_pts:
                world_pts = [_mat_apply(cur_mat, px, py) for px, py in local_pts]
                # Default SVG fill is black if neither fill nor stroke is set
                eff_fill = cur_fill if (cur_fill or cur_stroke) else (
                    "#000000" if fill_raw is None else None
                )
                if eff_fill:
                    attributes["color"].add(eff_fill)
                shapes.append((world_pts, eff_fill, cur_stroke))

        for child in el:
            _walk(child, cur_mat, cur_fill, cur_stroke)

    _walk(root, _mat_identity(), None, None)

    if shapes:
        all_xs = [p[0] for pts, _, _ in shapes for p in pts]
        all_ys = [p[1] for pts, _, _ in shapes for p in pts]
        gmin_x, gmax_x = min(all_xs), max(all_xs)
        gmin_y, gmax_y = min(all_ys), max(all_ys)
        if vw <= 0 or vh <= 0:
            vx, vy = gmin_x, gmin_y
            vw = max(1e-6, gmax_x - gmin_x)
            vh = max(1e-6, gmax_y - gmin_y)

        # Global normalized foreground bounding box (captures overall layout & scale)
        # 8-bin grid places standard fractions (0.25, 0.5, 0.75) at bin centers and keeps
        # decimals (0.1..0.9) away from .5 rounding boundaries to prevent tiny jitter flips.
        gx0 = _qbin((gmin_x - vx) / vw, 8)
        gy0 = _qbin((gmin_y - vy) / vh, 8)
        gx1 = _qbin((gmax_x - vx) / vw, 8)
        gy1 = _qbin((gmax_y - vy) / vh, 8)
        attributes["geometry"].add(f"fg_bbox:{gx0}:{gy0}:{gx1}:{gy1}")

        quads: set[str] = set()
        for pts, eff_fill, eff_stroke in shapes:
            xs = [p[0] for p in pts]
            ys = [p[1] for p in pts]
            x0n = (min(xs) - vx) / vw
            y0n = (min(ys) - vy) / vh
            x1n = (max(xs) - vx) / vw
            y1n = (max(ys) - vy) / vh
            cxn = 0.5 * (x0n + x1n)
            cyn = 0.5 * (y0n + y1n)
            area_f = max(0.0, (x1n - x0n) * (y1n - y0n))
            bx0, by0, bx1, by1 = _qbin(x0n, 8), _qbin(y0n, 8), _qbin(x1n, 8), _qbin(y1n, 8)
            qcx, qcy = _qbin(cxn, 8), _qbin(cyn, 8)
            ab = _area_bucket(area_f)
            attributes["geometry"].add(f"shape_bbox:{bx0}:{by0}:{bx1}:{by1}")
            col_tag = eff_fill or eff_stroke or "NONE"
            attributes["geometry"].add(f"shape_col_pos:{col_tag}@{qcx}:{qcy}:{ab}")
            quads.add(("T" if cyn < 0.5 else "B") + ("L" if cxn < 0.5 else "R"))
        for q in quads:
            attributes["geometry"].add(f"quad:{q}")

    # Normalize structure so <rect> vs equivalent <path> doesn't falsely mismatch on pure shape tag
    if attributes["structure"] & _SVG_SHAPE_TAGS:
        attributes["structure"] -= _SVG_SHAPE_TAGS
        attributes["structure"].add("vector_shape")

    return attributes, has_dynamic


# ---------------------------------------------------------------------------
# HTML semantic landmark + document-order position + unified CSS parser
# ---------------------------------------------------------------------------

_LANDMARK_TAGS = {"header", "nav", "main", "aside", "footer"}
_HEADING_TAGS = {"h1", "h2", "h3", "h4", "h5", "h6"}
_ACTION_TAGS = {"button", "a"}
_CELL_TAGS = {"th", "td"}
_ITEM_TAGS = {"li"}
_SKIP_TEXT_PARENTS = {"style", "script", "noscript", "title", "head", "template"}


def _html_role(tag_name: str) -> str:
    if tag_name in _HEADING_TAGS:
        return "heading"
    if tag_name in _ACTION_TAGS:
        return "action"
    if tag_name in _CELL_TAGS:
        return "cell"
    if tag_name in _ITEM_TAGS:
        return "item"
    return "body"


def extract_html_attributes_v2(code: str) -> tuple[dict[str, set[str]], bool]:
    """Extract HTML text bound to semantic landmark, relative order quartile, and visual role."""
    attributes: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
    has_dynamic = False
    soup = BeautifulSoup(code or "", "html.parser")

    # 1. Unified CSS extraction from both <style> blocks and inline style attributes
    for st_tag in soup.find_all("style"):
        if st_tag.string:
            _extract_css_attributes(str(st_tag.string), attributes)
    if soup.find("script") is not None:
        has_dynamic = True

    for el in soup.find_all(True):
        tname = (el.name or "").lower()
        # Keep only coarse visual/semantic landmarks in structure (div vs section refactoring invariant!)
        if tname in (_LANDMARK_TAGS | {"table", "form", "ul", "ol", "img", "svg", "button", "input"}):
            attributes["structure"].add(tname)
        elif tname in _HEADING_TAGS:
            attributes["structure"].add("heading")

        style_attr = el.attrs.get("style")
        if isinstance(style_attr, str) and style_attr.strip():
            _extract_css_attributes(style_attr, attributes)
        for col_attr in ("bgcolor", "color", "fill", "stroke"):
            val = el.attrs.get(col_attr)
            if isinstance(val, str):
                nc = normalize_color(val)
                if nc:
                    attributes["color"].add(nc)
        cls_attr = el.attrs.get("class")
        cls_str = " ".join(cls_attr) if isinstance(cls_attr, list) else str(cls_attr or "")
        if cls_str:
            tw_colors = TAILWIND_COLOR_RE.findall(cls_str)
            if tw_colors:
                has_dynamic = True
                for tok in tw_colors:
                    attributes["color"].add(f"TW:{tok.upper()}")
            for layout_tok in ("flex", "grid"):
                if re.search(rf"\b{layout_tok}\b", cls_str):
                    attributes["structure"].add(f"css:display={layout_tok}")
        for txt_attr in ("placeholder", "alt"):
            v = el.attrs.get(txt_attr)
            if isinstance(v, str) and normalize_text(v):
                attributes["text"].add(normalize_text(v))

    # 2. Walk visible text nodes in exact document order with semantic landmark + role binding
    text_entries: list[tuple[str, str, str]] = []  # (landmark, role, norm_text)
    body = soup.body or soup
    for node in body.descendants:
        if isinstance(node, Comment) or not isinstance(node, NavigableString):
            continue
        parent = node.parent
        pname = (getattr(parent, "name", "") or "").lower()
        if pname in _SKIP_TEXT_PARENTS:
            continue
        norm = normalize_text(str(node))
        if not norm:
            continue
        # Walk ancestors to determine nearest semantic landmark and visual role
        landmark = "body"
        role = _html_role(pname)
        cur = parent
        while cur is not None and getattr(cur, "name", None):
            cname = cur.name.lower()
            if role == "body" and cname in (_HEADING_TAGS | _ACTION_TAGS | _CELL_TAGS | _ITEM_TAGS):
                role = _html_role(cname)
            if landmark == "body" and cname in _LANDMARK_TAGS:
                landmark = cname
                break
            cur = cur.parent
        text_entries.append((landmark, role, norm))
        attributes["text"].add(norm)

    # 3. Bind each visible text entry to its relative document-order quartile (q0..q3) + landmark + role
    total = len(text_entries)
    if total > 0:
        for idx, (landmark, role, norm) in enumerate(text_entries):
            pos_q = min(3, int((idx * 4) // total)) if total >= 2 else 0
            # Compact deterministic text signature (first 48 chars)
            sig = norm[:48]
            attributes["geometry"].add(f"text_slot:{landmark}:q{pos_q}:{role}:{sig}")
            # Also record pairwise adjacency anchors for top-level headings/sections
            if role == "heading":
                attributes["structure"].add(f"heading_at:{landmark}:q{pos_q}:{sig}")

    return attributes, has_dynamic


# ---------------------------------------------------------------------------
# Python/Matplotlib canonicalized float attributes
# ---------------------------------------------------------------------------

def _canon_num_str(token: str) -> str:
    try:
        v = float(token)
        if abs(v - round(v)) < 1e-6:
            return str(int(round(v)))
        return f"{v:.3g}"
    except ValueError:
        return token


def extract_python_attributes_v2(code: str) -> tuple[dict[str, set[str]], bool]:
    attributes: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
    try:
        tree = ast.parse(code or "")
    except SyntaxError:
        return attributes, True
    visitor = PythonAttributeVisitor()
    visitor.visit(tree)
    for k in ATTRIBUTE_KEYS:
        if k == "geometry":
            for item in visitor.attributes[k]:
                if ":" in item:
                    prefix, rest = item.split(":", 1)
                    norm_rest = ",".join(_canon_num_str(p.strip()) for p in rest.split(","))
                    attributes[k].add(f"{prefix}:{norm_rest}")
                else:
                    attributes[k].add(item)
        else:
            attributes[k].update(visitor.attributes[k])
    return attributes, visitor.has_dynamic_expr


# ---------------------------------------------------------------------------
# Public API (mirrors symbolic_attributes.py cleanly)
# ---------------------------------------------------------------------------

def extract_deterministic_with_diagnostics_v2(
    code: str, language: str | None = None
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    lang = language or infer_language(code)
    if lang == "svg":
        raw, has_dynamic = extract_svg_attributes_v2(code)
    elif lang == "html":
        raw, has_dynamic = extract_html_attributes_v2(code)
    else:
        raw, has_dynamic = extract_python_attributes_v2(code)
    normalized = {key: sorted(raw[key]) for key in ATTRIBUTE_KEYS}
    return normalized, {"language": lang, "has_dynamic_expr": has_dynamic, "parser_version": "v2"}


def extract_deterministic_attributes_v2(code: str, language: str | None = None) -> dict[str, list[str]]:
    attributes, _ = extract_deterministic_with_diagnostics_v2(code, language=language)
    return attributes


def soft_f1(predicted: dict[str, list[str]], expected: dict[str, list[str]]) -> tuple[float, dict[str, float]]:
    """Optional Soft-F1 diagnostic metric (kept separate from default exact Recall)."""
    category_scores: dict[str, float] = {}
    for key in ATTRIBUTE_KEYS:
        exp_set = set(expected.get(key, []))
        pred_set = set(predicted.get(key, []))
        if not exp_set and not pred_set:
            continue
        if not exp_set or not pred_set:
            category_scores[key] = 0.0
            continue
        inter = len(pred_set & exp_set)
        prec = inter / len(pred_set)
        rec = inter / len(exp_set)
        category_scores[key] = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
    if not category_scores:
        return 1.0, {}
    return sum(category_scores.values()) / len(category_scores), category_scores


__all__ = [
    "ATTRIBUTE_KEYS",
    "extract_deterministic_attributes_v2",
    "extract_deterministic_with_diagnostics_v2",
    "extract_html_attributes_v2",
    "extract_python_attributes_v2",
    "extract_svg_attributes_v2",
    "merge_attributes",
    "needs_llm_fallback",
    "soft_f1",
    "soft_recall",
]
