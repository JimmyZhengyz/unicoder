# Copyright 2026 UniCoder contributors
# SPDX-License-Identifier: Apache-2.0

"""Deterministic symbolic attribute extraction for Python, SVG, and HTML/CSS."""

from __future__ import annotations

import ast
import re
from html.parser import HTMLParser
from typing import Any, Iterable
from xml.etree import ElementTree


ATTRIBUTE_KEYS = ("text", "color", "geometry", "structure")

NAMED_COLORS = {
    "black": "#000000",
    "white": "#FFFFFF",
    "red": "#FF0000",
    "green": "#008000",
    "lime": "#00FF00",
    "blue": "#0000FF",
    "navy": "#000080",
    "teal": "#008080",
    "aqua": "#00FFFF",
    "cyan": "#00FFFF",
    "yellow": "#FFFF00",
    "gold": "#FFD700",
    "orange": "#FFA500",
    "coral": "#FF7F50",
    "tomato": "#FF6347",
    "crimson": "#DC143C",
    "purple": "#800080",
    "indigo": "#4B0082",
    "violet": "#EE82EE",
    "magenta": "#FF00FF",
    "pink": "#FFC0CB",
    "brown": "#A52A2A",
    "maroon": "#800000",
    "olive": "#808000",
    "silver": "#C0C0C0",
    "gray": "#808080",
    "grey": "#808080",
    "darkgray": "#A9A9A9",
    "darkgrey": "#A9A9A9",
    "lightgray": "#D3D3D3",
    "lightgrey": "#D3D3D3",
    "skyblue": "#87CEEB",
    "steelblue": "#4682B4",
    "royalblue": "#4169E1",
    "darkblue": "#00008B",
    "lightblue": "#ADD8E6",
    "darkgreen": "#006400",
    "lightgreen": "#90EE90",
    "darkred": "#8B0000",
    "beige": "#F5F5DC",
    "ivory": "#FFFFF0",
    "khaki": "#F0E68C",
    "lavender": "#E6E6FA",
    "salmon": "#FA8072",
    "tan": "#D2B48C",
    "turquoise": "#40E0D0",
    # Matplotlib single-letter shorthands
    "b": "#0000FF",
    "g": "#008000",
    "r": "#FF0000",
    "c": "#00BFBF",
    "m": "#BF00BF",
    "y": "#BFBF00",
    "k": "#000000",
    "w": "#FFFFFF",
    # Matplotlib default tab palette
    "tab:blue": "#1F77B4",
    "tab:orange": "#FF7F0E",
    "tab:green": "#2CA02C",
    "tab:red": "#D62728",
    "tab:purple": "#9467BD",
    "tab:brown": "#8C564B",
    "tab:pink": "#E377C2",
    "tab:gray": "#7F7F7F",
    "tab:olive": "#BCBD22",
    "tab:cyan": "#17BECF",
}

COLOR_HEX_RE = re.compile(r"#[0-9a-fA-F]{3,8}\b")
RGB_RE = re.compile(
    r"rgba?\(\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)\s*,\s*([0-9]+(?:\.[0-9]+)?)(?:\s*,[^)]*)?\)",
    re.IGNORECASE,
)
CSS_COLOR_DECL_RE = re.compile(
    r"(?:background-color|background|border-color|border|outline-color|color|fill|stroke|stop-color)\s*:\s*([^;{}]+)",
    re.IGNORECASE,
)
CSS_LAYOUT_DECL_RE = re.compile(
    r"\b(display|flex-direction|justify-content|align-items|grid-template-columns|position)\s*:\s*([^;{}]+)",
    re.IGNORECASE,
)
CSS_GEOM_DECL_RE = re.compile(
    r"\b(width|height|max-width|min-height|font-size|border-radius|padding|margin)\s*:\s*([0-9]+(?:\.[0-9]+)?(?:px|rem|em|%|vh|vw))",
    re.IGNORECASE,
)
TAILWIND_COLOR_RE = re.compile(
    r"\b(?:bg|text|border|from|to|via)-(?:slate|gray|zinc|neutral|stone|red|orange|amber|yellow|lime|green|emerald|teal|cyan|sky|blue|indigo|violet|purple|fuchsia|pink|rose)-\d{2,3}\b"
)
SEMANTIC_HTML_TAGS = {
    "header", "nav", "main", "section", "article", "aside", "footer",
    "table", "thead", "tbody", "tr", "th", "td",
    "form", "input", "select", "textarea", "button",
    "ul", "ol", "li", "h1", "h2", "h3", "h4", "h5", "h6",
    "p", "a", "img", "canvas", "svg", "div", "span", "figure", "figcaption",
}


def empty_attributes() -> dict[str, list[str]]:
    return {key: [] for key in ATTRIBUTE_KEYS}


def normalize_text(value: object) -> str:
    return " ".join(str(value).strip().lower().split())


def normalize_color(value: object) -> str | None:
    if isinstance(value, (tuple, list)) and len(value) in (3, 4):
        if all(isinstance(v, (int, float)) for v in value):
            rgb = value[:3]
            if all(0.0 <= float(v) <= 1.0 for v in rgb):
                ints = [max(0, min(255, int(round(float(v) * 255)))) for v in rgb]
            else:
                ints = [max(0, min(255, int(round(float(v))))) for v in rgb]
            return "#" + "".join(f"{v:02X}" for v in ints)
        return None

    text = str(value).strip().lower()
    if not text or text in {"none", "transparent", "auto", "inherit", "currentcolor"}:
        return None
    if text in NAMED_COLORS:
        return NAMED_COLORS[text]
    if COLOR_HEX_RE.fullmatch(text):
        if len(text) == 4:
            text = "#" + "".join(ch * 2 for ch in text[1:])
        elif len(text) == 9:
            text = text[:7]
        return text.upper()
    rgb_match = RGB_RE.fullmatch(text)
    if rgb_match:
        vals = [max(0, min(255, int(round(float(g))))) for g in rgb_match.groups()]
        return "#" + "".join(f"{v:02X}" for v in vals)
    return None


def _extract_css_attributes(css_text: str, attributes: dict[str, set[str]]) -> None:
    """Extract normalized colors, layout structures, and geometry hints from CSS declarations."""
    if not css_text:
        return
    # Strip CSS comments
    cleaned = re.sub(r"/\*.*?\*/", " ", css_text, flags=re.DOTALL)

    for match in CSS_COLOR_DECL_RE.finditer(cleaned):
        val = match.group(1)
        for hex_col in COLOR_HEX_RE.findall(val):
            norm = normalize_color(hex_col)
            if norm:
                attributes["color"].add(norm)
        for rgb_match in RGB_RE.finditer(val):
            norm = normalize_color(rgb_match.group(0))
            if norm:
                attributes["color"].add(norm)
        for token in re.findall(r"\b[a-zA-Z]{3,20}\b", val):
            low = token.lower()
            if low in NAMED_COLORS and len(low) > 1:
                attributes["color"].add(NAMED_COLORS[low])

    for match in CSS_LAYOUT_DECL_RE.finditer(cleaned):
        prop = match.group(1).strip().lower()
        val = normalize_text(match.group(2).split("!")[0])
        if val in {"flex", "inline-flex", "grid", "inline-grid", "row", "column", "fixed", "sticky", "absolute"} or prop in {"justify-content", "align-items"}:
            attributes["structure"].add(f"css:{prop}={val}")

    for match in CSS_GEOM_DECL_RE.finditer(cleaned):
        prop = match.group(1).strip().lower()
        val = match.group(2).strip().lower()
        attributes["geometry"].add(f"css:{prop}:{val}")


def _resolve_node(node: ast.AST, env: dict[str, Any]) -> tuple[Any, bool]:
    """Resolve an AST node using literal evaluation or simple tracked bindings.

    Returns (value, resolved_flag).
    """
    try:
        return ast.literal_eval(node), True
    except (ValueError, TypeError, SyntaxError):
        pass

    if isinstance(node, ast.Name):
        if node.id in env:
            return env[node.id], True
        return None, False

    if isinstance(node, (ast.List, ast.Tuple, ast.Set)):
        items = []
        all_ok = True
        for elt in node.elts:
            val, ok = _resolve_node(elt, env)
            if ok:
                items.append(val)
            else:
                all_ok = False
        return (items, all_ok) if items else (None, False)

    if isinstance(node, ast.Dict):
        out = {}
        all_ok = True
        for k_node, v_node in zip(node.keys, node.values):
            if k_node is None:
                all_ok = False
                continue
            k_val, k_ok = _resolve_node(k_node, env)
            v_val, v_ok = _resolve_node(v_node, env)
            if k_ok and v_ok:
                out[k_val] = v_val
            else:
                all_ok = False
        return (out, all_ok) if out else (None, False)

    if isinstance(node, ast.Subscript):
        container, c_ok = _resolve_node(node.value, env)
        index, i_ok = _resolve_node(node.slice, env)
        if c_ok and i_ok:
            try:
                return container[index], True
            except Exception:
                return None, False
    return None, False


def flatten_literals(value: object) -> Iterable[object]:
    if isinstance(value, (list, tuple, set)):
        # Preserve RGB/RGBA numeric tuples as atomic color tuples
        if len(value) in (3, 4) and all(isinstance(v, (int, float)) for v in value):
            yield value
            return
        for item in value:
            yield from flatten_literals(item)
    elif isinstance(value, dict):
        for item in value.values():
            yield from flatten_literals(item)
    else:
        yield value


class PythonAttributeVisitor(ast.NodeVisitor):
    text_functions = {
        "title", "suptitle", "xlabel", "ylabel", "text", "annotate", "figtext",
        "set_title", "set_xlabel", "set_ylabel", "set_xticklabels", "set_yticklabels",
        "xticks", "yticks", "legend",
    }
    geometry_functions = {
        "xlim", "ylim", "set_xlim", "set_ylim", "axis", "set_size_inches", "figure", "subplots",
    }
    color_keywords = {
        "color", "colors", "c", "facecolor", "edgecolor", "markerfacecolor",
        "markeredgecolor", "ecolor", "edgecolors", "facecolors", "cmap",
    }
    structure_functions = {
        "plot", "scatter", "bar", "barh", "pie", "imshow", "hist", "boxplot",
        "violinplot", "fill_between", "stackplot", "contour", "contourf",
        "heatmap", "errorbar", "stem", "step", "legend", "subplots", "twinx", "twiny",
    }

    def __init__(self) -> None:
        self.attributes: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
        self.env: dict[str, Any] = {}
        self.has_dynamic_expr: bool = False

    def visit_Assign(self, node: ast.Assign) -> None:  # noqa: N802
        val, ok = _resolve_node(node.value, self.env)
        if ok:
            for target in node.targets:
                if isinstance(target, ast.Name):
                    self.env[target.id] = val
                    # Opportunistically capture explicit palette variables
                    if "color" in target.id.lower() or "palette" in target.id.lower():
                        for item in flatten_literals(val):
                            norm = normalize_color(item)
                            if norm:
                                self.attributes["color"].add(norm)
        self.generic_visit(node)

    def visit_Call(self, node: ast.Call) -> None:  # noqa: N802
        name = node.func.attr if isinstance(node.func, ast.Attribute) else getattr(node.func, "id", "")

        if name in self.text_functions and node.args:
            # For xticks(pos, labels) pick labels when 2+ args, else arg 0
            arg_idx = 1 if name in {"xticks", "yticks"} and len(node.args) >= 2 else 0
            if name in {"text", "figtext"} and len(node.args) >= 3:
                arg_idx = 2
            val, ok = _resolve_node(node.args[arg_idx], self.env)
            if ok:
                for item in flatten_literals(val):
                    if isinstance(item, str) and item.strip():
                        self.attributes["text"].add(normalize_text(item))
            else:
                self.has_dynamic_expr = True

        if name in self.geometry_functions:
            if name in {"figure", "subplots"}:
                for kw in node.keywords:
                    if kw.arg in {"figsize", "nrows", "ncols"}:
                        val, ok = _resolve_node(kw.value, self.env)
                        if ok:
                            flat = [str(x) for x in flatten_literals(val) if x is not None]
                            if flat:
                                self.attributes["geometry"].add(f"{kw.arg}:{','.join(flat)}")
            else:
                vals = []
                for argument in node.args:
                    val, ok = _resolve_node(argument, self.env)
                    if ok and val is not None:
                        vals.extend(str(item) for item in flatten_literals(val))
                if vals:
                    self.attributes["geometry"].add(f"{name}:{','.join(vals)}")

        if name in self.structure_functions:
            self.attributes["structure"].add(name)

        for keyword in node.keywords:
            if keyword.arg in self.color_keywords:
                val, ok = _resolve_node(keyword.value, self.env)
                if not ok:
                    self.has_dynamic_expr = True
                elif keyword.arg == "cmap" and isinstance(val, str) and val.strip():
                    self.attributes["color"].add(f"CMAP:{val.strip().upper()}")
                else:
                    for item in flatten_literals(val):
                        norm = normalize_color(item)
                        if norm:
                            self.attributes["color"].add(norm)
            elif keyword.arg in {"label", "labels", "title"} or (name in self.text_functions and keyword.arg in {"s", "text", "xlabel", "ylabel"}):
                val, ok = _resolve_node(keyword.value, self.env)
                if not ok:
                    self.has_dynamic_expr = True
                else:
                    for item in flatten_literals(val):
                        if isinstance(item, str) and item.strip():
                            self.attributes["text"].add(normalize_text(item))

        self.generic_visit(node)


class HTMLAttributeParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self.attributes: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
        self._in_style = 0
        self._in_script = 0
        self._style_chunks: list[str] = []
        self.has_dynamic_expr: bool = False

    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        tag = tag.lower()
        if tag in SEMANTIC_HTML_TAGS:
            self.attributes["structure"].add(tag)
        if tag == "style":
            self._in_style += 1
        elif tag == "script":
            self._in_script += 1
            self.has_dynamic_expr = True

        for key, value in attrs:
            if value is None:
                continue
            key_low = key.lower()
            if key_low in {"width", "height", "viewbox"}:
                self.attributes["geometry"].add(f"{key_low}:{normalize_text(value)}")
            elif key_low in {"fill", "stroke", "bgcolor", "color"}:
                norm = normalize_color(value)
                if norm:
                    self.attributes["color"].add(norm)
            elif key_low == "style":
                _extract_css_attributes(value, self.attributes)
            elif key_low == "class":
                tw_colors = TAILWIND_COLOR_RE.findall(value)
                if tw_colors:
                    self.has_dynamic_expr = True
                    for token in tw_colors:
                        self.attributes["color"].add(f"TW:{token.upper()}")
                for layout_tok in ("flex", "grid"):
                    if re.search(rf"\b{layout_tok}\b", value):
                        self.attributes["structure"].add(f"css:display={layout_tok}")
            elif key_low in {"placeholder", "alt", "title"} and value.strip():
                self.attributes["text"].add(normalize_text(value))

    def handle_endtag(self, tag: str) -> None:
        tag = tag.lower()
        if tag == "style" and self._in_style:
            self._in_style -= 1
            if not self._in_style and self._style_chunks:
                _extract_css_attributes("\n".join(self._style_chunks), self.attributes)
                self._style_chunks.clear()
        elif tag == "script" and self._in_script:
            self._in_script -= 1

    def handle_data(self, data: str) -> None:
        if self._in_style:
            self._style_chunks.append(data)
            return
        if self._in_script:
            return
        text = normalize_text(data)
        if text:
            self.attributes["text"].add(text)


def infer_language(code: str) -> str:
    lowered = (code or "").lower()
    if "<!doctype html" in lowered or "<html" in lowered or "<body" in lowered:
        return "html"
    if "<svg" in lowered and ("</svg>" in lowered or "xmlns=\"http://www.w3.org/2000/svg\"" in lowered or "viewbox" in lowered):
        # Distinguish standalone SVG from full HTML pages containing an inline icon
        if "<div" not in lowered and "<head" not in lowered:
            return "svg"
    if "<div" in lowered or "<section" in lowered or "<header" in lowered or "<table" in lowered:
        return "html"
    if "<svg" in lowered:
        return "svg"
    return "python"


def extract_python_attributes(code: str) -> tuple[dict[str, set[str]], bool]:
    attributes: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
    try:
        tree = ast.parse(code)
    except (SyntaxError, RecursionError):
        return attributes, True
    visitor = PythonAttributeVisitor()
    try:
        visitor.visit(tree)
    except RecursionError:
        # Preserve the existing pre-order visitor for deep generated expressions.
        # Rerun with fresh state so a partial visit never double-counts a fact.
        class IterativeVisitor(PythonAttributeVisitor):
            def generic_visit(self, node):
                pass
        visitor = IterativeVisitor()
        pending = [tree]
        try:
            while pending:
                item = pending.pop()
                visitor.visit(item)
                pending.extend(reversed(list(ast.iter_child_nodes(item))))
        except RecursionError:
            # Nested literal resolution itself exceeded the stack; original hybrid fallback.
            print("AST_DEPTH_HYBRID_FALLBACK", flush=True)
            return attributes, True
        print("AST_DEPTH_ITERATIVE_RECOVERY", flush=True)
    return visitor.attributes, visitor.has_dynamic_expr


def extract_svg_attributes(code: str) -> tuple[dict[str, set[str]], bool]:
    attributes: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
    has_dynamic = False
    try:
        root = ElementTree.fromstring(code)
    except ElementTree.ParseError:
        # Regex fallback for CSS/colors inside slightly malformed SVG
        _extract_css_attributes(code, attributes)
        return attributes, True

    for element in root.iter():
        tag = element.tag.rsplit("}", 1)[-1].lower()
        attributes["structure"].add(tag)
        if tag == "style" and element.text:
            _extract_css_attributes(element.text, attributes)
            continue
        if element.text and normalize_text(element.text):
            attributes["text"].add(normalize_text(element.text))
        if element.tail and normalize_text(element.tail):
            attributes["text"].add(normalize_text(element.tail))
        for key, value in element.attrib.items():
            key_low = key.rsplit("}", 1)[-1].lower()
            if key_low in {"fill", "stroke", "color", "stop-color"}:
                if value.strip().startswith("url("):
                    has_dynamic = True
                normalized = normalize_color(value)
                if normalized:
                    attributes["color"].add(normalized)
            elif key_low in {"x", "y", "x1", "x2", "y1", "y2", "cx", "cy", "r", "rx", "ry", "width", "height", "viewbox"}:
                attributes["geometry"].add(f"{key_low}:{normalize_text(value)}")
            elif key_low == "style":
                _extract_css_attributes(value, attributes)
    return attributes, has_dynamic


def extract_html_attributes(code: str) -> tuple[dict[str, set[str]], bool]:
    parser = HTMLAttributeParser()
    try:
        parser.feed(code)
        parser.close()
    except (ValueError, TypeError):
        return parser.attributes, True
    return parser.attributes, parser.has_dynamic_expr


def extract_deterministic_with_diagnostics(
    code: str, language: str | None = None
) -> tuple[dict[str, list[str]], dict[str, Any]]:
    """Extract attributes deterministically plus diagnostics for Hybrid LLM fallback."""
    lang = language or infer_language(code)
    if lang == "svg":
        raw, has_dynamic = extract_svg_attributes(code)
    elif lang == "html":
        raw, has_dynamic = extract_html_attributes(code)
    else:
        raw, has_dynamic = extract_python_attributes(code)
    normalized = {key: sorted(raw[key]) for key in ATTRIBUTE_KEYS}
    return normalized, {"language": lang, "has_dynamic_expr": has_dynamic}


def extract_deterministic_attributes(code: str, language: str | None = None) -> dict[str, list[str]]:
    attributes, _ = extract_deterministic_with_diagnostics(code, language=language)
    return attributes


def needs_llm_fallback(
    code: str,
    language: str,
    deterministic: dict[str, list[str]],
    has_dynamic_expr: bool = False,
) -> bool:
    """Return True only when static parsing misses core visual attributes or sees dynamic logic."""
    if not code or len(code.strip()) < 30:
        return False
    if has_dynamic_expr:
        return True
    if language == "svg":
        # Many icons have no visible text; only fallback if both color and structure are empty.
        return not deterministic.get("color") and not deterministic.get("structure")
    # Python plots and HTML webpages normally expose both colors and text labels.
    return (not deterministic.get("text")) or (not deterministic.get("color"))


def merge_attributes(*attribute_sets: dict[str, list[str]]) -> dict[str, list[str]]:
    merged: dict[str, set[str]] = {key: set() for key in ATTRIBUTE_KEYS}
    for attributes in attribute_sets:
        if not isinstance(attributes, dict):
            continue
        for key in ATTRIBUTE_KEYS:
            for value in attributes.get(key, []):
                text = str(value).strip()
                if text:
                    merged[key].add(text)
    return {key: sorted(merged[key]) for key in ATTRIBUTE_KEYS}


def soft_recall(predicted: dict[str, list[str]], expected: dict[str, list[str]]) -> tuple[float, dict[str, float]]:
    category_scores: dict[str, float] = {}
    for key in ATTRIBUTE_KEYS:
        expected_values = set(expected.get(key, []))
        if not expected_values:
            continue
        predicted_values = set(predicted.get(key, []))
        category_scores[key] = len(predicted_values & expected_values) / len(expected_values)
    if not category_scores:
        return 1.0, {}
    return sum(category_scores.values()) / len(category_scores), category_scores
