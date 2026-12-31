#!/usr/bin/env python3
"""Design2Code retry + non-destructive CSS refinement (per page).

  ocr           PNG -> OCR JSON {full, tiled}            (macOS Apple Vision, CPU)
  refine        HTML + PNG + OCR JSON -> refined HTML    (model DOM / visible text preserved; asserted)
  select-retry  base HTML + retry response + PNG + OCR JSON -> chosen HTML + decision record

Environment: PWEXE (optional Chromium path), DESIGN2CODE_SOURCE_ROOT (optional, enables Design2Code's dedup check).
The retry prompt is assets/retry_template.txt ({w} x {h} are the input screenshot size; generate with max_tokens=8192).
Hash-lock the chosen HTML files before scoring.
"""
import argparse, hashlib, json, sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))


def cmd_ocr(a):
    from vision_ocr import recognize_full_and_tiled
    png = a.image.read_bytes()
    full, tiled = recognize_full_and_tiled(png)
    a.out.write_text(json.dumps({"image": hashlib.sha256(png).hexdigest(), "full": full, "tiled": tiled}))
    print(f"full={len(full)} tiled={len(tiled)}")


def _runner(a):
    from browser import Runner
    return Runner(a.rick_jpg)


def cmd_refine(a):
    from css_refiner import refine_html
    png, ocr = a.image.read_bytes(), json.loads(a.ocr.read_text())
    assert ocr["image"] == hashlib.sha256(png).hexdigest(), "OCR JSON does not belong to this image"
    b = _runner(a)
    try:
        out, meta = refine_html(b, a.html.read_text(), png, ocr["full"], ocr["tiled"])
    finally:
        b.close()
    a.out.write_text(out)
    a.out.with_suffix(".sha256").write_text(hashlib.sha256(out.encode()).hexdigest() + "  " + a.out.name + "\n")
    print(json.dumps(meta, default=str)[:400])


def cmd_select(a):
    from retry_selector import choose
    png, ocr = a.image.read_bytes(), json.loads(a.ocr.read_text())
    assert ocr["image"] == hashlib.sha256(png).hexdigest(), "OCR JSON does not belong to this image"
    b = _runner(a)
    try:
        out, rec = choose(b, a.base_html.read_text(), a.retry_response.read_text(), a.retry_finish, png, ocr["full"], ocr["tiled"])
    finally:
        b.close()
    a.out.write_text(out)
    a.out.with_suffix(".decision.json").write_text(json.dumps(rec, default=str, indent=1))
    a.out.with_suffix(".sha256").write_text(hashlib.sha256(out.encode()).hexdigest() + "  " + a.out.name + "\n")
    print("used retry:", rec["used"], rec["why"])


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    o = sub.add_parser("ocr"); o.add_argument("--image", type=Path, required=True); o.add_argument("--out", type=Path, required=True); o.set_defaults(f=cmd_ocr)
    r = sub.add_parser("refine")
    r.add_argument("--html", type=Path, required=True); r.add_argument("--image", type=Path, required=True)
    r.add_argument("--ocr", type=Path, required=True); r.add_argument("--rick-jpg", type=Path, required=True); r.add_argument("--out", type=Path, required=True)
    r.set_defaults(f=cmd_refine)
    s = sub.add_parser("select-retry")
    s.add_argument("--base-html", type=Path, required=True); s.add_argument("--retry-response", type=Path, required=True)
    s.add_argument("--retry-finish", choices=["stop", "length"], required=True); s.add_argument("--image", type=Path, required=True)
    s.add_argument("--ocr", type=Path, required=True); s.add_argument("--rick-jpg", type=Path, required=True); s.add_argument("--out", type=Path, required=True)
    s.set_defaults(f=cmd_select)
    a = ap.parse_args()
    a.f(a)


if __name__ == "__main__":
    main()
