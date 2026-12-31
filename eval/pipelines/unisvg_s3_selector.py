#!/usr/bin/env python3
"""Zero-GT Render-and-Rank Best-of-3 selector for UniSVG (S3).

For every sample the K candidate responses (seeds 42/43/44, in that order) are normalised with the adapter's
`normalize_svg_response`, rendered on white at 336x336 (external URLs blocked), box-downscaled to 12/24/48 and compared
with the source image on inverted RGB:
    sim(a, b) = 2<a,b> / max(1e-8, |a|^2 + |b|^2), averaged over the three scales.
Render failure -> -1. Ties -> earlier seed. No metric, reference SVG or score is read.

Output: a predictions JSONL (same schema as the inputs, plus `selected_seed`) that can be passed to
eval/adapters/unisvg.py, and a `.sha256` lock written next to it (lock the selection before scoring).

Example:
  python unisvg_s3_selector.py --data-root DATA --predictions seed42.jsonl seed43.jsonl seed44.jsonl --output s3.jsonl
`DATA/examples.jsonl` records must give the source image path in `image` (relative to DATA).
"""
import argparse, hashlib, io, json, sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "adapters"))
from unisvg import normalize_svg_response  # noqa: E402

SCALES = (12, 24, 48)


def feat(im):
    return [(1 - np.asarray(im.resize((n, n), Image.Resampling.BOX), dtype=np.float32) / 255).reshape(-1) for n in SCALES]


def render(svg_text):
    from cairosvg.surface import PNGSurface

    def reject(*a, **k):
        raise ValueError("external URLs are blocked")

    png = PNGSurface.convert(bytestring=svg_text.encode(), output_width=336, output_height=336,
                             background_color="white", url_fetcher=reject, unsafe=False)
    return Image.open(io.BytesIO(png)).convert("RGB")


def similarity(src_feats, im):
    return sum(2 * float(x @ y) / max(1e-8, float(x @ x + y @ y)) for x, y in zip(src_feats, feat(im))) / len(SCALES)


def score_response(src_feats, response):
    try:
        svg, _ = normalize_svg_response(response)
        return similarity(src_feats, render(svg))
    except Exception:
        return -1.0


def select(source_feats, candidates):
    """candidates: list of (seed, response) in priority order. Returns (index, scores)."""
    scores = [score_response(source_feats, r) for _, r in candidates]
    best = 0
    for i, s in enumerate(scores):
        if s > scores[best]:  # strict: earlier seed wins ties
            best = i
    return best, scores


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, nargs="+", required=True, help="one JSONL per seed, priority order")
    ap.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    ap.add_argument("--output", type=Path, required=True)
    a = ap.parse_args()
    if len(a.seeds) != len(a.predictions):
        ap.error("--seeds and --predictions must have the same length")
    runs = [{json.loads(l)["sample_id"]: json.loads(l) for l in p.open(encoding="utf-8")} for p in a.predictions]
    examples = {}
    for line in (a.data_root / "examples.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        examples[r["sample_id"]] = r
    out, counts = [], {s: 0 for s in a.seeds}
    for sid in sorted(runs[0]):
        with Image.open(a.data_root / examples[sid]["image"]) as im:
            sf = feat(im.convert("RGB"))
        cands = [(s, run[sid].get("response", "")) for s, run in zip(a.seeds, runs)]
        i, scores = select(sf, cands)
        rec = dict(runs[i][sid], selected_seed=a.seeds[i], selector_scores=dict(zip(map(str, a.seeds), scores)))
        counts[a.seeds[i]] += 1
        out.append(rec)
    a.output.write_text("".join(json.dumps(r, ensure_ascii=False, sort_keys=True) + "\n" for r in out), encoding="utf-8")
    digest = hashlib.sha256(a.output.read_bytes()).hexdigest()
    a.output.with_suffix(".sha256").write_text(f"{digest}  {a.output.name}\n")
    print(f"{len(out)} selected; per-seed counts {counts}; sha256={digest}")


if __name__ == "__main__":
    main()
