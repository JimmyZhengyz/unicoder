#!/usr/bin/env python3
"""ScreenBench evaluation: 220-item list (eval/configs/screenbench_subset.txt) of ScreenBench_1000 by default.

Steps: filter predictions to the list (ids normalised), convert responses to HTML with adapters/screenbench.py,
score with adapters/design2code_metrics.py (--benchmark screenbench, 1920x1080, full_page, offline).
Use --full to score all 1000 items. Extra arguments after `--` are forwarded to the metrics script (e.g. CLIP weights).

  python screenbench_eval.py --data-root DATA --predictions preds.jsonl --work-dir out -- --output out/metrics.json
"""
import argparse, json, subprocess, sys, unicodedata
from pathlib import Path

EVAL = Path(__file__).resolve().parents[1]
ALIASES = {"screenbench:5/5_docsgithubcom_en-US": "screenbench:5/5_docsgithubcom_en"}


def normalize_id(sample_id: str) -> str:
    sample_id = unicodedata.normalize("NFC", sample_id)
    return ALIASES.get(sample_id, sample_id)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--data-root", type=Path, required=True)
    ap.add_argument("--predictions", type=Path, required=True)
    ap.add_argument("--work-dir", type=Path, required=True)
    ap.add_argument("--subset", type=Path, default=EVAL / "configs" / "screenbench_subset.txt")
    ap.add_argument("--full", action="store_true", help="score all 1000 items instead of the subset list")
    a, extra = ap.parse_known_args()
    extra = [x for x in extra if x != "--"]
    a.work_dir.mkdir(parents=True, exist_ok=True)
    preds = a.predictions
    if not a.full:
        keep = {normalize_id(l.strip()) for l in a.subset.read_text(encoding="utf-8").splitlines() if l.strip()}
        preds = a.work_dir / "predictions.subset.jsonl"
        n = 0
        with a.predictions.open(encoding="utf-8") as src, preds.open("w", encoding="utf-8") as dst:
            for line in src:
                r = json.loads(line)
                if normalize_id(r["sample_id"]) in keep:
                    dst.write(line)
                    n += 1
        print(f"subset: kept {n}/{len(keep)} ids")
    conv = a.work_dir / "html"
    subprocess.call([sys.executable, str(EVAL / "adapters" / "screenbench.py"), "--data-root", str(a.data_root),
                     "--predictions", str(preds), "--output-dir", str(conv)])  # exit 1 only flags items outside the subset
    cmd = [sys.executable, str(EVAL / "adapters" / "design2code_metrics.py"), "--benchmark", "screenbench",
           "--data-root", str(a.data_root), "--prediction-dir", str(conv), "--viewport", "1920", "1080"]
    if not a.full:
        cmd.append("--allow-partial")
    raise SystemExit(subprocess.call(cmd + extra))


if __name__ == "__main__":
    main()
