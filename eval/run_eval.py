#!/usr/bin/env python3
"""Show the frozen evaluation setting of a benchmark and the adapter command that implements it."""
import argparse, json, sys
from pathlib import Path

CFG = Path(__file__).parent / "configs"
STEPS = {
    "chartmimic": ["generate N=1 -> adapters/chartmimic.py (convert) -> adapters/chartmimic_metrics.py (Exec/Low-L; apply pipelines/chartmimic_compat_aliases.py to both scripts)",
                   "pipelines/chartmimic_high_level_judge.py --pairs PAIRS.jsonl --output high.json (OPENAI_API_KEY / OPENAI_BASE_URL)"],
    "unisvg": ["generate seeds 42/43/44 -> pipelines/unisvg_s3_selector.py --data-root D --predictions s42.jsonl s43.jsonl s44.jsonl --output s3.jsonl",
               "adapters/unisvg.py --data-root D --predictions s3.jsonl --output-dir svg -> adapters/unisvg_metrics.py"],
    "design2code": ["generate N=1 (+ retry for length-limit pages with assets/retry_template.txt) -> pipelines/design2code_refine/cli.py ocr/refine/select-retry",
                    "adapters/design2code.py (convert) -> adapters/design2code_metrics.py"],
    "screenbench": ["generate N=1 -> pipelines/screenbench_eval.py --data-root D --predictions P.jsonl --work-dir W  (220-id list; --full for all 1000)"],
}
NAMES = {"chartmimic": "chartmimic", "unisvg": "unisvg_s3", "design2code": "design2code_retry_css", "screenbench": "screenbench"}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--benchmark", choices=NAMES, required=True)
    ap.add_argument("--show-config", action="store_true", help="print the frozen config")
    ap.add_argument("--dry-run", action="store_true", help="print the adapter invocation without running")
    a = ap.parse_args()
    cfg = json.loads((CFG / f"{NAMES[a.benchmark]}.json").read_text())
    if a.show_config or a.dry_run:
        print(json.dumps(cfg, indent=2, ensure_ascii=False))
    if a.dry_run:
        print("\nsteps:")
        for s in STEPS[a.benchmark]:
            print("  " + s)
        return 0
    if not a.show_config:
        print("Use --show-config or --dry-run; scoring is performed by the adapters named in the config.", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
