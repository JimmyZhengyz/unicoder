# Design2Code retry + CSS refinement

Per-page tools (loop over your 484 pages):
1. Generate round 1 (N=1, 4096). For outputs with `finish_reason == length`, generate once more with `assets/retry_template.txt` (8192 tokens).
2. `python cli.py ocr --image page.png --out page.ocr.json` (macOS Apple Vision CPU; OCR JSON can be supplied from elsewhere on other platforms).
3. `python cli.py refine --html round1.html --image page.png --ocr page.ocr.json --rick-jpg rick.jpg --out refined.html`
4. For truncated pages: `python cli.py select-retry --base-html refined_round1.html --retry-response retry.txt --retry-finish stop|length --image page.png --ocr page.ocr.json --rick-jpg rick.jpg --out chosen.html`
5. Hash-lock the chosen HTML files, then score with `adapters/design2code_metrics.py`.

Requires playwright + Chromium (`PWEXE` optional), beautifulsoup4, numpy, pillow. Optional `DESIGN2CODE_SOURCE_ROOT` enables Design2Code's own dedup check in the integrity guard.
