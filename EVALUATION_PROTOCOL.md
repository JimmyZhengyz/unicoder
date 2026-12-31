# Evaluation protocol (HW128)

Decoding for all generation: seed 42, T=0.7, top_p=0.9, top_k=0, presence_penalty=0, max_tokens=4096, input long side <= 2048.
Failed items stay in the denominator as 0. Frozen configs: `eval/configs/`.

| Benchmark | n | Setting | Result |
|---|---|---|---|
| ChartMimic (direct_1800) | 1800 | N=1; symmetric Matplotlib/pandas compatibility aliases; 44 execution failures = 0; High-L: gpt-4o six-dimension judge (temperature 0, detail high, <=3 attempts), 1 pair without a valid reply counted 0 | Exec 97.56 / Low-L 73.95 / High-L 75.60 |
| UniSVG (ISVGEN) | 1000 | Best-of-3 render-and-rank (seeds 42/43/44); input-image-only selector; selection hash-locked before scoring | Low-L 73.99 / High-L 89.07 / Score 83.04 |
| Design2Code | 484 | N=1, then one retry (8192 tokens) for the 57 outputs that hit the length limit (27 adopted), then deterministic CSS refinement from input-screenshot OCR anchors (model DOM/text preserved); outputs hash-locked before scoring | Block 0.8953 / Text 0.9607 / Position 0.8797 / Color 0.8852 / CLIP 0.8878 |
| ScreenBench | 220 | N=1, no retry or post-processing; ids in `eval/configs/screenbench_subset.txt` (from ScreenBench_1000) | Block 0.8133 / Text 0.9683 / Position 0.7942 / Color 0.8211 / CLIP 0.8764 |

Scorers: ChartMimic official Text/Color/Type/Layout evaluators; UniSVG official (Low-L = 0.5*(SSIM + 1 - LPIPS), High-L = CLIP ViT-L/14-336, Score = 0.4*Low-L + 0.6*High-L);
Design2Code `visual_score.py` semantics (1280x720, full page, 4096-colour pool, CLIP ViT-B/32; run on macOS ARM64 CPU);
ScreenBench: same scorer at 1920x1080, offline.
