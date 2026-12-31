# UniCoder training on EasyR1

This directory vendors EasyR1 at upstream commit
`8b4ed1820dfe91f72f97f4b8f125469931cf3d52` and layers the private UniCoder
training implementation on top.

## UniCoder-specific areas

- `verl/trainer/ray_trainer.py`: early reward computation and configurable
  reference-guided rollout replacement.
- `verl/workers/reward/function.py`: passes visual inputs to batch reward
  functions.
- `verl/utils/dataset.py`: accepts image paths wrapped in a one-element list.
- `examples/reward_function/v2c_clip.py`: execution plus CLIP reward (v0).
- `examples/reward_function/v2c.py`: execution, CLIP, and symbolic attribute
  reward (v1).
- `examples/reward_function/clip.py`: earlier batched CLIP prototype, retained
  for experiment archaeology.
- `examples/unicoder/`: maintained launch scripts and environment template.
- `tests/unicoder/`: opt-in integration tests for visual rewards.

The files named `*_original.py` from the source folder are intentionally not
included. They were byte-for-byte copies of the imported upstream revision and
are recoverable from Git history.

## Environment

The reference training environment uses Python 3.11,
PyTorch 2.9.1 + CUDA 12.9, Transformers 4.57.6, and vLLM 0.15.1, along with the
evaluation and rendering dependencies.

The environment's core GPU stack is newer than the versions pinned in
`requirements.txt`. Keep the environment-provided core packages and install this
checkout without dependency resolution:

```bash
cd /path/to/UniCoder/train/EasyR1
python -m pip install --no-deps -e .
```

CairoSVG requires the system libraries `libcairo2` and `libpango-1.0-0`
(installable via your OS package manager or container image).
Do not force conda-forge Cairo packages into an existing GPU image environment;
doing so may replace pinned low-level ABI packages.

The reference image may report pip metadata conflicts around protobuf/vLLM and
NumPy/OpenCV, and the editable EasyR1 metadata still reflects the older core
pins. CUDA tensor execution, trainer imports, SVG rendering, the evaluation
wrapper, ChartMimic's color metric, and API-client imports have been smoke
tested.

## Project configuration

Provide project paths through an external environment file:

```bash
cd /path/to/UniCoder/train/EasyR1
cp examples/unicoder/env.example /path/to/unicoder/env
```

Edit the external environment file and launch with:

```bash
UNICODER_ENV_FILE=/path/to/unicoder/env \
  bash examples/unicoder/train_v1.sh
```

## Security boundary

Visual-code rewards execute model-generated Python or SVG. Run them only inside
an isolated worker/container with no production credentials and with the minimum
required filesystem access. Environment variables used by the attribute reward are
documented in `examples/unicoder/env.example`; never put their values in Git.

## Upstream synchronization

Keep UniCoder changes as focused commits. When updating EasyR1, record the new
upstream commit here and in the root `THIRD_PARTY_NOTICES.md`, then run syntax,
unit, and GPU smoke tests before merging.
