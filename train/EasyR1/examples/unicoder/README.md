# UniCoder launch scripts

- `smoke.sh`: small one-epoch execution/CLIP smoke run.
- `train_v0.sh`: execution plus CLIP reward.
- `train_v1.sh`: execution, CLIP, symbolic attribute reward, and
  reference-guided rollout replacement.

Copy `env.example` to a file outside the repository and point
`UNICODER_ENV_FILE` to it. Shell tracing is deliberately disabled so credentials
are not written to logs.

The shell files above are historical anchors.  New experiments must use
`scripts/unicoder/run_experiment.py` with `reproduction/experiment-matrix.json`
so that the resolved configuration, seed, Git SHA, hardware, data paths, and
checkpoint destination are captured in a run manifest.
