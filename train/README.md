# Training

HW128: single-stage RG-GRPO from Qwen3-VL-8B-Instruct, no SFT, frozen 3,000-sample set, 8 GPUs, rollout batch 128 x n=16, lr 4e-6, KL 0.002,
reward 0.05 exec + 0.60 CLIP + 0.35 symbolic attribute, reference guidance on, 128 steps. Config: `configs/unicoder_hw128_rg_grpo.json`.
