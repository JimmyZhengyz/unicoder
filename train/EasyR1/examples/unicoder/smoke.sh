#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
EASYR1_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"

if [[ -n "${UNICODER_ENV_FILE:-}" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$UNICODER_ENV_FILE"
    set +a
fi
if [[ -n "${UNICODER_WANDB_ENV_FILE:-}" && -f "$UNICODER_WANDB_ENV_FILE" ]]; then
    set -a
    # shellcheck disable=SC1090
    source "$UNICODER_WANDB_ENV_FILE"
    set +a
fi
if [[ -n "${UNICODER_ENV_FILE:-}" ]]; then
    # Reload the experiment env after credentials/defaults so run-specific
    # fields such as WANDB_NAME cannot be overwritten by a shared secret file.
    set -a
    # shellcheck disable=SC1090
    source "$UNICODER_ENV_FILE"
    set +a
fi

: "${MODEL_PATH:?Set MODEL_PATH or provide UNICODER_ENV_FILE}"
: "${TRAIN_DATA:?Set TRAIN_DATA or provide UNICODER_ENV_FILE}"

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$EASYR1_ROOT"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"
export RAY_TMPDIR="${RAY_TMPDIR:-/tmp/v2c-ray}"

mkdir -p "$RAY_TMPDIR"

GPUS_PER_NODE="${GPUS_PER_NODE:-1}"
TRAINER_LOGGER="${TRAINER_LOGGER:-[\"console\"]}"
FORMAT_PROMPT="${FORMAT_PROMPT:-$EASYR1_ROOT/examples/format_prompt/vision.jinja}"
SAVE_CHECKPOINT_PATH="${SAVE_CHECKPOINT_PATH:-${UNICODER_CHECKPOINT_ROOT:-$EASYR1_ROOT/checkpoints}/v2c/v2c_smoke}"
# Keep the one-GPU checkpoint-resume path below H100 memory limits. Formal
# multi-GPU experiments override this independently through their configs.
SMOKE_FREEZE_LANGUAGE_LAYERS="${SMOKE_FREEZE_LANGUAGE_LAYERS:-34}"

cd "$EASYR1_ROOT"
python -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$TRAIN_DATA" \
    data.prompt_key=problem \
    data.answer_key=answer \
    data.format_prompt="$FORMAT_PROMPT" \
    data.shuffle=false \
    data.max_prompt_length=2048 \
    data.max_response_length=256 \
    data.rollout_batch_size=1 \
    data.filter_overlong_prompts=true \
    data.filter_overlong_prompts_workers=1 \
    worker.actor.global_batch_size=1 \
    worker.actor.micro_batch_size_per_device_for_update=1 \
    worker.actor.micro_batch_size_per_device_for_experience=1 \
    worker.actor.optim.strategy=adamw_bf16 \
    worker.actor.optim.use_kahan_summation=false \
    worker.rollout.n=2 \
    worker.rollout.tensor_parallel_size="$GPUS_PER_NODE" \
    worker.rollout.max_num_batched_tokens=4096 \
    worker.rollout.gpu_memory_utilization=0.4 \
    worker.rollout.enforce_eager=true \
    worker.actor.fsdp.torch_dtype=bfloat16 \
    worker.actor.model.freeze_vision_tower=true \
    worker.actor.model.freeze_language_layers="$SMOKE_FREEZE_LANGUAGE_LAYERS" \
    worker.actor.model.model_path="$MODEL_PATH" \
    algorithm.adv_estimator=grpo \
    algorithm.reference_guidance_enabled=false \
    worker.actor.loss_type=gspo \
    trainer.experiment_name=v2c_smoke \
    trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.total_epochs=1 \
    trainer.max_steps=1 \
    trainer.logger="$TRAINER_LOGGER" \
    trainer.project_name=v2c \
    worker.reward.reward_function="$EASYR1_ROOT/examples/reward_function/v2c_clip.py:compute_score" \
    trainer.val_before_train=false \
    trainer.val_generations_to_log=0 \
    trainer.save_checkpoint_path="$SAVE_CHECKPOINT_PATH" \
    trainer.save_freq=-1
