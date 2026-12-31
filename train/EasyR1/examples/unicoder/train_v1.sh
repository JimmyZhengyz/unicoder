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
: "${VAL_DATA:?Set VAL_DATA or provide UNICODER_ENV_FILE}"
: "${ATTRIBUTE_API_KEY:?Set ATTRIBUTE_API_KEY for the self-hosted symbolic attribute reward}"
: "${ATTRIBUTE_API_BASE_URL:?Set ATTRIBUTE_API_BASE_URL for the self-hosted symbolic attribute reward}"
: "${ATTRIBUTE_MODEL_NAME:?Set ATTRIBUTE_MODEL_NAME for the self-hosted symbolic attribute reward}"

export PYTHONPATH="${PYTHONPATH:+$PYTHONPATH:}$EASYR1_ROOT"
export HF_ENDPOINT="${HF_ENDPOINT:-https://huggingface.co}"

GPUS_PER_NODE="${GPUS_PER_NODE:-8}"
TRAINER_LOGGER="${TRAINER_LOGGER:-[\"console\"]}"
FORMAT_PROMPT="${FORMAT_PROMPT:-$EASYR1_ROOT/examples/format_prompt/vision.jinja}"
SAVE_FREQ="${SAVE_FREQ:--1}"
SAVE_CHECKPOINT_PATH="${SAVE_CHECKPOINT_PATH:-${UNICODER_CHECKPOINT_ROOT:-$EASYR1_ROOT/checkpoints}/unicoder/v1}"
EXPERIMENT_NAME="${EXPERIMENT_NAME:-unicoder_v1}"
PROJECT_NAME="${PROJECT_NAME:-unicoder}"
MAX_STEPS="${MAX_STEPS:-null}"
MAX_PROMPT_LENGTH="${MAX_PROMPT_LENGTH:-8192}"
MAX_RESPONSE_LENGTH="${MAX_RESPONSE_LENGTH:-4048}"
ROLLOUT_BATCH_SIZE="${ROLLOUT_BATCH_SIZE:-32}"
GLOBAL_BATCH_SIZE="${GLOBAL_BATCH_SIZE:-32}"
ROLLOUT_N="${ROLLOUT_N:-5}"
ROLLOUT_MAX_NUM_BATCHED_TOKENS="${ROLLOUT_MAX_NUM_BATCHED_TOKENS:-16384}"
ROLLOUT_GPU_MEMORY_UTILIZATION="${ROLLOUT_GPU_MEMORY_UTILIZATION:-0.6}"
TENSOR_PARALLEL_SIZE="${TENSOR_PARALLEL_SIZE:-2}"

cd "$EASYR1_ROOT"
python -m verl.trainer.main \
    config=examples/config.yaml \
    data.train_files="$TRAIN_DATA" \
    data.val_files="$VAL_DATA" \
    data.prompt_key=problem \
    data.answer_key=answer \
    data.format_prompt="$FORMAT_PROMPT" \
    data.max_prompt_length="$MAX_PROMPT_LENGTH" \
    data.max_response_length="$MAX_RESPONSE_LENGTH" \
    data.rollout_batch_size="$ROLLOUT_BATCH_SIZE" \
    data.filter_overlong_prompts=true \
    data.filter_overlong_prompts_workers=1 \
    worker.actor.global_batch_size="$GLOBAL_BATCH_SIZE" \
    worker.rollout.n="$ROLLOUT_N" \
    worker.rollout.max_num_batched_tokens="$ROLLOUT_MAX_NUM_BATCHED_TOKENS" \
    worker.rollout.gpu_memory_utilization="$ROLLOUT_GPU_MEMORY_UTILIZATION" \
    worker.rollout.tensor_parallel_size="$TENSOR_PARALLEL_SIZE" \
    worker.actor.fsdp.torch_dtype=bfloat16 \
    worker.actor.model.model_path="$MODEL_PATH" \
    algorithm.adv_estimator=grpo \
    algorithm.reference_guidance_enabled=true \
    algorithm.reference_guidance_threshold=1.0 \
    algorithm.reference_guidance_reward=1.0 \
    worker.actor.loss_type=gspo \
    trainer.experiment_name="$EXPERIMENT_NAME" \
    trainer.n_gpus_per_node="$GPUS_PER_NODE" \
    trainer.total_epochs=1 \
    trainer.max_steps="$MAX_STEPS" \
    trainer.logger="$TRAINER_LOGGER" \
    trainer.project_name="$PROJECT_NAME" \
    trainer.save_freq="$SAVE_FREQ" \
    trainer.save_checkpoint_path="$SAVE_CHECKPOINT_PATH" \
    worker.reward.reward_function="$EASYR1_ROOT/examples/reward_function/v2c.py:compute_score" \
    trainer.val_before_train=false \
    trainer.val_generations_to_log=0
