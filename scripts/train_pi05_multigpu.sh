#!/usr/bin/env bash
set -euo pipefail

DATASET_REPO_ID="${DATASET_REPO_ID:-local/open_coffee_machine}"
DATASET_ROOT="${DATASET_ROOT:-data/lerobot/open_coffee_machine}"
BASE_POLICY="${BASE_POLICY:-lerobot/pi05_base}"
OUTPUT_DIR="${OUTPUT_DIR:-outputs/train/pi05_open_coffee_machine}"
JOB_NAME="${JOB_NAME:-pi05_open_coffee_machine}"
MIXED_PRECISION="${MIXED_PRECISION:-bf16}"

if [[ -z "${NUM_GPUS:-}" ]]; then
  if command -v nvidia-smi >/dev/null 2>&1; then
    NUM_GPUS="$(nvidia-smi --query-gpu=name --format=csv,noheader | wc -l | tr -d ' ')"
  else
    echo "nvidia-smi was not found. Run this on a CUDA host or set NUM_GPUS explicitly." >&2
    exit 1
  fi
fi

if [[ "${NUM_GPUS}" -lt 1 ]]; then
  echo "NUM_GPUS must be >= 1" >&2
  exit 1
fi

ACCELERATE_ARGS=(--num_processes "${NUM_GPUS}" --mixed_precision "${MIXED_PRECISION}")
if [[ "${NUM_GPUS}" -gt 1 ]]; then
  ACCELERATE_ARGS=(--multi_gpu "${ACCELERATE_ARGS[@]}")
fi

TRAIN_BIN="$(uv run python -c 'import shutil; print(shutil.which("lerobot-train") or "")')"
if [[ -z "${TRAIN_BIN}" ]]; then
  echo "lerobot-train was not found. Run: uv sync" >&2
  exit 1
fi

POLICY_REPO_ARGS=(--policy.push_to_hub="${PUSH_TO_HUB:-false}")
if [[ -n "${POLICY_REPO_ID:-}" ]]; then
  POLICY_REPO_ARGS+=(--policy.repo_id="${POLICY_REPO_ID}")
fi

RESUME_ARGS=()
if [[ "${RESUME:-false}" == "true" ]]; then
  RESUME_ARGS+=(--resume=true)
fi

uv run accelerate launch \
  "${ACCELERATE_ARGS[@]}" \
  "${TRAIN_BIN}" \
  --dataset.repo_id="${DATASET_REPO_ID}" \
  --dataset.root="${DATASET_ROOT}" \
  --dataset.use_imagenet_stats=true \
  --policy.type=pi05 \
  --policy.pretrained_path="${BASE_POLICY}" \
  --policy.device=cuda \
  --policy.dtype="${POLICY_DTYPE:-bfloat16}" \
  --policy.gradient_checkpointing="${GRADIENT_CHECKPOINTING:-true}" \
  --policy.compile_model="${COMPILE_MODEL:-false}" \
  --policy.freeze_vision_encoder="${FREEZE_VISION_ENCODER:-false}" \
  --policy.train_expert_only="${TRAIN_EXPERT_ONLY:-false}" \
  --batch_size="${BATCH_SIZE:-1}" \
  --steps="${STEPS:-30000}" \
  --save_freq="${SAVE_FREQ:-5000}" \
  --log_freq="${LOG_FREQ:-50}" \
  --eval_freq="${EVAL_FREQ:-0}" \
  --num_workers="${NUM_WORKERS:-8}" \
  --output_dir="${OUTPUT_DIR}" \
  --job_name="${JOB_NAME}" \
  --wandb.enable="${WANDB_ENABLE:-false}" \
  "${POLICY_REPO_ARGS[@]}" \
  "${RESUME_ARGS[@]}" \
  "$@"
