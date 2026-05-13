# pi0.5 finetuning on `open_coffee_machine`

This repo converts the raw `open_coffee_machine/episode_*` recordings into a LeRobot v3 dataset and launches multi-GPU pi0.5 finetuning with `uv`.

## Setup

```bash
uv python install 3.12
uv sync
```

## Inspect and convert

```bash
uv run coffee-inspect open_coffee_machine
./scripts/convert_open_coffee_machine.sh --overwrite
uv run coffee-validate --repo-id local/open_coffee_machine --root data/lerobot/open_coffee_machine
```

The converter skips the 11 source episodes with empty `joint_states.json`, aligns all four cameras to `zed_left`, and writes `action` as the next aligned joint-position vector because the raw dump does not contain commanded actions.

## Multi-GPU train

Run this on a CUDA host with the converted dataset present:

```bash
NUM_GPUS=8 BATCH_SIZE=1 STEPS=30000 ./scripts/train_pi05_multigpu.sh
```

Useful overrides:

```bash
TRAIN_EXPERT_ONLY=true FREEZE_VISION_ENCODER=true NUM_GPUS=4 ./scripts/train_pi05_multigpu.sh
WANDB_ENABLE=true POLICY_REPO_ID="$HF_USER/pi05_open_coffee_machine" PUSH_TO_HUB=true ./scripts/train_pi05_multigpu.sh
```

## Notes

- `pyproject.toml` pins LeRobot to Hugging Face `main` commit `9db9c35` because that source exposes `policy.type=pi05` and the current dataset v3 writer.
- Training uses Accelerate through `uv run accelerate launch`; no conda environment is required.
- Sources checked: LeRobot multi-GPU docs at `https://huggingface.co/docs/lerobot/en/multi_gpu_training`, LeRobot dataset v3 docs at `https://huggingface.co/docs/lerobot/lerobot-dataset-v3`, and current source at `https://github.com/huggingface/lerobot`.
