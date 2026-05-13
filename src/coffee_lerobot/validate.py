from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Validate that a converted LeRobot dataset can be loaded.")
    parser.add_argument("--repo-id", default="local/open_coffee_machine")
    parser.add_argument("--root", type=Path, default=Path("data/lerobot/open_coffee_machine"))
    parser.add_argument("--episode", type=int, default=None)
    parser.add_argument("--skip-sample", action="store_true")
    return parser.parse_args()


def describe_value(value: Any) -> dict[str, Any] | str:
    if hasattr(value, "shape"):
        return {"type": type(value).__name__, "shape": list(value.shape), "dtype": str(value.dtype)}
    return type(value).__name__


def main() -> None:
    args = parse_args()

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    episodes = [args.episode] if args.episode is not None else None
    dataset = LeRobotDataset(args.repo_id, root=args.root, episodes=episodes)
    summary: dict[str, Any] = {
        "repo_id": args.repo_id,
        "root": str(args.root),
        "episodes": dataset.num_episodes,
        "frames": dataset.num_frames,
        "fps": dataset.fps,
        "features": dataset.features,
    }
    if not args.skip_sample and len(dataset) > 0:
        sample = dataset[0]
        summary["sample"] = {key: describe_value(value) for key, value in sample.items()}

    print(json.dumps(summary, indent=2, default=str))
