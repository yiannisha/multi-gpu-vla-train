from __future__ import annotations

import bisect
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

NANOSECONDS_PER_SECOND = 1_000_000_000


@dataclass(frozen=True)
class TimedPath:
    timestamp_ns: int
    path: Path


@dataclass(frozen=True)
class JointTimeline:
    names: list[str]
    timestamps_ns: list[int]
    positions: list[np.ndarray]


def read_json(path: Path) -> Any:
    with path.open() as file:
        return json.load(file)


def iter_episode_dirs(input_root: Path) -> list[Path]:
    return sorted(path for path in input_root.iterdir() if path.is_dir())


def parse_image_timestamp_ns(path: Path) -> int:
    return int(path.stem.split("_", maxsplit=1)[0])


def load_image_timeline(episode_dir: Path, camera: str) -> list[TimedPath]:
    image_dir = episode_dir / "images" / camera
    if not image_dir.exists():
        return []
    return [TimedPath(parse_image_timestamp_ns(path), path) for path in sorted(image_dir.glob("*.jpg"))]


def discover_cameras(input_root: Path) -> list[str]:
    cameras: set[str] = set()
    for episode_dir in iter_episode_dirs(input_root):
        images_dir = episode_dir / "images"
        if images_dir.exists():
            cameras.update(path.name for path in images_dir.iterdir() if path.is_dir())
    return sorted(cameras)


def ros_stamp_to_ns(stamp: dict[str, int]) -> int:
    if "nanoseconds" in stamp:
        return int(stamp["nanoseconds"])
    return int(stamp["sec"]) * NANOSECONDS_PER_SECOND + int(stamp["nanosec"])


def joint_message_timestamp_ns(message: dict[str, Any]) -> int:
    if "recorder_receive_time" in message:
        return ros_stamp_to_ns(message["recorder_receive_time"])
    return ros_stamp_to_ns(message["header"]["stamp"])


def load_joint_timeline(path: Path) -> JointTimeline | None:
    messages = read_json(path)
    if not messages:
        return None

    joint_names = list(messages[0]["name"])
    timestamps_ns: list[int] = []
    positions: list[np.ndarray] = []

    for message in messages:
        if list(message["name"]) != joint_names:
            raise ValueError(f"Inconsistent joint names in {path}")
        timestamps_ns.append(joint_message_timestamp_ns(message))
        positions.append(np.asarray(message["position"], dtype=np.float32))

    return JointTimeline(names=joint_names, timestamps_ns=timestamps_ns, positions=positions)


def nearest_index(timestamps_ns: list[int], target_ns: int) -> tuple[int, int]:
    if not timestamps_ns:
        raise ValueError("Cannot search an empty timestamp list")

    insertion_index = bisect.bisect_left(timestamps_ns, target_ns)
    candidates = []
    if insertion_index < len(timestamps_ns):
        candidates.append(insertion_index)
    if insertion_index > 0:
        candidates.append(insertion_index - 1)

    best_index = min(candidates, key=lambda candidate: abs(timestamps_ns[candidate] - target_ns))
    return best_index, abs(timestamps_ns[best_index] - target_ns)


def summarize_source(input_root: Path) -> dict[str, Any]:
    episode_dirs = iter_episode_dirs(input_root)
    cameras = discover_cameras(input_root)
    empty_joint_episodes = 0
    nonempty_joint_episodes = 0
    joint_message_counts: list[int] = []
    image_counts_by_camera = {camera: [] for camera in cameras}
    joint_name_variants: set[tuple[str, ...]] = set()

    for episode_dir in episode_dirs:
        joint_states = read_json(episode_dir / "joint_states.json")
        if joint_states:
            nonempty_joint_episodes += 1
            joint_message_counts.append(len(joint_states))
            joint_name_variants.add(tuple(joint_states[0]["name"]))
        else:
            empty_joint_episodes += 1
            joint_message_counts.append(0)

        for camera in cameras:
            image_counts_by_camera[camera].append(len(load_image_timeline(episode_dir, camera)))

    def count_stats(counts: list[int]) -> dict[str, float | int]:
        if not counts:
            return {"min": 0, "max": 0, "total": 0, "mean": 0.0}
        return {
            "min": min(counts),
            "max": max(counts),
            "total": sum(counts),
            "mean": round(sum(counts) / len(counts), 2),
        }

    return {
        "input_root": str(input_root),
        "episodes": len(episode_dirs),
        "episodes_with_joint_states": nonempty_joint_episodes,
        "episodes_without_joint_states": empty_joint_episodes,
        "cameras": cameras,
        "joint_messages": count_stats(joint_message_counts),
        "images": {camera: count_stats(counts) for camera, counts in image_counts_by_camera.items()},
        "joint_name_variants": len(joint_name_variants),
        "joint_names": list(next(iter(joint_name_variants), ())),
    }
