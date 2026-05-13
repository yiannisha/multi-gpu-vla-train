from __future__ import annotations

import argparse
import json
import logging
import shutil
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from PIL import Image
from tqdm import tqdm

from coffee_lerobot.raw import (
    TimedPath,
    discover_cameras,
    iter_episode_dirs,
    load_image_timeline,
    load_joint_timeline,
    nearest_index,
    read_json,
    summarize_source,
)

LOGGER = logging.getLogger(__name__)


@dataclass
class EpisodeReport:
    episode: str
    status: str
    frames_added: int = 0
    frames_skipped: int = 0
    reason: str | None = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Convert open_coffee_machine recordings to LeRobotDataset v3."
    )
    parser.add_argument("--input-root", type=Path, default=Path("open_coffee_machine"))
    parser.add_argument("--output-root", type=Path, default=Path("data/lerobot/open_coffee_machine"))
    parser.add_argument("--repo-id", default="local/open_coffee_machine")
    parser.add_argument("--task", default="open the coffee machine")
    parser.add_argument("--robot-type", default="openarm_bimanual")
    parser.add_argument("--fps", type=int, default=30)
    parser.add_argument("--cameras", nargs="*", default=None)
    parser.add_argument("--reference-camera", default="zed_left")
    parser.add_argument("--action-offset-frames", type=int, default=1)
    parser.add_argument("--frame-stride", type=int, default=1)
    parser.add_argument("--max-image-skew-ms", type=float, default=80.0)
    parser.add_argument("--max-state-skew-ms", type=float, default=25.0)
    parser.add_argument("--min-frames-per-episode", type=int, default=8)
    parser.add_argument("--max-episodes", type=int, default=None)
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument(
        "--use-images",
        action="store_true",
        help="Store image columns instead of encoded videos.",
    )
    parser.add_argument("--vcodec", default="auto")
    parser.add_argument("--batch-encoding-size", type=int, default=1)
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--no-parallel-encoding", action="store_true")
    parser.add_argument("--log-level", default="INFO")
    return parser.parse_args()


def select_cameras(input_root: Path, requested_cameras: list[str] | None) -> list[str]:
    available_cameras = discover_cameras(input_root)
    if requested_cameras:
        missing_cameras = sorted(set(requested_cameras) - set(available_cameras))
        if missing_cameras:
            raise ValueError(f"Requested cameras are missing from source dataset: {missing_cameras}")
        return requested_cameras
    return available_cameras


def load_rgb_image(path: Path) -> Image.Image:
    with Image.open(path) as image:
        return image.convert("RGB")


def get_camera_shapes(input_root: Path, cameras: list[str]) -> dict[str, tuple[int, int, int]]:
    shapes: dict[str, tuple[int, int, int]] = {}
    for camera in cameras:
        for episode_dir in iter_episode_dirs(input_root):
            timeline = load_image_timeline(episode_dir, camera)
            if not timeline:
                continue
            with Image.open(timeline[0].path) as image:
                width, height = image.size
            shapes[camera] = (height, width, 3)
            break
        if camera not in shapes:
            raise ValueError(f"No images found for camera {camera!r}")
    return shapes


def get_joint_names(input_root: Path) -> list[str]:
    for episode_dir in iter_episode_dirs(input_root):
        timeline = load_joint_timeline(episode_dir / "joint_states.json")
        if timeline is not None:
            return timeline.names
    raise ValueError("No episodes with joint states were found")


def build_features(
    joint_names: list[str],
    camera_shapes: dict[str, tuple[int, int, int]],
    use_videos: bool,
) -> dict[str, dict[str, Any]]:
    vector_feature = {
        "dtype": "float32",
        "shape": (len(joint_names),),
        "names": joint_names,
    }
    features: dict[str, dict[str, Any]] = {
        "observation.state": vector_feature,
        "action": vector_feature,
    }
    for camera, shape in camera_shapes.items():
        features[f"observation.images.{camera}"] = {
            "dtype": "video" if use_videos else "image",
            "shape": shape,
            "names": ["height", "width", "channels"],
        }
    return features


def nearest_timed_path(
    timeline: list[TimedPath],
    timestamp_ns: int,
    max_skew_ns: int,
) -> TimedPath | None:
    timestamps = [item.timestamp_ns for item in timeline]
    match_index, skew_ns = nearest_index(timestamps, timestamp_ns)
    if skew_ns > max_skew_ns:
        return None
    return timeline[match_index]


def convert_episode(
    dataset: Any,
    episode_dir: Path,
    cameras: list[str],
    reference_camera: str,
    task: str,
    action_offset_frames: int,
    frame_stride: int,
    max_image_skew_ns: int,
    max_state_skew_ns: int,
    min_frames_per_episode: int,
    parallel_encoding: bool,
) -> EpisodeReport:
    joint_timeline = load_joint_timeline(episode_dir / "joint_states.json")
    if joint_timeline is None:
        return EpisodeReport(episode=episode_dir.name, status="skipped", reason="empty joint_states.json")

    image_timelines = {camera: load_image_timeline(episode_dir, camera) for camera in cameras}
    missing_cameras = [camera for camera, timeline in image_timelines.items() if not timeline]
    if missing_cameras:
        return EpisodeReport(
            episode=episode_dir.name,
            status="skipped",
            reason=f"missing images for cameras: {missing_cameras}",
        )

    reference_timeline = image_timelines[reference_camera]
    usable_reference_count = len(reference_timeline) - max(action_offset_frames, 0)
    if usable_reference_count < min_frames_per_episode:
        return EpisodeReport(
            episode=episode_dir.name,
            status="skipped",
            reason=f"only {usable_reference_count} usable reference frames",
        )

    frames_added = 0
    frames_skipped = 0

    for reference_index in range(0, usable_reference_count, frame_stride):
        reference_item = reference_timeline[reference_index]
        action_reference_index = min(reference_index + action_offset_frames, len(reference_timeline) - 1)
        action_reference_item = reference_timeline[action_reference_index]

        state_index, state_skew_ns = nearest_index(joint_timeline.timestamps_ns, reference_item.timestamp_ns)
        action_index, action_skew_ns = nearest_index(
            joint_timeline.timestamps_ns,
            action_reference_item.timestamp_ns,
        )
        if state_skew_ns > max_state_skew_ns or action_skew_ns > max_state_skew_ns:
            frames_skipped += 1
            continue

        matched_images: dict[str, TimedPath] = {}
        for camera, timeline in image_timelines.items():
            matched_image = nearest_timed_path(timeline, reference_item.timestamp_ns, max_image_skew_ns)
            if matched_image is None:
                frames_skipped += 1
                matched_images = {}
                break
            matched_images[camera] = matched_image
        if not matched_images:
            continue

        frame = {
            "observation.state": joint_timeline.positions[state_index].astype(np.float32),
            "action": joint_timeline.positions[action_index].astype(np.float32),
            "task": task,
        }
        for camera, timed_path in matched_images.items():
            frame[f"observation.images.{camera}"] = load_rgb_image(timed_path.path)

        dataset.add_frame(frame)
        frames_added += 1

    if frames_added < min_frames_per_episode:
        dataset.clear_episode_buffer()
        return EpisodeReport(
            episode=episode_dir.name,
            status="skipped",
            frames_added=frames_added,
            frames_skipped=frames_skipped,
            reason=f"only {frames_added} aligned frames after filtering",
        )

    dataset.save_episode(parallel_encoding=parallel_encoding)
    return EpisodeReport(
        episode=episode_dir.name,
        status="converted",
        frames_added=frames_added,
        frames_skipped=frames_skipped,
    )


def write_report(output_root: Path, args: argparse.Namespace, reports: list[EpisodeReport]) -> None:
    report = {
        "args": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()},
        "episodes": [asdict(report_item) for report_item in reports],
        "converted_episodes": sum(1 for report_item in reports if report_item.status == "converted"),
        "converted_frames": sum(
            report_item.frames_added for report_item in reports if report_item.status == "converted"
        ),
    }
    with (output_root / "conversion_report.json").open("w") as file:
        json.dump(report, file, indent=2)


def main() -> None:
    args = parse_args()
    logging.basicConfig(level=args.log_level.upper(), format="%(levelname)s %(message)s")

    if args.frame_stride < 1:
        raise ValueError("--frame-stride must be >= 1")
    if args.action_offset_frames < 0:
        raise ValueError("--action-offset-frames must be >= 0")

    cameras = select_cameras(args.input_root, args.cameras)
    if args.reference_camera not in cameras:
        raise ValueError(f"Reference camera {args.reference_camera!r} is not in selected cameras {cameras}")

    source_summary = summarize_source(args.input_root)
    LOGGER.info("Source summary: %s", json.dumps(source_summary, indent=2))

    if args.dry_run:
        return

    if args.output_root.exists():
        if not args.overwrite:
            raise FileExistsError(f"{args.output_root} already exists. Pass --overwrite to replace it.")
        shutil.rmtree(args.output_root)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    joint_names = get_joint_names(args.input_root)
    camera_shapes = get_camera_shapes(args.input_root, cameras)
    features = build_features(joint_names, camera_shapes, use_videos=not args.use_images)
    episode_dirs = iter_episode_dirs(args.input_root)
    if args.max_episodes is not None:
        episode_dirs = episode_dirs[: args.max_episodes]

    dataset = LeRobotDataset.create(
        repo_id=args.repo_id,
        fps=args.fps,
        features=features,
        root=args.output_root,
        robot_type=args.robot_type,
        use_videos=not args.use_images,
        image_writer_processes=args.image_writer_processes,
        image_writer_threads=args.image_writer_threads,
        batch_encoding_size=args.batch_encoding_size,
        vcodec=args.vcodec,
    )

    reports: list[EpisodeReport] = []
    try:
        for episode_dir in tqdm(episode_dirs, desc="Converting episodes"):
            metadata = read_json(episode_dir / "metadata.json")
            task = args.task or metadata.get("subtask", "open_coffee_machine").replace("_", " ")
            reports.append(
                convert_episode(
                    dataset=dataset,
                    episode_dir=episode_dir,
                    cameras=cameras,
                    reference_camera=args.reference_camera,
                    task=task,
                    action_offset_frames=args.action_offset_frames,
                    frame_stride=args.frame_stride,
                    max_image_skew_ns=int(args.max_image_skew_ms * 1_000_000),
                    max_state_skew_ns=int(args.max_state_skew_ms * 1_000_000),
                    min_frames_per_episode=args.min_frames_per_episode,
                    parallel_encoding=not args.no_parallel_encoding,
                )
            )
    finally:
        dataset.finalize()

    write_report(args.output_root, args, reports)
    converted_episodes = sum(1 for report in reports if report.status == "converted")
    converted_frames = sum(report.frames_added for report in reports if report.status == "converted")
    LOGGER.info("Converted %s episodes and %s frames", converted_episodes, converted_frames)
