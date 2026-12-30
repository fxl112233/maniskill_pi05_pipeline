"""LeRobotDataset v2.1 exporter, norm_stats.json builder, and validator.

RLinf's native PyTorch OpenPI SFT pipeline consumes LeRobotDataset v2.0/v2.1
(JSONL metadata + Parquet episodes + norm_stats.json containing mean/std/q01/q99).
We also emit a v3-compatible summary manifest so the dataset can be audited and
versioned across data curation runs (content hash + dataset card + schema checks).
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from .data_qc import EpisodeRecord


def compute_norm_stats(arrays: list[np.ndarray]) -> dict[str, list[float]]:
    """Compute mean, std, q01, q99, min, max matching OpenPI norm_stats schema."""
    stacked = np.concatenate([np.asarray(a, dtype=np.float64) for a in arrays], axis=0)
    if stacked.ndim != 2:
        raise ValueError(f"Expected 2D array (N, D), got {stacked.shape}")
    if not np.all(np.isfinite(stacked)):
        raise ValueError("Cannot compute norm_stats over NaN/Inf values")
    return {
        "mean": np.mean(stacked, axis=0).tolist(),
        "std": np.maximum(np.std(stacked, axis=0), 1e-6).tolist(),
        "q01": np.quantile(stacked, 0.01, axis=0).tolist(),
        "q99": np.quantile(stacked, 0.99, axis=0).tolist(),
        "min": np.min(stacked, axis=0).tolist(),
        "max": np.max(stacked, axis=0).tolist(),
    }


def _write_mp4_or_images(images: np.ndarray, video_path: Path, fps: int) -> str:
    """Write episode images to MP4 via imageio if available, else return error."""
    video_path.parent.mkdir(parents=True, exist_ok=True)
    import imageio.v2 as imageio

    writer = imageio.get_writer(
        str(video_path),
        fps=fps,
        codec="libx264",
        pixelformat="yuv420p",
        macro_block_size=1,
        ffmpeg_log_level="error",
    )
    try:
        for frame in images:
            writer.append_data(np.asarray(frame, dtype=np.uint8))
    finally:
        writer.close()
    return str(video_path)


def export_lerobot_v21(
    episodes: list[EpisodeRecord],
    output_dir: str | Path,
    fps: int = 5,
    robot_type: str = "widowx_bridge",
    camera_key: str = "observation.images.top",
    dataset_version: str = "v2.1",
    write_videos: bool = True,
) -> dict[str, Any]:
    """Export curated EpisodeRecords to a LeRobotDataset v2.1 directory.

    Layout:
      meta/info.json
      meta/episodes.jsonl
      meta/tasks.jsonl
      meta/episodes_stats.jsonl
      data/chunk-000/episode_XXXXXX.parquet
      videos/chunk-000/<camera_key>/episode_XXXXXX.mp4
      norm_stats.json  (OpenPI compatible: {"norm_stats": {"state": ..., "actions": ...}})
      manifest.json    (versioned content hash + QC/schema audit metadata)
    """
    if not episodes:
        raise ValueError("Cannot export empty episode list")

    root = Path(output_dir)
    meta_dir = root / "meta"
    data_dir = root / "data" / "chunk-000"
    video_dir = root / "videos" / "chunk-000" / camera_key
    for d in (meta_dir, data_dir):
        d.mkdir(parents=True, exist_ok=True)
    if write_videos:
        video_dir.mkdir(parents=True, exist_ok=True)

    # Map unique prompts -> task_index
    task_to_idx: dict[str, int] = {}
    for ep in episodes:
        if ep.task_prompt not in task_to_idx:
            task_to_idx[ep.task_prompt] = len(task_to_idx)

    state_dim = int(episodes[0].states.shape[-1])
    action_dim = int(episodes[0].actions.shape[-1])
    h, w, c = episodes[0].images.shape[1:]

    global_frame_idx = 0
    episodes_jsonl: list[str] = []
    episodes_stats_jsonl: list[str] = []
    dataset_hash = hashlib.sha256()

    for ep_idx, ep in enumerate(episodes):
        T = ep.length
        t_idx = task_to_idx[ep.task_prompt]
        timestamps = (np.arange(T, dtype=np.float32) / float(fps)).tolist()
        frame_indices = np.arange(T, dtype=np.int64).tolist()
        global_indices = np.arange(
            global_frame_idx, global_frame_idx + T, dtype=np.int64
        ).tolist()

        states = np.asarray(ep.states, dtype=np.float32)
        actions = np.asarray(ep.actions, dtype=np.float32)
        rewards = (
            np.asarray(ep.rewards, dtype=np.float32)
            if ep.rewards is not None
            else np.zeros(T, dtype=np.float32)
        )
        dones = np.zeros(T, dtype=bool)
        if T > 0:
            dones[-1] = True

        table = pa.table(
            {
                "observation.state": pa.array(states.tolist(), type=pa.list_(pa.float32(), state_dim)),
                "action": pa.array(actions.tolist(), type=pa.list_(pa.float32(), action_dim)),
                "actions": pa.array(actions.tolist(), type=pa.list_(pa.float32(), action_dim)),
                "timestamp": pa.array(timestamps, type=pa.float32()),
                "frame_index": pa.array(frame_indices, type=pa.int64()),
                "episode_index": pa.array([ep_idx] * T, type=pa.int64()),
                "index": pa.array(global_indices, type=pa.int64()),
                "task_index": pa.array([t_idx] * T, type=pa.int64()),
                "next.reward": pa.array(rewards.tolist(), type=pa.float32()),
                "next.done": pa.array(dones.tolist(), type=pa.bool_()),
            }
        )
        pq_path = data_dir / f"episode_{ep_idx:06d}.parquet"
        pq.write_table(table, pq_path)

        if write_videos:
            vid_path = video_dir / f"episode_{ep_idx:06d}.mp4"
            _write_mp4_or_images(ep.images, vid_path, fps=fps)

        ep_stats = {
            "episode_index": ep_idx,
            "stats": {
                "observation.state": compute_norm_stats([states]),
                "action": compute_norm_stats([actions]),
                "actions": compute_norm_stats([actions]),
            },
        }
        episodes_jsonl.append(
            json.dumps(
                {
                    "episode_index": ep_idx,
                    "tasks": [ep.task_prompt],
                    "length": T,
                    "source_episode_id": ep.episode_id,
                    "success": bool(ep.success),
                },
                ensure_ascii=False,
            )
        )
        episodes_stats_jsonl.append(json.dumps(ep_stats, ensure_ascii=False))

        dataset_hash.update(ep.episode_id.encode("utf-8"))
        dataset_hash.update(np.round(actions, 4).tobytes())
        global_frame_idx += T

    tasks_jsonl = [
        json.dumps({"task_index": idx, "task": task}, ensure_ascii=False)
        for task, idx in task_to_idx.items()
    ]
    (meta_dir / "episodes.jsonl").write_text("\n".join(episodes_jsonl) + "\n", encoding="utf-8")
    (meta_dir / "episodes_stats.jsonl").write_text(
        "\n".join(episodes_stats_jsonl) + "\n", encoding="utf-8"
    )
    (meta_dir / "tasks.jsonl").write_text("\n".join(tasks_jsonl) + "\n", encoding="utf-8")

    # Global norm_stats.json (OpenPI schema)
    norm_stats = {
        "norm_stats": {
            "state": compute_norm_stats([e.states for e in episodes]),
            "actions": compute_norm_stats([e.actions for e in episodes]),
        }
    }
    (root / "norm_stats.json").write_text(
        json.dumps(norm_stats, indent=2), encoding="utf-8"
    )

    info = {
        "codebase_version": dataset_version,
        "robot_type": robot_type,
        "total_episodes": len(episodes),
        "total_frames": global_frame_idx,
        "total_tasks": len(task_to_idx),
        "total_videos": len(episodes) if write_videos else 0,
        "total_chunks": 1,
        "chunks_size": 1000,
        "fps": fps,
        "splits": {"train": f"0:{len(episodes)}"},
        "data_path": "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet",
        "video_path": "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4",
        "features": {
            camera_key: {
                "dtype": "video",
                "shape": [h, w, c],
                "names": ["height", "width", "channel"],
                "video_info": {"video.fps": fps, "video.codec": "h264"},
            },
            "observation.state": {
                "dtype": "float32",
                "shape": [state_dim],
                "names": [f"s{i}" for i in range(state_dim)],
            },
            "action": {
                "dtype": "float32",
                "shape": [action_dim],
                "names": [f"a{i}" for i in range(action_dim)],
            },
            "actions": {
                "dtype": "float32",
                "shape": [action_dim],
                "names": [f"a{i}" for i in range(action_dim)],
            },
            "timestamp": {"dtype": "float32", "shape": [1]},
            "frame_index": {"dtype": "int64", "shape": [1]},
            "episode_index": {"dtype": "int64", "shape": [1]},
            "index": {"dtype": "int64", "shape": [1]},
            "task_index": {"dtype": "int64", "shape": [1]},
        },
    }
    (meta_dir / "info.json").write_text(json.dumps(info, indent=2), encoding="utf-8")

    manifest = {
        "schema": "embodied_pipeline_lerobot_v21_manifest",
        "dataset_sha256": dataset_hash.hexdigest(),
        "total_episodes": len(episodes),
        "total_frames": global_frame_idx,
        "total_tasks": len(task_to_idx),
        "camera_key": camera_key,
        "fps": fps,
        "robot_type": robot_type,
        "state_dim": state_dim,
        "action_dim": action_dim,
        "write_videos": write_videos,
        "has_q01_q99": True,
    }
    (root / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


def validate_lerobot_dataset(
    dataset_dir: str | Path,
    require_videos: bool = True,
) -> dict[str, Any]:
    """Audit a LeRobotDataset v2.1 directory for schema, stats, and integrity."""
    root = Path(dataset_dir)
    errors: list[str] = []

    info_path = root / "meta" / "info.json"
    ep_path = root / "meta" / "episodes.jsonl"
    task_path = root / "meta" / "tasks.jsonl"
    norm_path = root / "norm_stats.json"

    for p in (info_path, ep_path, task_path, norm_path):
        if not p.is_file():
            errors.append(f"missing_file:{p.relative_to(root)}")

    if errors:
        return {"valid": False, "errors": errors}

    info = json.loads(info_path.read_text(encoding="utf-8"))
    ep_lines = [l for l in ep_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    task_lines = [l for l in task_path.read_text(encoding="utf-8").splitlines() if l.strip()]
    norm_data = json.loads(norm_path.read_text(encoding="utf-8"))

    if len(ep_lines) != info["total_episodes"]:
        errors.append("episode_count_mismatch")
    if len(task_lines) != info["total_tasks"]:
        errors.append("task_count_mismatch")

    for section in ("state", "actions"):
        stats = norm_data.get("norm_stats", {}).get(section, {})
        for k in ("mean", "std", "q01", "q99"):
            if k not in stats:
                errors.append(f"missing_norm_stat:{section}.{k}")
            else:
                arr = np.asarray(stats[k], dtype=np.float64)
                if not np.all(np.isfinite(arr)):
                    errors.append(f"non_finite_norm_stat:{section}.{k}")
        if "q01" in stats and "q99" in stats:
            if np.any(np.asarray(stats["q01"]) > np.asarray(stats["q99"])):
                errors.append(f"inverted_quantiles:{section}")

    frame_sum = 0
    for line in ep_lines:
        ep = json.loads(line)
        idx = ep["episode_index"]
        pq_file = root / "data" / "chunk-000" / f"episode_{idx:06d}.parquet"
        if not pq_file.is_file():
            errors.append(f"missing_parquet:{pq_file.name}")
            continue
        tbl = pq.read_table(pq_file)
        if tbl.num_rows != ep["length"]:
            errors.append(f"parquet_length_mismatch:{idx}")
        frame_sum += tbl.num_rows
        for col in ("observation.state", "actions", "next.reward"):
            if col not in tbl.column_names:
                errors.append(f"missing_column:{col}:{idx}")
        acts = np.asarray(tbl["actions"].to_pylist(), dtype=np.float32)
        if not np.all(np.isfinite(acts)):
            errors.append(f"non_finite_parquet_actions:{idx}")

        if require_videos:
            cam_keys = [k for k, v in info["features"].items() if v.get("dtype") == "video"]
            for ck in cam_keys:
                vid = root / "videos" / "chunk-000" / ck / f"episode_{idx:06d}.mp4"
                if not vid.is_file() or vid.stat().st_size == 0:
                    errors.append(f"missing_or_empty_video:{ck}:{idx}")

    if frame_sum != info["total_frames"]:
        errors.append("total_frames_mismatch")

    return {
        "valid": len(errors) == 0,
        "errors": errors,
        "total_episodes": len(ep_lines),
        "total_frames": frame_sum,
        "total_tasks": len(task_lines),
    }
