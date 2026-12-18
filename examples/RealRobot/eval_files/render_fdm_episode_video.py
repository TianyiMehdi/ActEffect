#!/usr/bin/env python3
"""Render Gento RGB, true DINO change, and FDM-predicted change videos."""

from __future__ import annotations

import argparse
import importlib.util
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

import numpy as np
import torch
import av
from omegaconf import OmegaConf
from PIL import Image

_repo_root = Path(__file__).resolve().parents[3]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))


def _load_module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


analysis = _load_module(
    "gento_fdm_analysis",
    Path(__file__).with_name("analyze_fdm_checkpoint.py"),
)
_libero_eval_dir = _repo_root / "examples/LIBERO/eval_files"
sys.path.insert(0, str(_libero_eval_dir))
libero_video = _load_module(
    "libero_fdm_video",
    _repo_root / "examples/LIBERO/eval_files/render_fdm_episode_video.py",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
    )
    parser.add_argument("--episode", type=int, default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--output-dir", default=None)
    return parser.parse_args()


def selected_episode(validation_dir: Path):
    metrics_path = validation_dir / "metrics.json"
    if not metrics_path.exists():
        raise FileNotFoundError(
            f"No {metrics_path}; pass --episode or run analyze_fdm_checkpoint.py first"
        )
    return int(json.loads(metrics_path.read_text())["selected_episode"])


def load_camera_video(dataset, episode: int, key: str, episode_timestamps: np.ndarray):
    path = dataset.get_video_path(episode, key.replace("video.", ""))
    short_key = key.replace("video.", "")
    original_key = dataset.lerobot_modality_meta.video[short_key].original_key or short_key
    metadata = dataset.trajectory_ids_to_metadata[episode]
    start = float(metadata.get("videos/from_timestamps", {}).get(original_key, 0.0))
    targets = np.asarray(episode_timestamps, dtype=np.float64) + start

    frames = []
    with av.open(str(path)) as container:
        stream = container.streams.video[0]
        time_base = float(stream.time_base)
        fps = float(stream.average_rate or stream.guessed_rate)
        seek_seconds = max(0.0, float(targets[0]) - 0.25)
        container.seek(int(seek_seconds / time_base), stream=stream, backward=True, any_frame=False)
        target_index = 0
        previous = None
        previous_ts = None
        for frame in container.decode(video=0):
            timestamp = float(frame.pts * time_base)
            if timestamp < targets[0] - 0.1:
                continue
            current = frame.to_ndarray(format="rgb24")
            while target_index < len(targets) and timestamp >= targets[target_index]:
                use_previous = (
                    previous is not None
                    and abs(previous_ts - targets[target_index]) < abs(timestamp - targets[target_index])
                )
                frames.append(previous.copy() if use_previous else current.copy())
                target_index += 1
            previous = current
            previous_ts = timestamp
            if target_index == len(targets):
                break
    if len(frames) != len(targets):
        raise RuntimeError(
            f"Decoded only {len(frames)}/{len(targets)} frames from {path} "
            f"for timestamp range [{targets[0]:.3f}, {targets[-1]:.3f}]"
        )
    return np.stack(frames), fps, path


def load_episode_actions(dataset, episode: int, count: int, horizon: int, action_dim: int):
    dataset.curr_traj_data = dataset.get_trajectory_data(episode)
    chunks = []
    action_keys = dataset.modality_keys["action"]
    state_keys = dataset.modality_keys.get("state", [])
    for step in range(count):
        raw = {
            key: dataset.get_state_or_action(episode, "action", key, step)
            for key in action_keys
        }
        raw.update(
            {
                key: dataset.get_state_or_action(episode, "state", key, step)
                for key in state_keys
            }
        )
        raw = dataset._apply_action_mode(raw)
        transformed = dataset.transforms(raw)
        chunk = np.concatenate(
            [np.asarray(transformed[key], dtype=np.float32) for key in action_keys],
            axis=1,
        )
        if chunk.shape != (horizon, action_dim):
            raise ValueError(
                f"Expected action [{horizon},{action_dim}], got {chunk.shape} at step {step}"
            )
        chunks.append(chunk)
    language_key = dataset.modality_keys["language"][0]
    language = dataset.get_language(episode, language_key, 0)[0]
    return torch.from_numpy(np.stack(chunks)), language


def main():
    args = parse_args()
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    run_dir = checkpoint.parents[1]
    config_path = run_dir / "config.full.yaml"
    if not config_path.exists():
        config_path = run_dir / "config.yaml"
    cfg = OmegaConf.load(config_path)
    validation_dir = run_dir / f"fdm_validation_{checkpoint.stem}_real_robot"
    episode = args.episode if args.episode is not None else selected_episode(validation_dir)
    output_dir = (
        Path(args.output_dir).expanduser().resolve()
        if args.output_dir
        else validation_dir / "episode_videos"
    )
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    dataset, dataset_name, robot_type = analysis.make_dataset(cfg)
    trajectory_index = dataset.get_trajectory_index(episode)
    episode_length = int(dataset.trajectory_lengths[trajectory_index])
    camera_keys = list(dataset.modality_keys["video"])
    names = [key.replace("video.", "") for key in camera_keys]
    dataset.curr_traj_data = dataset.get_trajectory_data(episode)
    episode_timestamps = dataset.curr_traj_data["timestamp"].to_numpy()
    if len(episode_timestamps) != episode_length:
        raise ValueError(
            f"Episode timestamp count {len(episode_timestamps)} != metadata length {episode_length}"
        )
    video_data = {}
    source_paths = {}
    source_fps = None
    for name, key in zip(names, camera_keys):
        frames, fps, path = load_camera_video(dataset, episode, key, episode_timestamps)
        if len(frames) != episode_length:
            raise ValueError(f"{name} video has {len(frames)} frames, metadata says {episode_length}")
        video_data[name] = frames
        source_paths[name] = str(path)
        source_fps = fps if source_fps is None else source_fps
        if abs(fps - source_fps) > 1e-6:
            raise ValueError(f"Camera FPS mismatch: {source_fps} vs {fps}")

    future_key = dataset.modality_keys["future_video"][0]
    future_offset = int(dataset.delta_indices[future_key][-1])
    prediction_frames = episode_length - future_offset
    horizon = int(cfg.framework.action_model.action_horizon)
    action_dim = int(cfg.framework.action_model.action_dim)
    actions, language = load_episode_actions(
        dataset,
        episode,
        prediction_frames,
        horizon,
        action_dim,
    )
    dino, fdm, compatibility = analysis.shared.build_models(cfg, checkpoint, device)
    all_view_tokens = []
    for name in names:
        images = [[Image.fromarray(frame)] for frame in video_data[name]]
        tokens = analysis.shared.encode_dino(
            dino,
            images,
            cfg.framework.dinov3.input_size,
            device,
            args.batch_size,
        )
        all_view_tokens.append(tokens)
    all_tokens = torch.cat(all_view_tokens, dim=1)
    current = all_tokens[:-future_offset]
    future = all_tokens[future_offset:]
    prediction = analysis.shared.predict_fdm(fdm, current, actions, device, args.batch_size)

    output_fps = float(args.fps or source_fps)
    patches_per_view = all_view_tokens[0].shape[1]
    metrics = {}
    for view, name in enumerate(names):
        token_slice = slice(view * patches_per_view, (view + 1) * patches_per_view)
        metrics[name] = libero_video.render_view(
            output_dir,
            name,
            video_data[name],
            current[:, token_slice],
            future[:, token_slice],
            prediction[:, token_slice],
            future_offset,
            output_fps,
            episode,
            language,
        )

    metadata = {
        "checkpoint": str(checkpoint),
        "config": str(config_path),
        "dataset": dataset_name,
        "robot_type": robot_type,
        "episode": episode,
        "episode_frames": episode_length,
        "prediction_frames": prediction_frames,
        "future_offset": future_offset,
        "language": language,
        "source_videos": source_paths,
        "checkpoint_compatibility": compatibility,
        "views": metrics,
    }
    path = output_dir / f"episode_{episode:06d}_metrics.json"
    path.write_text(json.dumps(metadata, indent=2, ensure_ascii=False) + "\n")
    print(json.dumps(metadata, indent=2, ensure_ascii=False))
    print(f"Saved episode videos to {output_dir}")


if __name__ == "__main__":
    main()
