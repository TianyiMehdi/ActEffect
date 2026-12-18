#!/usr/bin/env python3
"""Validate and visualize the Gento real-robot FDM checkpoint."""

from __future__ import annotations

import argparse
import csv
import importlib.util
import json
import math
import os
import sys
from pathlib import Path

os.environ.setdefault("NO_ALBUMENTATIONS_UPDATE", "1")

_repo_root = Path(__file__).resolve().parents[3]
if str(_repo_root) not in sys.path:
    sys.path.insert(0, str(_repo_root))

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
from omegaconf import OmegaConf

from starVLA.dataloader.gr00t_lerobot.registry import DATASET_NAMED_MIXTURES
from starVLA.dataloader.lerobot_datasets import make_LeRobotSingleDataset


def _load_shared_analysis():
    path = _repo_root / "examples/LIBERO/eval_files/analyze_fdm_checkpoint.py"
    spec = importlib.util.spec_from_file_location("libero_fdm_analysis", path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


shared = _load_shared_analysis()
Sample = shared.Sample


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--checkpoint",
        required=True,
    )
    parser.add_argument("--output-dir", default=None)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--episodes", type=int, default=12)
    parser.add_argument("--steps-per-episode", type=int, default=6)
    parser.add_argument("--visual-samples", type=int, default=6)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--seed", type=int, default=20260917)
    return parser.parse_args()


def checkpoint_run_dir(checkpoint: Path) -> Path:
    if checkpoint.parent.name != "checkpoints":
        raise ValueError(f"Expected <run>/checkpoints/<file>.pt, got {checkpoint}")
    return checkpoint.parents[1]


def make_dataset(cfg):
    data_cfg = cfg.datasets.vla_data
    mixture = DATASET_NAMED_MIXTURES[str(data_cfg.data_mix)]
    if len(mixture) != 1:
        raise ValueError(f"Expected one cumulative Gento dataset, got {mixture}")
    dataset_name, _weight, robot_type = mixture[0]
    dataset = make_LeRobotSingleDataset(
        Path(str(data_cfg.data_root_dir)),
        dataset_name,
        robot_type,
        delete_pause_frame=bool(data_cfg.get("delete_pause_frame", False)),
        data_cfg=data_cfg,
    )
    return dataset, dataset_name, robot_type


def load_samples(cfg, episode_count: int, steps_per_episode: int):
    dataset, dataset_name, robot_type = make_dataset(cfg)
    action_horizon = int(cfg.framework.action_model.action_horizon)
    action_dim = int(cfg.framework.action_model.action_dim)
    future_key = dataset.modality_keys["future_video"][0]
    future_offset = int(dataset.delta_indices[future_key][-1])
    fractions = np.linspace(0.12, 0.88, steps_per_episode)
    candidate_indices = np.linspace(
        0,
        len(dataset.trajectory_ids) - 1,
        max(episode_count * 3, episode_count),
        dtype=int,
    )
    samples = []
    accepted = 0
    for trajectory_index in candidate_indices:
        if accepted >= episode_count:
            break
        episode = int(dataset.trajectory_ids[trajectory_index])
        length = int(dataset.trajectory_lengths[trajectory_index])
        if length <= future_offset + 8:
            continue
        episode_samples = []
        try:
            max_step = length - future_offset - 1
            for fraction in fractions:
                step = int(round(3 + fraction * (max_step - 3)))
                transformed = dataset.transforms(dataset.get_step_data(episode, step))
                packed = dataset._pack_sample(transformed)
                current_images = list(packed["image"])
                future_images = list(packed["future_image"])
                actions = np.asarray(packed["action"], dtype=np.float32)
                if len(current_images) != len(future_images):
                    raise ValueError(
                        f"Current/future view mismatch: {len(current_images)} vs {len(future_images)}"
                    )
                if actions.shape != (action_horizon, action_dim):
                    raise ValueError(
                        f"Expected action [{action_horizon},{action_dim}], got {actions.shape}"
                    )
                episode_samples.append(
                    Sample(
                        suite="gento_real_robot",
                        dataset_name=dataset_name,
                        episode=episode,
                        step=step,
                        language=str(packed["lang"]),
                        current_images=current_images,
                        future_images=future_images,
                        actions=actions,
                    )
                )
        except Exception as exc:
            print(f"Skipping episode {episode}: {exc}")
            continue
        samples.extend(episode_samples)
        accepted += 1
    if accepted != episode_count:
        raise RuntimeError(f"Collected only {accepted}/{episode_count} episodes")
    return samples, dataset_name, robot_type, future_offset


def view_names(count: int):
    names = ["overhead", "waist", "wrist_right"]
    return names if count == 3 else [f"view_{index}" for index in range(count)]


def save_real_feature_maps(output_dir, samples, current, future, prediction, indices, future_offset):
    target = output_dir / "feature_maps"
    target.mkdir(parents=True, exist_ok=True)
    names = view_names(len(samples[0].current_images))
    patches_per_view = current.shape[1] // len(names)
    side = int(round(math.sqrt(patches_per_view)))
    for index in indices:
        sample = samples[index]
        fig, axes = plt.subplots(len(names), 6, figsize=(18, 3.25 * len(names)), squeeze=False)
        for view, name in enumerate(names):
            token_slice = slice(view * patches_per_view, (view + 1) * patches_per_view)
            cur = current[index, token_slice].numpy()
            fut = future[index, token_slice].numpy()
            pred = prediction[index, token_slice].numpy()
            true_change = np.sqrt(np.mean((fut - cur) ** 2, axis=1)).reshape(side, side)
            pred_change = np.sqrt(np.mean((pred - cur) ** 2, axis=1)).reshape(side, side)
            error = np.sqrt(np.mean((pred - fut) ** 2, axis=1)).reshape(side, side)
            vmax = float(np.quantile(np.concatenate([true_change.ravel(), pred_change.ravel()]), 0.98))
            panels = [
                (np.asarray(sample.current_images[view]), "Current Frame", None, None),
                (np.asarray(sample.future_images[view]), f"Future Frame (t+{future_offset})", None, None),
                (true_change, "True Feature Change", "magma", vmax),
                (pred_change, "CWM Predicted Change", "magma", vmax),
                (error, "Prediction Error", "viridis", float(np.quantile(error, 0.98))),
                (np.abs(pred_change - true_change), "Change-map Error", "viridis", vmax),
            ]
            for column, (panel, title, cmap, panel_vmax) in enumerate(panels):
                axes[view, column].imshow(
                    panel,
                    cmap=cmap,
                    vmin=0 if cmap else None,
                    vmax=panel_vmax,
                    interpolation="nearest" if cmap else None,
                )
                axes[view, column].set_title(title, fontsize=11, fontfamily="STIXGeneral")
                axes[view, column].axis("off")
            axes[view, 0].set_ylabel(name, fontsize=11)
        fig.suptitle(
            f"Gento real robot | episode {sample.episode}, step {sample.step}\n{sample.language}",
            fontsize=12,
        )
        fig.tight_layout()
        fig.savefig(target / f"{index:03d}_ep{sample.episode}_step{sample.step}.png", dpi=160, bbox_inches="tight")
        plt.close(fig)


def save_real_interventions(output_dir, samples, current, future, predictions, indices, future_offset):
    names = view_names(len(samples[0].current_images))
    patches_per_view = current.shape[1] // len(names)
    side = int(round(math.sqrt(patches_per_view)))
    view = 0
    fig, axes = plt.subplots(len(indices), 7, figsize=(21, 3.2 * len(indices) + 0.6), squeeze=False)
    for row, index in enumerate(indices):
        sample = samples[index]
        token_slice = slice(0, patches_per_view)
        true_change = shared.patch_change(future[index : index + 1, token_slice], current[index : index + 1, token_slice])[0]
        maps = [
            shared.patch_change(predictions[key][index : index + 1, token_slice], current[index : index + 1, token_slice])[0]
            for key in ("fdm_true", "fdm_zero", "fdm_negated", "fdm_shuffled")
        ]
        vmax = float(np.quantile(np.concatenate([true_change, *maps]), 0.98))
        panels = [
            (np.asarray(sample.current_images[view]), "Current Frame", None),
            (np.asarray(sample.future_images[view]), f"Future Frame (t+{future_offset})", None),
            (true_change.reshape(side, side), "True Feature Change", vmax),
            (maps[0].reshape(side, side), "CWM: true action", vmax),
            (maps[1].reshape(side, side), "CWM: zero action", vmax),
            (maps[2].reshape(side, side), "CWM: negated action", vmax),
            (maps[3].reshape(side, side), "CWM: shuffled action", vmax),
        ]
        for axis, (panel, title, panel_vmax) in zip(axes[row], panels):
            axis.imshow(
                panel,
                cmap="magma" if panel_vmax is not None else None,
                vmin=0 if panel_vmax is not None else None,
                vmax=panel_vmax,
                interpolation="nearest" if panel_vmax is not None else None,
            )
            axis.set_title(title, fontsize=11, fontfamily="STIXGeneral")
            axis.axis("off")
        axes[row, 0].set_ylabel(f"ep{sample.episode} s{sample.step}", fontsize=9)
    fig.suptitle("Action interventions: predicted DINO change, overhead camera", fontsize=14, y=0.995)
    fig.tight_layout(rect=(0, 0, 1, 0.965))
    fig.savefig(output_dir / "action_interventions.png", dpi=160, bbox_inches="tight")
    plt.close(fig)

    index = indices[min(1, len(indices) - 1)]
    sample = samples[index]
    token_slice = slice(0, patches_per_view)
    cur = current[index : index + 1, token_slice]
    true_change = shared.patch_change(future[index : index + 1, token_slice], cur)[0]
    maps = [
        shared.patch_change(predictions[key][index : index + 1, token_slice], cur)[0]
        for key in ("fdm_true", "fdm_negated", "fdm_zero")
    ]
    vmax = float(np.quantile(np.concatenate([true_change, *maps]), 0.98))
    panels = [
        (np.asarray(sample.current_images[0]), "Current Frame", None),
        (np.asarray(sample.future_images[0]), f"Future Frame (t+{future_offset})", None),
        (true_change.reshape(side, side), "True Feature Change", vmax),
        (maps[0].reshape(side, side), "CWM: true action", vmax),
        (maps[1].reshape(side, side), "CWM: negated action", vmax),
        (maps[2].reshape(side, side), "CWM: zero action", vmax),
    ]
    fig, axes = plt.subplots(1, 6, figsize=(18, 3.2), squeeze=False)
    for axis, (panel, title, panel_vmax) in zip(axes[0], panels):
        axis.imshow(
            panel,
            cmap="magma" if panel_vmax is not None else None,
            vmin=0 if panel_vmax is not None else None,
            vmax=panel_vmax,
            interpolation="nearest" if panel_vmax is not None else None,
        )
        axis.set_title(title, fontsize=17, fontfamily="STIXGeneral")
        axis.axis("off")
    fig.tight_layout(pad=0.4, w_pad=0.35)
    fig.savefig(output_dir / "action_interventions_row2_features.png", dpi=200, bbox_inches="tight")
    plt.close(fig)


def normalize_score(values):
    values = np.asarray(values, dtype=np.float64)
    scale = values.std()
    return (values - values.mean()) / (scale if scale > 1e-8 else 1.0)


def main():
    args = parse_args()
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    checkpoint = Path(args.checkpoint).expanduser().resolve()
    run_dir = checkpoint_run_dir(checkpoint)
    config_path = run_dir / "config.full.yaml"
    if not config_path.exists():
        config_path = run_dir / "config.yaml"
    cfg = OmegaConf.load(config_path)
    output_dir = Path(args.output_dir).expanduser().resolve() if args.output_dir else run_dir / f"fdm_validation_{checkpoint.stem}_real_robot"
    output_dir.mkdir(parents=True, exist_ok=True)
    device = torch.device(args.device)

    print("Collecting deterministic real-robot samples...")
    samples, dataset_name, robot_type, future_offset = load_samples(cfg, args.episodes, args.steps_per_episode)
    print(f"Collected {len(samples)} samples from {args.episodes} episodes; target offset t+{future_offset}")
    dino, fdm, compatibility = shared.build_models(cfg, checkpoint, device)
    print("Strict DINO/FDM checkpoint loading passed:", compatibility)
    current = shared.encode_dino(dino, [s.current_images for s in samples], cfg.framework.dinov3.input_size, device, args.batch_size)
    future = shared.encode_dino(dino, [s.future_images for s in samples], cfg.framework.dinov3.input_size, device, args.batch_size)
    actions = torch.from_numpy(np.stack([s.actions for s in samples])).float()
    variants = {
        "fdm_true": actions,
        "fdm_zero": torch.zeros_like(actions),
        "fdm_shuffled": actions.roll(1, dims=0),
        "fdm_negated": -actions,
    }
    predictions = {key: shared.predict_fdm(fdm, current, value, device, args.batch_size) for key, value in variants.items()}
    errors = {"persistence": shared.mse_per_sample(current, future)}
    errors.update({key: shared.mse_per_sample(value, future) for key, value in predictions.items()})
    true_delta = future - current
    pred_delta = predictions["fdm_true"] - current
    delta_cosine = shared.cosine_per_sample(pred_delta, true_delta)
    true_change = shared.patch_change(future, current)
    pred_change = shared.patch_change(predictions["fdm_true"], current)
    change_corr = shared.rowwise_correlation(pred_change, true_change)
    change_iou = shared.top_fraction_iou(pred_change, true_change)

    candidates = min(6, len(samples))
    candidate_errors = []
    for shift in range(candidates):
        pred = shared.predict_fdm(fdm, current, actions.roll(shift, dims=0), device, args.batch_size)
        candidate_errors.append(shared.mse_per_sample(pred, future))
    candidate_errors = np.stack(candidate_errors, axis=1)
    retrieval_ranks = 1 + (candidate_errors[:, 1:] < candidate_errors[:, :1]).sum(axis=1)

    dimension_names = [f"joint_{index}" for index in range(7)] + ["gripper"]
    dimension_metrics = {}
    for dimension, name in enumerate(dimension_names):
        variant = actions.clone()
        variant[:, :, dimension] = actions.roll(1, dims=0)[:, :, dimension]
        pred = shared.predict_fdm(fdm, current, variant, device, args.batch_size)
        error = shared.mse_per_sample(pred, future)
        dimension_metrics[name] = {
            "target_mse": float(error.mean()),
            "target_mse_increase": float((error - errors["fdm_true"]).mean()),
            "prediction_mse_vs_true_action": float(shared.mse_per_sample(pred, predictions["fdm_true"]).mean()),
            "target_error_win_rate_for_matched_dimension": float((errors["fdm_true"] < error).mean()),
        }

    overall = shared.summarize_group(range(len(samples)), errors, delta_cosine, change_corr, change_iou)
    overall.update({
        "global_action_retrieval_candidates": candidates,
        "global_action_retrieval_top1": float((retrieval_ranks == 1).mean()),
        "global_action_retrieval_chance": 1.0 / candidates,
        "global_action_retrieval_mean_rank": float(retrieval_ranks.mean()),
        "matched_action_advantage_bootstrap_95ci": shared.bootstrap_mean_ci(errors["fdm_shuffled"] - errors["fdm_true"], args.seed + 1),
    })

    names = view_names(len(samples[0].current_images))
    patches_per_view = current.shape[1] // len(names)
    by_view = {}
    for view, name in enumerate(names):
        token_slice = slice(view * patches_per_view, (view + 1) * patches_per_view)
        view_current, view_future = current[:, token_slice], future[:, token_slice]
        view_pred, view_shuffle = predictions["fdm_true"][:, token_slice], predictions["fdm_shuffled"][:, token_slice]
        persistence = shared.mse_per_sample(view_current, view_future)
        matched = shared.mse_per_sample(view_pred, view_future)
        shuffled = shared.mse_per_sample(view_shuffle, view_future)
        view_true_change = shared.patch_change(view_future, view_current)
        view_pred_change = shared.patch_change(view_pred, view_current)
        by_view[name] = {
            "mse_persistence": float(persistence.mean()),
            "mse_fdm_true": float(matched.mean()),
            "mse_fdm_shuffled": float(shuffled.mean()),
            "true_vs_persistence_improvement": float(1.0 - matched.mean() / persistence.mean()),
            "matched_action_advantage": float((shuffled - matched).mean()),
            "matched_action_win_rate": float((matched < shuffled).mean()),
            "delta_cosine": float(shared.cosine_per_sample(view_pred - view_current, view_future - view_current).mean()),
            "change_map_correlation": float(shared.rowwise_correlation(view_pred_change, view_true_change).mean()),
            "change_top20_iou": float(shared.top_fraction_iou(view_pred_change, view_true_change).mean()),
        }

    movement = true_delta.float().flatten(1).norm(dim=1).numpy()
    improvement = (errors["persistence"] - errors["fdm_true"]) / np.maximum(errors["persistence"], 1e-8)
    advantage = (errors["fdm_shuffled"] - errors["fdm_true"]) / np.maximum(errors["persistence"], 1e-8)
    sample_score = normalize_score(change_corr) + normalize_score(improvement) + normalize_score(advantage)
    sample_score[movement < np.quantile(movement, 0.4)] -= 2.0
    episode_scores = {}
    for episode in sorted(set(s.episode for s in samples)):
        indices = [i for i, sample in enumerate(samples) if sample.episode == episode]
        episode_scores[episode] = float(np.mean(sample_score[indices]))
    selected_episode = max(episode_scores, key=episode_scores.get)
    selected_pool = [i for i, sample in enumerate(samples) if sample.episode == selected_episode]
    visual_indices = sorted(selected_pool, key=lambda i: sample_score[i], reverse=True)[: args.visual_samples]
    visual_indices = sorted(visual_indices, key=lambda i: samples[i].step)

    rows = []
    for index, sample in enumerate(samples):
        row = {
            "index": index,
            "episode": sample.episode,
            "step": sample.step,
            "language": sample.language,
            "movement_norm": float(movement[index]),
            "selection_score": float(sample_score[index]),
            "delta_cosine": float(delta_cosine[index]),
            "change_map_correlation": float(change_corr[index]),
            "change_top20_iou": float(change_iou[index]),
            "action_retrieval_rank": int(retrieval_ranks[index]),
        }
        row.update({f"mse_{key}": float(value[index]) for key, value in errors.items()})
        rows.append(row)
    with (output_dir / "per_sample.csv").open("w", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    result = {
        "checkpoint": str(checkpoint),
        "config": str(config_path),
        "dataset": dataset_name,
        "robot_type": robot_type,
        "sampling": {
            "episodes": args.episodes,
            "steps_per_episode": args.steps_per_episode,
            "samples": len(samples),
            "future_offset_frames": future_offset,
            "views": names,
            "tokens_per_view": patches_per_view,
        },
        "selected_episode": selected_episode,
        "selected_visual_indices": visual_indices,
        "selected_steps": [samples[i].step for i in visual_indices],
        "episode_selection_scores": episode_scores,
        "checkpoint_compatibility": compatibility,
        "overall": overall,
        "by_view": by_view,
        "by_action_dimension": dimension_metrics,
    }
    (output_dir / "metrics.json").write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n")
    save_real_feature_maps(output_dir, samples, current, future, predictions["fdm_true"], visual_indices, future_offset)
    save_real_interventions(output_dir, samples, current, future, predictions, visual_indices, future_offset)
    shared.save_aggregate_plots(output_dir, errors, retrieval_ranks, candidates)
    shared.save_action_dimension_plot(output_dir, dimension_metrics)

    ci = overall["matched_action_advantage_bootstrap_95ci"]
    lines = [
        "# Gento real-robot FDM validation",
        "",
        f"- Checkpoint: `{checkpoint}`",
        f"- Samples: {len(samples)} steps from {args.episodes} episodes",
        f"- Target: three camera views at t+{future_offset}",
        f"- Automatically selected episode for visualization/video: **{selected_episode}**",
        f"- Selected steps: {result['selected_steps']}",
        "",
        "## Main quantitative results",
        "",
        f"- FDM(true action) MSE: {overall['mse_fdm_true']:.8f}",
        f"- Persistence MSE: {overall['mse_persistence']:.8f}",
        f"- Relative improvement over persistence: {100 * overall['true_vs_persistence_improvement']:.2f}%",
        f"- FDM(shuffled action) MSE: {overall['mse_fdm_shuffled']:.8f}",
        f"- Matched-action advantage: {overall['matched_action_advantage']:.8f}, bootstrap 95% CI [{ci[0]:.8f}, {ci[1]:.8f}]",
        f"- Matched action beats shuffled: {100 * overall['matched_action_win_rate']:.1f}%",
        f"- Global {candidates}-way action retrieval top-1: {100 * overall['global_action_retrieval_top1']:.1f}% (chance {100 / candidates:.1f}%)",
        f"- Predicted/true feature-delta cosine: {overall['delta_cosine']:.4f}",
        f"- Spatial change-map correlation: {overall['change_map_correlation']:.4f}",
        f"- Spatial top-20% change IoU: {overall['change_top20_iou']:.4f}",
        "",
        "## Interpretation limits",
        "",
        "The samples are drawn from the training mixture. This validates in-distribution feature dynamics, not held-out generalization. Counterfactual zero/negated/shuffled actions measure action dependence but do not prove physical correctness without paired robot rollouts.",
        "",
        "See `aggregate_metrics.png`, `action_interventions.png`, `action_interventions_row2_features.png`, `feature_maps/`, `metrics.json`, and `per_sample.csv`.",
    ]
    (output_dir / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    print(f"\nSaved results to {output_dir}")


if __name__ == "__main__":
    main()
