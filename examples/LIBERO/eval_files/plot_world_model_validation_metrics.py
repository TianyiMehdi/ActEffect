#!/usr/bin/env python3
"""Create the paper-style world-model validation summary figure."""

import argparse
import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np


METRIC_COLUMNS = (
    "mse_persistence",
    "mse_fdm_true",
    "mse_fdm_zero",
    "mse_fdm_shuffled",
    "mse_fdm_negated",
)


def parse_args():
    parser = argparse.ArgumentParser()
    parser.add_argument("input_dir", type=Path, help="Directory containing per_sample.csv")
    parser.add_argument(
        "--output-stem",
        default="world_model_validation_metrics",
        help="Output filename without extension",
    )
    return parser.parse_args()


def load_metrics(csv_path):
    with csv_path.open(newline="") as file:
        rows = list(csv.DictReader(file))

    if not rows:
        raise ValueError(f"No samples found in {csv_path}")

    missing = [column for column in (*METRIC_COLUMNS, "action_retrieval_rank") if column not in rows[0]]
    if missing:
        raise ValueError(f"Missing columns in {csv_path}: {missing}")

    errors = [np.asarray([float(row[column]) for row in rows]) for column in METRIC_COLUMNS]
    ranks = np.asarray([int(float(row["action_retrieval_rank"])) for row in rows])
    return errors, ranks


def load_candidate_count(metrics_path):
    if not metrics_path.exists():
        return 8
    with metrics_path.open() as file:
        metrics = json.load(file)
    return int(metrics["overall"]["global_action_retrieval_candidates"])


def style_axis(axis):
    axis.spines["top"].set_visible(False)
    axis.spines["right"].set_visible(False)
    axis.spines["left"].set_linewidth(1.2)
    axis.spines["bottom"].set_linewidth(1.2)
    axis.grid(axis="y", color="#D9D9D9", linewidth=0.8, alpha=0.7)
    axis.set_axisbelow(True)


def draw_feature_mse(axis, errors, labels, colors, sample_count, x_label_size, y_label):
    boxplot = axis.boxplot(
        errors,
        widths=0.56,
        patch_artist=True,
        showfliers=False,
        medianprops={"color": "#202020", "linewidth": 2.0},
        whiskerprops={"color": "#4A4A4A", "linewidth": 1.3},
        capprops={"color": "#4A4A4A", "linewidth": 1.3},
        boxprops={"color": "#4A4A4A", "linewidth": 1.3},
    )
    for patch, color in zip(boxplot["boxes"], colors):
        patch.set_facecolor(color)
        patch.set_alpha(0.28)

    rng = np.random.default_rng(7)
    point_size = 9 if sample_count > 200 else 13
    point_alpha = 0.20 if sample_count > 200 else 0.35
    for position, (values, color) in enumerate(zip(errors, colors), start=1):
        jitter = rng.uniform(-0.14, 0.14, size=len(values))
        axis.scatter(
            position + jitter,
            values,
            s=point_size,
            color=color,
            alpha=point_alpha,
            linewidths=0,
            rasterized=True,
            zorder=2,
        )

    axis.set_xticks(np.arange(1, len(labels) + 1), labels)
    axis.set_ylabel(y_label)
    axis.tick_params(axis="x", length=0, pad=10, labelsize=x_label_size)
    axis.tick_params(axis="y", width=1.1, length=5)
    axis.text(
        0.985,
        0.97,
        f"$n={sample_count}$",
        transform=axis.transAxes,
        ha="right",
        va="top",
        fontsize=17,
        color="#4A4A4A",
    )
    style_axis(axis)


def draw_action_retrieval(axis, ranks, sample_count, candidate_count):
    counts = np.bincount(ranks, minlength=candidate_count + 1)[1 : candidate_count + 1]
    percentages = counts / sample_count * 100.0
    bar_colors = ["#2878B5", "#78A9CF"] + ["#DCE8F1"] * (candidate_count - 2)
    axis.bar(
        np.arange(1, candidate_count + 1),
        percentages,
        width=0.72,
        color=bar_colors,
        edgecolor="#FFFFFF",
        linewidth=0.8,
        zorder=3,
    )
    chance_percent = 100.0 / candidate_count
    axis.axhline(chance_percent, color="#C83E4D", linestyle=(0, (5, 3)), linewidth=1.8, zorder=2)
    axis.text(
        candidate_count + 0.36,
        chance_percent + 1.4,
        f"Random chance ({chance_percent:.1f}%)",
        ha="right",
        va="bottom",
        fontsize=16,
        color="#A92E3C",
    )
    for rank, (count, percentage) in enumerate(zip(counts, percentages), start=1):
        if count:
            label_height = percentage + 2.2
            if percentage < chance_percent and percentage > chance_percent - 10:
                label_height = chance_percent + 2.2
            axis.text(
                rank,
                label_height,
                f"{count}/{sample_count}\n{percentage:.1f}%",
                ha="center",
                va="bottom",
                fontsize=17,
                linespacing=0.9,
                color="#303030",
            )

    axis.set_xlim(0.5, candidate_count + 0.5)
    axis.set_ylim(0, 108)
    axis.set_xticks(np.arange(1, candidate_count + 1))
    axis.set_xlabel("Rank of Matched Action $\downarrow$", labelpad=8)
    axis.set_ylabel("Samples (%)")
    axis.tick_params(axis="both", width=1.1, length=5)
    style_axis(axis)


def save_figure(figure, output_path):
    figure.savefig(output_path.with_suffix(".png"), dpi=300, bbox_inches="tight", facecolor="white")
    figure.savefig(output_path.with_suffix(".pdf"), bbox_inches="tight", facecolor="white")
    plt.close(figure)


def main():
    args = parse_args()
    csv_path = args.input_dir / "per_sample.csv"
    errors, ranks = load_metrics(csv_path)
    sample_count = len(ranks)
    candidate_count = load_candidate_count(args.input_dir / "metrics.json")
    if ranks.max() > candidate_count:
        raise ValueError(f"Observed rank {ranks.max()} exceeds {candidate_count} retrieval candidates")

    plt.rcParams.update(
        {
            "font.family": "STIXGeneral",
            "mathtext.fontset": "stix",
            "font.size": 18,
            "axes.labelsize": 22,
            "xtick.labelsize": 17,
            "ytick.labelsize": 17,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
        }
    )

    labels = (
        "Persistence",
        "WM:\ntrue action",
        "WM:\nzero action",
        "WM:\nshuffled action",
        "WM:\nnegated action",
    )
    colors = ("#8C8C8C", "#2878B5", "#54A89A", "#9A77B7", "#D45D55")

    fig, axes = plt.subplots(1, 2, figsize=(15.8, 5.4), gridspec_kw={"width_ratios": (1.23, 1.0)})

    draw_feature_mse(
        axes[0],
        errors,
        labels,
        colors,
        sample_count,
        x_label_size=15.5,
        y_label="DINO Token MSE $\downarrow$",
    )
    draw_action_retrieval(axes[1], ranks, sample_count, candidate_count)

    fig.subplots_adjust(left=0.072, right=0.985, bottom=0.22, top=0.965, wspace=0.24)
    output_path = args.input_dir / args.output_stem
    save_figure(fig, output_path)

    feature_fig, feature_axis = plt.subplots(figsize=(12.4, 5.8))
    draw_feature_mse(
        feature_axis,
        errors,
        labels,
        colors,
        sample_count,
        x_label_size=19,
        y_label="DINO Feature MSE $\downarrow$",
    )
    feature_fig.subplots_adjust(left=0.12, right=0.985, bottom=0.25, top=0.965)
    save_figure(feature_fig, args.input_dir / "world_model_feature_mse")

    retrieval_fig, retrieval_axis = plt.subplots(figsize=(8.2, 5.8))
    draw_action_retrieval(retrieval_axis, ranks, sample_count, candidate_count)
    retrieval_fig.subplots_adjust(left=0.16, right=0.985, bottom=0.18, top=0.965)
    save_figure(retrieval_fig, args.input_dir / "world_model_action_retrieval")

    print(f"Saved {output_path.with_suffix('.png')}")
    print(f"Saved {output_path.with_suffix('.pdf')}")
    print(f"Saved {args.input_dir / 'world_model_feature_mse.png'}")
    print(f"Saved {args.input_dir / 'world_model_feature_mse.pdf'}")
    print(f"Saved {args.input_dir / 'world_model_action_retrieval.png'}")
    print(f"Saved {args.input_dir / 'world_model_action_retrieval.pdf'}")


if __name__ == "__main__":
    main()
