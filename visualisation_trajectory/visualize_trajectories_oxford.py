#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script visualizes predicted and GT trajectories on Oxford RobotCar. Usage: python visualisation_trajectory/visualize_trajectories_oxford.py --config config_files/config_oxford.json --checkpoint outputs_oxford/mbloc_best_model.pth
"""


import argparse
import json
import os
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import create_mbloc_model
from data_loaders.dataloader_oxford import OxfordDataset, PlaneTransform, collate_oxford_batch_scr
from src.test_oxford import (
    qexp,
    val_translation,
    val_rotation,
    estimate_pose_ransac_single,
    merge_testing_config,
)


def compute_trajectory_metrics(pred_trajectory, gt_trajectory):
    """Compute trajectory-level translation metrics."""
    min_len = min(len(pred_trajectory), len(gt_trajectory))
    pred_traj = pred_trajectory[:min_len]
    target_traj = gt_trajectory[:min_len]
    translation_errors = np.linalg.norm(pred_traj - target_traj, axis=1)
    return {
        "avg_translation_error": float(np.mean(translation_errors)),
        "final_translation_error": float(translation_errors[-1]),
        "rmse": float(np.sqrt(np.mean(translation_errors**2))),
        "max_error": float(np.max(translation_errors)),
    }


def plot_xy_trajectory(pred_trajectory, gt_trajectory, sequence_name, save_path=None):
    """Create a standalone XY trajectory plot (top-down view)."""
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    # ax.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], "b-", label="Ground Truth", linewidth=2.5, alpha=0.8)
    # ax.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], "r--", label="Predicted", linewidth=2.5, alpha=0.8)
    ax.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], "b-", linewidth=2.5, alpha=0.8)
    ax.plot(pred_trajectory[:, 1], pred_trajectory[:, 0], "r--", linewidth=2.5, alpha=0.8)

    ax.scatter(
        gt_trajectory[0, 1],
        gt_trajectory[0, 0],
        c="black",
        s=300,
        marker="*",
        zorder=5,
        edgecolors="none",
    )

    translation_errors = np.linalg.norm(pred_trajectory - gt_trajectory, axis=1)
    mean_error = np.mean(translation_errors)

    ax.set_xlabel("X (m)", fontsize=14)
    ax.set_ylabel("Y (m)", fontsize=14)
    ax.set_title(
        f"XY Trajectory - {sequence_name}\nMean Translation Error: {mean_error:.3f}m",
        fontsize=14,
        fontweight="bold",
    )
    ax.axis("equal")
    ax.grid(False)
    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"XY trajectory saved to {save_path}")
    plt.close()


def plot_trajectory_comparison(pred_trajectory, gt_trajectory, sequence_name, save_path=None):
    """Create a detailed 6-panel trajectory comparison plot."""
    fig = plt.figure(figsize=(16, 12))
    fig.patch.set_facecolor("white")

    # 3D trajectory
    ax1 = fig.add_subplot(231, projection="3d")
    ax1.set_facecolor("white")
    ax1.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], gt_trajectory[:, 2], "b-", linewidth=2, alpha=0.7)
    ax1.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], pred_trajectory[:, 2], "r--", linewidth=2, alpha=0.7)
    ax1.scatter(gt_trajectory[0, 0], gt_trajectory[0, 1], gt_trajectory[0, 2], c="black", s=180, marker="*", zorder=5)
    ax1.set_xlabel("X (m)", fontsize=10)
    ax1.set_ylabel("Y (m)", fontsize=10)
    ax1.set_zlabel("Z (m)", fontsize=10)
    ax1.set_title(f"3D Trajectory - {sequence_name}", fontsize=12, fontweight="bold")
    ax1.grid(False)

    # XY
    ax2 = fig.add_subplot(232)
    # ax2.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], "b-", label="Ground Truth", linewidth=2.5, alpha=0.8)
    # ax2.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], "r--", label="Predicted", linewidth=2.5, alpha=0.8)
    ax2.set_facecolor("white")
    ax2.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], "b-", linewidth=2.5, alpha=0.8)
    ax2.plot(pred_trajectory[:, 1], pred_trajectory[:, 0], "r--", linewidth=2.5, alpha=0.8)
    # ax2.scatter(gt_trajectory[0, 0], gt_trajectory[0, 1], c="green", s=150, marker="o", label="Start", zorder=5, edgecolors="black")
    # ax2.scatter(gt_trajectory[-1, 0], gt_trajectory[-1, 1], c="red", s=150, marker="s", label="End", zorder=5, edgecolors="black")
    ax2.scatter(gt_trajectory[0, 1], gt_trajectory[0, 0], c="black", s=220, marker="*", zorder=5, edgecolors="none")
    ax2.set_xlabel("X (m)", fontsize=11)
    ax2.set_ylabel("Y (m)", fontsize=11)
    ax2.set_title("XY Plane (Top-Down View)", fontsize=12, fontweight="bold")
    ax2.axis("equal")
    ax2.grid(False)

    # XZ
    ax3 = fig.add_subplot(233)
    ax3.set_facecolor("white")
    ax3.plot(gt_trajectory[:, 0], gt_trajectory[:, 2], "b-", linewidth=2, alpha=0.7)
    ax3.plot(pred_trajectory[:, 0], pred_trajectory[:, 2], "r--", linewidth=2, alpha=0.7)
    ax3.set_xlabel("X (m)", fontsize=11)
    ax3.set_ylabel("Z (m)", fontsize=11)
    ax3.set_title("XZ Plane (Side View)", fontsize=12, fontweight="bold")
    ax3.grid(False)

    # Translation error over time
    translation_errors = np.linalg.norm(pred_trajectory - gt_trajectory, axis=1)
    ax4 = fig.add_subplot(234)
    ax4.plot(translation_errors, "g-", linewidth=2)
    ax4.fill_between(range(len(translation_errors)), translation_errors, alpha=0.3, color="green")
    ax4.set_xlabel("Frame Index", fontsize=11)
    ax4.set_ylabel("Translation Error (m)", fontsize=11)
    ax4.set_title(
        f"Translation Error Over Time\nMean: {np.mean(translation_errors):.3f}m, Max: {np.max(translation_errors):.3f}m",
        fontsize=12,
        fontweight="bold",
    )
    ax4.grid(False)

    # Error distribution
    ax5 = fig.add_subplot(235)
    ax5.hist(translation_errors, bins=50, color="purple", alpha=0.7, edgecolor="black")
    ax5.axvline(np.mean(translation_errors), color="red", linestyle="--", linewidth=2, label=f"Mean: {np.mean(translation_errors):.3f}m")
    ax5.axvline(
        np.median(translation_errors),
        color="orange",
        linestyle="--",
        linewidth=2,
        label=f"Median: {np.median(translation_errors):.3f}m",
    )
    ax5.set_xlabel("Translation Error (m)", fontsize=11)
    ax5.set_ylabel("Frequency", fontsize=11)
    ax5.set_title("Error Distribution", fontsize=12, fontweight="bold")
    ax5.grid(False)

    # Cumulative error
    cumulative_error = np.cumsum(translation_errors)
    ax6 = fig.add_subplot(236)
    ax6.plot(cumulative_error, "m-", linewidth=2)
    ax6.fill_between(range(len(cumulative_error)), cumulative_error, alpha=0.3, color="magenta")
    ax6.set_xlabel("Frame Index", fontsize=11)
    ax6.set_ylabel("Cumulative Error (m)", fontsize=11)
    ax6.set_title(f"Cumulative Translation Error\nTotal: {cumulative_error[-1]:.2f}m", fontsize=12, fontweight="bold")
    ax6.grid(False)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches="tight")
        print(f"Trajectory visualization saved to {save_path}")
    plt.close()


def plot_error_scatter(errors, y_label, color, save_path, title=None):
    """Create scatter plot of per-frame error vs frame index."""
    fig, ax = plt.subplots(figsize=(12, 8))
    x_vals = np.arange(len(errors))
    ax.scatter(x_vals, errors, color=color, s=8, alpha=0.9)
    ax.set_xlabel("Data Num", fontsize=14)
    ax.set_ylabel(y_label, fontsize=14)
    if title:
        ax.set_title(title, fontsize=16)
    ax.grid(True, alpha=0.25)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved scatter plot: {save_path}")


def plot_final_start_star_trajectory(pred_trajectory, gt_trajectory, save_path):
    """
    Create final XY trajectory plot with only the starting frame marker.
    No legend labels for initial/start/predicted are shown.
    """
    fig, ax = plt.subplots(figsize=(10, 10))
    fig.patch.set_facecolor("white")
    ax.set_facecolor("white")
    ax.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], "b-", linewidth=2.2, alpha=0.85)
    ax.plot(pred_trajectory[:, 1], pred_trajectory[:, 0], "r--", linewidth=2.2, alpha=0.85)

    # Black star for starting frame only.
    ax.scatter(
        gt_trajectory[0, 1],
        gt_trajectory[0, 0],
        c="black",
        s=380,
        marker="*",
        zorder=6,
        edgecolors="none",
    )

    ax.axis("equal")
    ax.grid(False)
    plt.tight_layout()
    plt.savefig(save_path, dpi=300, bbox_inches="tight")
    plt.close()
    print(f"Saved final start-star trajectory plot: {save_path}")


def build_oxford_dataset(config, sequence_name, use_augmentation=False):
    """Build a single-sequence Oxford dataset, matching test pipeline conventions."""
    aug_transform = None
    if use_augmentation:
        aug_transform = PlaneTransform(rotation_range=0.0, translation_range=0.0, noise_std=0.01, flip_prob=0.5)

    data_cfg = config.get("data", {})
    return OxfordDataset(
        oxford_root=data_cfg["oxford_root"],
        sequence_ids=[sequence_name],
        train=False,
        valid=True,
        augmentation=aug_transform,
        bounds_zyx=data_cfg.get("bounds_zyx", None),
        num_planes=data_cfg["num_planes"],
        grid_size=data_cfg["grid_size"],
        mode="scr",
    )


def visualize_sequence(
    model,
    dataloader,
    sequence_name,
    device,
    ransac_threshold=1.4,
    max_points=5000,
    max_iter=10000,
    confidence=0.95,
    output_dir=None,
):
    """Visualize trajectory for one Oxford sequence."""
    print(f"\n{'=' * 60}")
    print(f"Processing sequence: {sequence_name}")
    print(f"{'=' * 60}")

    model.eval()
    pred_positions = []
    gt_positions = []
    translation_errors = []
    rotation_errors = []

    with torch.no_grad():
        pbar = tqdm(total=len(dataloader.dataset), desc=f"Processing {sequence_name}")
        for batch in dataloader:
            planes = batch["planes"].to(device)
            lidar_coords = batch["lidar_coords"]
            valid_mask = batch["valid_mask"]
            gt_pose_batch = batch["poses"].numpy()

            pred_delta = model(planes)
            if device.type == "cuda":
                torch.cuda.synchronize()

            bsz, channels, hgt, wid = pred_delta.shape
            num_planes = channels // 3
            pred_delta_reshaped = pred_delta.view(bsz, num_planes, 3, hgt, wid).cpu()
            pred_world = lidar_coords + pred_delta_reshaped

            for b in range(bsz):
                mask = valid_mask[b].bool()
                lidar_flat = lidar_coords[b].permute(0, 2, 3, 1)
                lidar_pts = lidar_flat[mask].numpy()
                pred_flat = pred_world[b].permute(0, 2, 3, 1)
                pred_world_pts = pred_flat[mask].numpy()

                pred_t, pred_q = estimate_pose_ransac_single(
                    lidar_pts,
                    pred_world_pts,
                    threshold=ransac_threshold,
                    max_points=max_points,
                    max_iter=max_iter,
                    confidence=confidence,
                )

                # Keep exactly same GT convention as src/test_oxford.py
                gt_pose = gt_pose_batch[b]
                gt_t = gt_pose[:3]
                gt_q = qexp(gt_pose[3:])

                pred_positions.append(pred_t)
                gt_positions.append(gt_t)

                t_error = val_translation(pred_t, gt_t)
                r_error = val_rotation(pred_q, gt_q)
                translation_errors.append(t_error)
                rotation_errors.append(r_error)

                pbar.update(1)
                pbar.set_postfix({"TE": f"{t_error:.2f}m", "RE": f"{r_error:.2f}deg"})

    if len(pred_positions) == 0:
        print(f"ERROR: No frames processed for {sequence_name}.")
        return None

    pred_trajectory = np.array(pred_positions)
    gt_trajectory = np.array(gt_positions)
    translation_errors = np.array(translation_errors)
    rotation_errors = np.array(rotation_errors)
    metrics = compute_trajectory_metrics(pred_trajectory, gt_trajectory)

    print(f"\n{'-' * 60}")
    print(f"Trajectory Metrics for {sequence_name}:")
    print(f"{'-' * 60}")
    print(f"Frames processed         : {len(pred_trajectory)}")
    print(f"Mean Translation Error   : {metrics['avg_translation_error']:.4f} m")
    print(f"Median Translation Error : {float(np.median(translation_errors)):.4f} m")
    print(f"Final Translation Error  : {metrics['final_translation_error']:.4f} m")
    print(f"RMSE                     : {metrics['rmse']:.4f} m")
    print(f"Max Error                : {metrics['max_error']:.4f} m")
    print(f"Mean Rotation Error      : {np.mean(rotation_errors):.4f} deg")
    print(f"Median Rotation Error    : {np.median(rotation_errors):.4f} deg")
    print(f"{'-' * 60}")

    if output_dir:
        sequence_output_path = Path(output_dir) / sequence_name
        sequence_output_path.mkdir(parents=True, exist_ok=True)

        plot_trajectory_comparison(
            pred_trajectory,
            gt_trajectory,
            sequence_name,
            save_path=sequence_output_path / "mbloc_trajectory.png",
        )
        plot_xy_trajectory(
            pred_trajectory,
            gt_trajectory,
            sequence_name,
            save_path=sequence_output_path / "mbloc_trajectory_xy.png",
        )

        with open(sequence_output_path / "mbloc_metrics.txt", "w") as f:
            f.write(f"Trajectory Metrics for {sequence_name}\n")
            f.write(f"{'=' * 60}\n")
            f.write(f"Frames processed         : {len(pred_trajectory)}\n")
            f.write(f"Mean Translation Error   : {metrics['avg_translation_error']:.4f} m\n")
            f.write(f"Median Translation Error : {float(np.median(translation_errors)):.4f} m\n")
            f.write(f"Final Translation Error  : {metrics['final_translation_error']:.4f} m\n")
            f.write(f"RMSE                     : {metrics['rmse']:.4f} m\n")
            f.write(f"Max Error                : {metrics['max_error']:.4f} m\n")
            f.write(f"Mean Rotation Error      : {np.mean(rotation_errors):.4f} deg\n")
            f.write(f"Median Rotation Error    : {np.median(rotation_errors):.4f} deg\n")

        np.save(sequence_output_path / "mbloc_pred_trajectory.npy", pred_trajectory)
        np.save(sequence_output_path / "mbloc_gt_trajectory.npy", gt_trajectory)
        np.save(sequence_output_path / "mbloc_translation_errors.npy", translation_errors)
        np.save(sequence_output_path / "mbloc_rotation_errors.npy", rotation_errors)
        print(f"\nAll outputs saved to: {sequence_output_path}")

    return {
        "pred_trajectory": pred_trajectory,
        "gt_trajectory": gt_trajectory,
        "metrics": metrics,
        "translation_errors": translation_errors,
        "rotation_errors": rotation_errors,
    }


def resolve_config_path(config_path):
    """Resolve config path relative to repo root when needed."""
    if os.path.isabs(config_path):
        return config_path
    root = os.path.dirname(os.path.abspath(__file__))
    alt1 = os.path.join(root, "config_files", config_path)
    alt2 = os.path.join(root, config_path)
    if os.path.exists(alt1):
        return alt1
    if os.path.exists(alt2):
        return alt2
    return config_path


def main():
    parser = argparse.ArgumentParser(description="Visualize MB-Loc trajectories on Oxford RobotCar.")
    parser.add_argument("--config", required=True, help="Path to config JSON (e.g. config_files/config_oxford.json)")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint (.pth)")
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=None,
        help="Oxford sequences to visualize (e.g. 2019-01-18-14-14-42). Defaults to config data.val_sequences.",
    )
    parser.add_argument("--output_dir", default="./trajectory_visualizations_oxford_inverted", help="Directory to save plots and metrics")
    parser.add_argument(
        "--final_output_dir",
        default="./finaldiagram_10_256",
        help="Directory to save final diagrams and log.txt",
    )
    parser.add_argument("--use_augmentation", action="store_true", help="Apply validation augmentation pipeline during visualization")

    # Test-time RANSAC params (CLI > config.testing > defaults via merge_testing_config)
    parser.add_argument("--ransac_threshold", type=float, default=None, help="RANSAC inlier threshold")
    parser.add_argument("--max_points", type=int, default=None, help="Max points per RANSAC solve")
    parser.add_argument("--max_iter", type=int, default=None, help="Max RANSAC iterations")
    parser.add_argument("--confidence", type=float, default=None, help="RANSAC confidence")

    args = parser.parse_args()
    config_path = resolve_config_path(args.config)

    with open(config_path, "r") as f:
        config = json.load(f)

    testing_cfg = merge_testing_config(config)
    ransac_threshold = args.ransac_threshold if args.ransac_threshold is not None else testing_cfg["ransac_threshold"]
    max_points = args.max_points if args.max_points is not None else testing_cfg["max_points"]
    max_iter = args.max_iter if args.max_iter is not None else testing_cfg["max_iter"]
    confidence = args.confidence if args.confidence is not None else testing_cfg["confidence"]
    batch_size = testing_cfg.get("batch_size", 1)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Config     : {config_path}")
    print(f"Checkpoint : {args.checkpoint}")
    print(f"Output dir : {args.output_dir}")
    print(f"Device     : {device}")
    print(f"Augmentation: {'ON' if args.use_augmentation else 'OFF'}")
    print(f"DataLoader batch size: {batch_size}")
    print(f"RANSAC params: threshold={ransac_threshold}, max_points={max_points}, max_iter={max_iter}, confidence={confidence}")

    model = create_mbloc_model(config["model"]).to(device)
    checkpoint = torch.load(args.checkpoint, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    sequences = args.sequences or config["data"].get("val_sequences", [])
    if not sequences:
        raise ValueError("No sequences specified. Use --sequences or set data.val_sequences in config.")
    print(f"Sequences to visualize: {sequences}")

    all_results = {}
    for sequence_name in sequences:
        try:
            dataset = build_oxford_dataset(config, sequence_name, use_augmentation=args.use_augmentation)
            if len(dataset) == 0:
                print(f"Warning: No data found for {sequence_name}, skipping.")
                continue

            print(f"Loaded {len(dataset)} frames for sequence {sequence_name}")
            dataloader = DataLoader(
                dataset,
                batch_size=batch_size,
                shuffle=False,
                num_workers=0,
                pin_memory=device.type == "cuda",
                drop_last=False,
                collate_fn=collate_oxford_batch_scr,
            )
            results = visualize_sequence(
                model=model,
                dataloader=dataloader,
                sequence_name=sequence_name,
                device=device,
                ransac_threshold=ransac_threshold,
                max_points=max_points,
                max_iter=max_iter,
                confidence=confidence,
                output_dir=args.output_dir,
            )
            if results is not None:
                all_results[sequence_name] = results
        except Exception as exc:
            print(f"Error processing sequence {sequence_name}: {exc}")
            import traceback

            traceback.print_exc()

    if all_results:
        print(f"\n{'=' * 60}")
        print("SUMMARY ACROSS ALL SEQUENCES")
        print(f"{'=' * 60}")

        all_mean_te = []
        all_rmses = []
        all_re = []
        for seq_name, results in all_results.items():
            all_mean_te.append(results["metrics"]["avg_translation_error"])
            all_rmses.append(results["metrics"]["rmse"])
            all_re.extend(results["rotation_errors"].tolist())
            print(
                f"  {seq_name}: Mean TE={results['metrics']['avg_translation_error']:.4f}m  "
                f"RMSE={results['metrics']['rmse']:.4f}m  "
                f"Mean RE={np.mean(results['rotation_errors']):.4f}deg"
            )

        print(f"{'-' * 60}")
        print(f"Overall Mean Translation Error : {np.mean(all_mean_te):.4f} m")
        print(f"Overall Mean RMSE              : {np.mean(all_rmses):.4f} m")
        print(f"Overall Mean Rotation Error    : {np.mean(all_re):.4f} deg")
        print(f"{'=' * 60}")

        summary_path = Path(args.output_dir) / "mbloc_summary_statistics.txt"
        Path(args.output_dir).mkdir(parents=True, exist_ok=True)
        with open(summary_path, "w") as f:
            f.write("SUMMARY ACROSS ALL SEQUENCES\n")
            f.write(f"{'=' * 60}\n")
            for seq_name, results in all_results.items():
                f.write(f"\n{seq_name}:\n")
                f.write(f"  Mean Translation Error : {results['metrics']['avg_translation_error']:.4f} m\n")
                f.write(f"  RMSE                   : {results['metrics']['rmse']:.4f} m\n")
                f.write(f"  Mean Rotation Error    : {np.mean(results['rotation_errors']):.4f} deg\n")
                f.write(f"  Median Rotation Error  : {np.median(results['rotation_errors']):.4f} deg\n")
            f.write(f"\n{'=' * 60}\n")
            f.write(f"Overall Mean Translation Error : {np.mean(all_mean_te):.4f} m\n")
            f.write(f"Overall Mean RMSE              : {np.mean(all_rmses):.4f} m\n")
            f.write(f"Overall Mean Rotation Error    : {np.mean(all_re):.4f} deg\n")
        print(f"Summary saved to: {summary_path}")

        # ------------------------------------------------------------------
        # Final deliverables (requested): log.txt + 3 diagrams in one folder
        # ------------------------------------------------------------------
        final_output_path = Path(args.final_output_dir)
        final_output_path.mkdir(parents=True, exist_ok=True)
        single_sequence = len(all_results) == 1

        log_path = final_output_path / "mbloc_log.txt"
        with open(log_path, "w") as f:
            f.write("FINAL VISUALIZATION LOG\n")
            f.write(f"{'=' * 60}\n")
            f.write(f"Config     : {config_path}\n")
            f.write(f"Checkpoint : {args.checkpoint}\n")
            f.write(f"Device     : {device}\n")
            f.write(f"Sequences  : {list(all_results.keys())}\n")
            f.write(f"RANSAC     : threshold={ransac_threshold}, max_points={max_points}, max_iter={max_iter}, confidence={confidence}\n")
            f.write(f"{'-' * 60}\n")
            for seq_name, results in all_results.items():
                f.write(f"{seq_name}\n")
                f.write(f"  Frames processed         : {len(results['pred_trajectory'])}\n")
                f.write(f"  Mean Translation Error   : {results['metrics']['avg_translation_error']:.4f} m\n")
                f.write(f"  Median Translation Error : {np.median(results['translation_errors']):.4f} m\n")
                f.write(f"  Max Translation Error    : {results['metrics']['max_error']:.4f} m\n")
                f.write(f"  Mean Rotation Error      : {np.mean(results['rotation_errors']):.4f} deg\n")
                f.write(f"  Median Rotation Error    : {np.median(results['rotation_errors']):.4f} deg\n")
                f.write(f"{'-' * 60}\n")
            f.write(f"Overall Mean Translation Error : {np.mean(all_mean_te):.4f} m\n")
            f.write(f"Overall Mean RMSE              : {np.mean(all_rmses):.4f} m\n")
            f.write(f"Overall Mean Rotation Error    : {np.mean(all_re):.4f} deg\n")
        print(f"Saved final log file: {log_path}")

        for seq_name, results in all_results.items():
            suffix = "" if single_sequence else f"_{seq_name}"

            rot_plot_path = final_output_path / f"mbloc_rotation_error_vs_data_num{suffix}.png"
            trans_plot_path = final_output_path / f"mbloc_translation_error_vs_data_num{suffix}.png"
            traj_plot_path = final_output_path / f"mbloc_trajectory_start_star{suffix}.png"

            plot_error_scatter(
                errors=results["rotation_errors"],
                y_label="Error (degree)",
                color="blue",
                save_path=rot_plot_path,
                title=None,
            )
            plot_error_scatter(
                errors=results["translation_errors"],
                y_label="Error (m)",
                color="red",
                save_path=trans_plot_path,
                title=None,
            )
            plot_final_start_star_trajectory(
                pred_trajectory=results["pred_trajectory"],
                gt_trajectory=results["gt_trajectory"],
                save_path=traj_plot_path,
            )

        print(f"Final diagrams and log saved in: {final_output_path}")


if __name__ == "__main__":
    main()