#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script visualizes predicted and GT trajectories on NCLT. Usage: python visualisation_trajectory/visualize_trajectories_nclt.py --config config_files/config_nclt.json --checkpoint outputs_nclt/mbloc_best_model.pth
"""


import torch
import numpy as np
import argparse
import json
import os
import sys
from pathlib import Path
from typing import Optional
from tqdm import tqdm
import matplotlib.pyplot as plt

# Repo root (parent of visualisation_trajectory/)
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.model import create_mbloc_model
from data_loaders.dataloader_nclt import NCLTDataset
from src.test_nclt import (
    estimate_pose_ransac_single_nclt,
    qexp_nclt,
)


def resolve_config_path(config_arg: str) -> str:
    """Same resolution rules as ``src/test_nclt.py``."""
    if os.path.isabs(config_arg) and os.path.isfile(config_arg):
        return config_arg
    candidates = [
        REPO_ROOT / "config_files" / config_arg,
        REPO_ROOT / config_arg,
        Path(config_arg),
    ]
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    raise FileNotFoundError(
        f"Config not found: {config_arg}. Tried: {[str(c) for c in candidates]}"
    )


def resolve_checkpoint_path(checkpoint_arg: str) -> str:
    if os.path.isabs(checkpoint_arg) and os.path.isfile(checkpoint_arg):
        return checkpoint_arg
    candidates = [
        REPO_ROOT / checkpoint_arg,
        Path(checkpoint_arg),
    ]
    for c in candidates:
        if c.is_file():
            return str(c.resolve())
    raise FileNotFoundError(
        f"Checkpoint not found: {checkpoint_arg}. Tried: {[str(c) for c in candidates]}"
    )


def find_default_checkpoint(output_dir: Path) -> Optional[str]:
    """Return ``mbloc_best_model.pth``, or ``mbloc_last_checkpoint.pth`` if best is missing."""
    if not output_dir.is_dir():
        return None
    for name in ("mbloc_best_model.pth", "mbloc_last_checkpoint.pth"):
        candidate = output_dir / name
        if candidate.is_file():
            return str(candidate)
    return None


def default_trajectory_output_dir() -> Path:
    d = REPO_ROOT / "outputs" / "visualisation" / "trajectories"
    d.mkdir(parents=True, exist_ok=True)
    return d


def compute_trajectory_metrics(pred_trajectory, gt_trajectory):
    """Compute trajectory-level metrics."""
    min_len = min(len(pred_trajectory), len(gt_trajectory))
    pred_traj = pred_trajectory[:min_len]
    target_traj = gt_trajectory[:min_len]

    translation_errors = np.linalg.norm(pred_traj - target_traj, axis=1)

    return {
        'avg_translation_error': float(np.mean(translation_errors)),
        'final_translation_error': float(translation_errors[-1]),
        'rmse': float(np.sqrt(np.mean(translation_errors ** 2))),
        'max_error': float(np.max(translation_errors)),
    }


def plot_xy_trajectory(pred_trajectory, gt_trajectory, sequence_name, save_path=None):
    """
    Create a standalone XY trajectory plot (top-down view).
    """
    fig, ax = plt.subplots(figsize=(10, 10))

    # ax.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], 'b-',
    #         label='Ground Truth', linewidth=2.5, alpha=0.8)
    ax.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], 'b-',
            linewidth=2.5, alpha=0.8)
    # ax.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], 'r--',
    #         label='Predicted', linewidth=2.5, alpha=0.8)
    ax.plot(pred_trajectory[:, 1], pred_trajectory[:, 0], 'r--',
            linewidth=2.5, alpha=0.8)

    # ax.scatter(gt_trajectory[0, 0], gt_trajectory[0, 1],
    #            c='green', s=200, marker='o', label='Start', zorder=5,
    #            edgecolors='black', linewidths=2)
    ax.scatter(gt_trajectory[0, 1], gt_trajectory[0, 0],
               c='green', s=200, marker='o', zorder=5,
               edgecolors='black', linewidths=2)
    # ax.scatter(gt_trajectory[-1, 0], gt_trajectory[-1, 1],
    #            c='red', s=200, marker='s', label='End', zorder=5,
    #            edgecolors='black', linewidths=2)
    ax.scatter(gt_trajectory[-1, 1], gt_trajectory[-1, 0],
               c='red', s=200, marker='s', zorder=5,
               edgecolors='black', linewidths=2)
    ax.scatter(
        gt_trajectory[0, 1], gt_trajectory[0, 0],
        c='gold', s=300, marker='*', zorder=6,
        edgecolors='black', linewidths=1.2
    )

    translation_errors = np.linalg.norm(pred_trajectory - gt_trajectory, axis=1)
    mean_error = np.mean(translation_errors)

    ax.set_xlabel('X (m)', fontsize=14)
    ax.set_ylabel('Y (m)', fontsize=14)
    ax.set_title(
        f'XY Trajectory - {sequence_name}\nMean Translation Error: {mean_error:.3f}m',
        fontsize=14, fontweight='bold')
    ax.axis('equal')
    ax.grid(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"XY trajectory saved to {save_path}")

    plt.close()


def plot_trajectory_comparison(pred_trajectory, gt_trajectory, sequence_name, save_path=None):
    """
    Create a detailed 6-panel trajectory comparison plot.
    """
    fig = plt.figure(figsize=(16, 12))

    # 3D trajectory
    ax1 = fig.add_subplot(231, projection='3d')
    # ax1.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], gt_trajectory[:, 2],
    #          'b-', label='Ground Truth', linewidth=2, alpha=0.7)
    ax1.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], gt_trajectory[:, 2],
             'b-', linewidth=2, alpha=0.7)
    # ax1.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], pred_trajectory[:, 2],
    #          'r--', label='Predicted', linewidth=2, alpha=0.7)
    ax1.plot(pred_trajectory[:, 1], pred_trajectory[:, 0], pred_trajectory[:, 2],
             'r--', linewidth=2, alpha=0.7)
    # ax1.scatter(gt_trajectory[0, 0], gt_trajectory[0, 1], gt_trajectory[0, 2],
    #             c='green', s=100, marker='o', label='Start', zorder=5)
    ax1.scatter(gt_trajectory[0, 1], gt_trajectory[0, 0], gt_trajectory[0, 2],
                c='green', s=100, marker='o', zorder=5)
    # ax1.scatter(gt_trajectory[-1, 0], gt_trajectory[-1, 1], gt_trajectory[-1, 2],
    #             c='red', s=100, marker='s', label='End', zorder=5)
    ax1.scatter(gt_trajectory[-1, 1], gt_trajectory[-1, 0], gt_trajectory[-1, 2],
                c='red', s=100, marker='s', zorder=5)
    ax1.scatter(
        gt_trajectory[0, 1], gt_trajectory[0, 0], gt_trajectory[0, 2],
        c='gold', s=180, marker='*', zorder=6, edgecolors='black', linewidths=0.8
    )
    ax1.set_xlabel('X (m)', fontsize=10)
    ax1.set_ylabel('Y (m)', fontsize=10)
    ax1.set_zlabel('Z (m)', fontsize=10)
    ax1.set_title(f'3D Trajectory - {sequence_name}', fontsize=12, fontweight='bold')
    ax1.grid(False)

    # XY plane (top-down view)
    ax2 = fig.add_subplot(232)
    # ax2.plot(gt_trajectory[:, 0], gt_trajectory[:, 1], 'b-',
    #          label='Ground Truth', linewidth=2.5, alpha=0.8)
    ax2.plot(gt_trajectory[:, 1], gt_trajectory[:, 0], 'b-',
             linewidth=2.5, alpha=0.8)
    # ax2.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], 'r--',
    #          label='Predicted', linewidth=2.5, alpha=0.8)
    ax2.plot(pred_trajectory[:, 1], pred_trajectory[:, 0], 'r--',
             linewidth=2.5, alpha=0.8)
    # ax2.scatter(gt_trajectory[0, 0], gt_trajectory[0, 1],
    #             c='green', s=150, marker='o', label='Start', zorder=5, edgecolors='black')
    ax2.scatter(gt_trajectory[0, 1], gt_trajectory[0, 0],
                c='green', s=150, marker='o', zorder=5, edgecolors='black')
    # ax2.scatter(gt_trajectory[-1, 0], gt_trajectory[-1, 1],
    #             c='red', s=150, marker='s', label='End', zorder=5, edgecolors='black')
    ax2.scatter(gt_trajectory[-1, 1], gt_trajectory[-1, 0],
                c='red', s=150, marker='s', zorder=5, edgecolors='black')
    ax2.scatter(
        gt_trajectory[0, 1], gt_trajectory[0, 0],
        c='gold', s=230, marker='*', zorder=6, edgecolors='black', linewidths=1.0
    )
    ax2.set_xlabel('X (m)', fontsize=11)
    ax2.set_ylabel('Y (m)', fontsize=11)
    ax2.set_title('XY Plane (Top-Down View)', fontsize=12, fontweight='bold')
    ax2.axis('equal')
    ax2.grid(False)

    # XZ plane
    ax3 = fig.add_subplot(233)
    ax3.plot(gt_trajectory[:, 0], gt_trajectory[:, 2], 'b-',
             label='Ground Truth', linewidth=2, alpha=0.7)
    ax3.plot(pred_trajectory[:, 0], pred_trajectory[:, 2], 'r--',
             label='Predicted', linewidth=2, alpha=0.7)
    ax3.set_xlabel('X (m)', fontsize=11)
    ax3.set_ylabel('Z (m)', fontsize=11)
    ax3.legend(fontsize=10)
    ax3.set_title('XZ Plane (Side View)', fontsize=12, fontweight='bold')
    ax3.grid(False)

    # Translation error over time
    translation_errors = np.linalg.norm(pred_trajectory - gt_trajectory, axis=1)
    ax4 = fig.add_subplot(234)
    ax4.plot(translation_errors, 'g-', linewidth=2)
    ax4.fill_between(range(len(translation_errors)), translation_errors,
                     alpha=0.3, color='green')
    ax4.set_xlabel('Frame Index', fontsize=11)
    ax4.set_ylabel('Translation Error (m)', fontsize=11)
    ax4.set_title(
        f'Translation Error Over Time\nMean: {np.mean(translation_errors):.3f}m, '
        f'Max: {np.max(translation_errors):.3f}m',
        fontsize=12, fontweight='bold')
    ax4.grid(False)

    # Error distribution histogram
    ax5 = fig.add_subplot(235)
    ax5.hist(translation_errors, bins=50, color='purple', alpha=0.7, edgecolor='black')
    ax5.axvline(np.mean(translation_errors), color='red', linestyle='--',
                linewidth=2, label=f'Mean: {np.mean(translation_errors):.3f}m')
    ax5.axvline(np.median(translation_errors), color='orange', linestyle='--',
                linewidth=2, label=f'Median: {np.median(translation_errors):.3f}m')
    ax5.set_xlabel('Translation Error (m)', fontsize=11)
    ax5.set_ylabel('Frequency', fontsize=11)
    ax5.set_title('Error Distribution', fontsize=12, fontweight='bold')
    ax5.legend(fontsize=10)
    ax5.grid(False)

    # Cumulative error
    cumulative_error = np.cumsum(translation_errors)
    ax6 = fig.add_subplot(236)
    ax6.plot(cumulative_error, 'm-', linewidth=2)
    ax6.fill_between(range(len(cumulative_error)), cumulative_error,
                     alpha=0.3, color='magenta')
    ax6.set_xlabel('Frame Index', fontsize=11)
    ax6.set_ylabel('Cumulative Error (m)', fontsize=11)
    ax6.set_title(
        f'Cumulative Translation Error\nTotal: {cumulative_error[-1]:.2f}m',
        fontsize=12, fontweight='bold')
    ax6.grid(False)

    plt.tight_layout()

    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Trajectory visualization saved to {save_path}")

    plt.close()


def visualize_sequence(
    model,
    dataset,
    sequence_name,
    config,
    device,
    ransac_threshold=1.4,
    max_points=5000,
    max_iter=10000,
    confidence=0.95,
    output_dir=None,
):
    """
    Visualize trajectory for a single sequence.
    RANSAC matches ``test_nclt.estimate_pose_ransac_single_nclt`` (sequential frames).
    """
    print(f"\n{'='*60}")
    print(f"Processing sequence: {sequence_name}")
    print(f"{'='*60}")

    # Load pose stats for denormalization (same search order as test_nclt.py)
    nclt_root = config['data']['nclt_root']
    pose_stats_file = os.path.join(nclt_root, 'NCLT', 'NCLT_pose_stats.txt')
    if os.path.exists(pose_stats_file):
        pose_stats = np.loadtxt(pose_stats_file)
        pose_m = pose_stats[0]
    else:
        alt_pose_stats = os.path.join(nclt_root, 'NCLT_pose_stats.txt')
        if os.path.exists(alt_pose_stats):
            pose_stats = np.loadtxt(alt_pose_stats)
            pose_m = pose_stats[0]
        else:
            print("Warning: pose_stats file not found, using zeros")
            pose_m = np.zeros(3)

    model.eval()

    pred_positions  = []
    gt_positions    = []
    translation_errors = []
    rotation_errors    = []

    with torch.no_grad():
        pbar = tqdm(range(len(dataset)), desc=f"Processing {sequence_name}")

        for idx in pbar:
            batch = dataset[idx]

            # Add batch dimension and move to device
            planes       = batch['planes'].unsqueeze(0).to(device)        # [1, num_planes, H, W]
            lidar_coords = batch['lidar_coords'].unsqueeze(0).to(device)  # [1, num_planes, 3, H, W]
            valid_mask   = batch['valid_mask'].unsqueeze(0).to(device)    # [1, num_planes, H, W]
            gt_pose      = batch['poses']                                  # [6] — stays CPU

            # Network inference
            pred_delta = model(planes)                                     # [1, num_planes*3, H, W]

            # Reshape and compute world coordinates
            B, C, H, W  = pred_delta.shape
            num_planes  = C // 3
            pred_delta_r = pred_delta.view(B, num_planes, 3, H, W)
            pred_world   = lidar_coords + pred_delta_r                    # [1, num_planes, 3, H, W]

            # Extract valid points and move to CPU for RANSAC
            mask           = valid_mask[0].bool()                          # [num_planes, H, W]
            lidar_flat     = lidar_coords[0].permute(0, 2, 3, 1)          # [num_planes, H, W, 3]
            pred_flat      = pred_world[0].permute(0, 2, 3, 1)            # [num_planes, H, W, 3]
            lidar_pts      = lidar_flat[mask].cpu().numpy()                # [N, 3]
            pred_world_pts = pred_flat[mask].cpu().numpy()                 # [N, 3]

            # Same RANSAC as src/test_nclt.py (numpy; subsample + iter limits)
            pred_t, pred_q = estimate_pose_ransac_single_nclt(
                lidar_pts,
                pred_world_pts,
                ransac_threshold,
                max_points,
                max_iter,
                confidence,
            )

            # Ground truth pose (denormalize) — same as test_nclt
            gt_pose_np = gt_pose.numpy()
            gt_t = gt_pose_np[:3] + pose_m
            gt_q = qexp_nclt(gt_pose_np[3:])

            pred_positions.append(pred_t)
            gt_positions.append(gt_t)

            # Compute errors
            t_error = np.linalg.norm(pred_t - gt_t)
            d = np.abs(np.dot(gt_q, pred_q))
            d = np.minimum(1.0, np.maximum(-1.0, d))
            r_error = 2 * np.arccos(d) * 180 / np.pi

            translation_errors.append(t_error)
            rotation_errors.append(r_error)

            pbar.set_postfix({
                'TE': f'{t_error:.2f}m',
                'RE': f'{r_error:.2f}°'
            })

    if len(pred_positions) == 0:
        print(f"ERROR: No frames successfully processed for {sequence_name}.")
        return None

    # Convert to numpy arrays
    pred_trajectory    = np.array(pred_positions)
    gt_trajectory      = np.array(gt_positions)
    translation_errors = np.array(translation_errors)
    rotation_errors    = np.array(rotation_errors)

    # Compute metrics
    metrics = compute_trajectory_metrics(pred_trajectory, gt_trajectory)

    print(f"\n{'-'*60}")
    print(f"Trajectory Metrics for {sequence_name}:")
    print(f"{'-'*60}")
    print(f"Frames processed         : {len(pred_trajectory)}")
    print(f"Mean Translation Error   : {metrics['avg_translation_error']:.4f} m")
    print(f"Median Translation Error : {float(np.median(translation_errors)):.4f} m")
    print(f"Final Translation Error  : {metrics['final_translation_error']:.4f} m")
    print(f"RMSE                     : {metrics['rmse']:.4f} m")
    print(f"Max Error                : {metrics['max_error']:.4f} m")
    print(f"Mean Rotation Error      : {np.mean(rotation_errors):.4f} deg")
    print(f"Median Rotation Error    : {np.median(rotation_errors):.4f} deg")
    print(f"{'-'*60}")

    # Save outputs
    if output_dir:
        sequence_output_path = Path(output_dir) / sequence_name
        sequence_output_path.mkdir(parents=True, exist_ok=True)

        # Detailed 6-panel plot
        plot_trajectory_comparison(
            pred_trajectory, gt_trajectory, sequence_name,
            save_path=sequence_output_path / 'mbloc_trajectory.png'
        )

        # Standalone XY top-down plot
        plot_xy_trajectory(
            pred_trajectory, gt_trajectory, sequence_name,
            save_path=sequence_output_path / 'mbloc_trajectory_xy.png'
        )

        # Save metrics
        metrics_path = sequence_output_path / 'mbloc_metrics.txt'
        with open(metrics_path, 'w') as f:
            f.write(f"Trajectory Metrics for {sequence_name}\n")
            f.write(f"{'='*60}\n")
            f.write(f"Frames processed         : {len(pred_trajectory)}\n")
            f.write(f"Mean Translation Error   : {metrics['avg_translation_error']:.4f} m\n")
            f.write(f"Median Translation Error : {float(np.median(translation_errors)):.4f} m\n")
            f.write(f"Final Translation Error  : {metrics['final_translation_error']:.4f} m\n")
            f.write(f"RMSE                     : {metrics['rmse']:.4f} m\n")
            f.write(f"Max Error                : {metrics['max_error']:.4f} m\n")
            f.write(f"Mean Rotation Error      : {np.mean(rotation_errors):.4f} deg\n")
            f.write(f"Median Rotation Error    : {np.median(rotation_errors):.4f} deg\n")

        # Save raw arrays
        np.save(sequence_output_path / 'mbloc_pred_trajectory.npy',    pred_trajectory)
        np.save(sequence_output_path / 'mbloc_gt_trajectory.npy',      gt_trajectory)
        np.save(sequence_output_path / 'mbloc_translation_errors.npy', translation_errors)
        np.save(sequence_output_path / 'mbloc_rotation_errors.npy',    rotation_errors)

        print(f"\nAll outputs saved to: {sequence_output_path}")

    return {
        'pred_trajectory':    pred_trajectory,
        'gt_trajectory':      gt_trajectory,
        'metrics':            metrics,
        'translation_errors': translation_errors,
        'rotation_errors':    rotation_errors,
    }


def main():
    parser = argparse.ArgumentParser(
        description="Visualize MB-Loc trajectories on NCLT"
    )
    parser.add_argument(
        "--config",
        required=True,
        help="Path to config JSON (e.g. config_files/config_nclt.json)",
    )
    parser.add_argument(
        "--checkpoint",
        default=None,
        help="Path to checkpoint .pth. If omitted, uses mbloc_best_model.pth (or "
        "mbloc_last_checkpoint.pth) in training.output_dir from the config.",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=None,
        help="Sequences to visualize (e.g. 2012-02-12). Defaults to val_sequences from config.",
    )
    parser.add_argument(
        "--ransac_threshold", type=float, default=1.4,
        help="RANSAC inlier threshold (default: 1.4); same as test_nclt.py",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=5000,
        help="Max correspondences for RANSAC subsampling (default: 5000, same as test_nclt.py)",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=10000,
        help="Max RANSAC iterations (default: 10000)",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=0.95,
        help="RANSAC confidence (default: 0.95)",
    )
    parser.add_argument(
        "--output_dir",
        default="",
        help="Where to save plots and npy files (default: outputs/visualisation/trajectories)",
    )

    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    with open(config_path, "r") as f:
        config = json.load(f)

    # Resolve checkpoint: explicit path or latest under training.output_dir
    if args.checkpoint:
        ckpt_path = resolve_checkpoint_path(args.checkpoint)
    else:
        out_dir_cfg = config.get("training", {}).get("output_dir", "")
        out_root = Path(out_dir_cfg)
        if not out_root.is_absolute():
            out_root = (REPO_ROOT / out_dir_cfg).resolve()
        latest = find_default_checkpoint(out_root)
        if not latest:
            raise SystemExit(
                "No --checkpoint given and no mbloc_best_model.pth or "
                f"mbloc_last_checkpoint.pth found under training.output_dir={out_root}. "
                "Pass --checkpoint explicitly."
            )
        ckpt_path = latest
        print(f"Using checkpoint from output_dir: {ckpt_path}")

    out_dir = Path(args.output_dir) if args.output_dir else default_trajectory_output_dir()
    out_dir.mkdir(parents=True, exist_ok=True)
    out_dir = out_dir.resolve()

    run_info = out_dir / "mbloc_run_info.txt"
    with open(run_info, "w") as f:
        f.write(f"config: {config_path}\n")
        f.write(f"checkpoint: {ckpt_path}\n")
        f.write(f"ransac_threshold: {args.ransac_threshold}\n")
        f.write(f"max_points: {args.max_points}\n")
        f.write(f"max_iter: {args.max_iter}\n")
        f.write(f"confidence: {args.confidence}\n")

    print(f"Config     : {config_path}")
    print(f"Checkpoint : {ckpt_path}")
    print(f"Output dir : {out_dir}")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device     : {device}")

    # Create model (same as test_nclt.py)
    model = create_mbloc_model(config["model"]).to(device)
    checkpoint = torch.load(ckpt_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint.get('epoch', '?')}")

    # Determine sequences
    sequences = args.sequences or config['data'].get('val_sequences', [])
    if not sequences:
        print("ERROR: No sequences specified. Use --sequences or set val_sequences in config.")
        return

    print(f"\nSequences to visualize: {sequences}")

    all_results = {}
    for sequence_name in sequences:
        try:
            dataset = NCLTDataset(
                nclt_root=config["data"]["nclt_root"],
                sequence_ids=[sequence_name],
                train=False,
                valid=True,
                augmentation=None,
                bounds_zyx=config["data"]["bounds_zyx"],
                num_planes=config["data"]["num_planes"],
                grid_size=config["data"]["grid_size"],
            )

            if len(dataset) == 0:
                print(f"Warning: No data found for {sequence_name}, skipping.")
                continue

            print(f"Loaded {len(dataset)} frames for sequence {sequence_name}")

            results = visualize_sequence(
                model=model,
                dataset=dataset,
                sequence_name=sequence_name,
                config=config,
                device=device,
                ransac_threshold=args.ransac_threshold,
                max_points=args.max_points,
                max_iter=args.max_iter,
                confidence=args.confidence,
                output_dir=str(out_dir),
            )

            if results is not None:
                all_results[sequence_name] = results

        except Exception as e:
            print(f"Error processing sequence {sequence_name}: {e}")
            import traceback
            traceback.print_exc()
            continue

    # Overall summary
    if all_results:
        print(f"\n{'='*60}")
        print("SUMMARY ACROSS ALL SEQUENCES")
        print(f"{'='*60}")

        all_mean_te = []
        all_rmses   = []
        all_re      = []

        for seq_name, results in all_results.items():
            all_mean_te.append(results['metrics']['avg_translation_error'])
            all_rmses.append(results['metrics']['rmse'])
            all_re.extend(results['rotation_errors'].tolist())
            print(f"  {seq_name}: Mean TE={results['metrics']['avg_translation_error']:.4f}m  "
                  f"RMSE={results['metrics']['rmse']:.4f}m  "
                  f"Mean RE={np.mean(results['rotation_errors']):.4f}°")

        print(f"{'-'*60}")
        print(f"Overall Mean Translation Error : {np.mean(all_mean_te):.4f} m")
        print(f"Overall Mean RMSE              : {np.mean(all_rmses):.4f} m")
        print(f"Overall Mean Rotation Error    : {np.mean(all_re):.4f} deg")
        print(f"{'='*60}")

        # Save summary
        summary_path = out_dir / "mbloc_summary_statistics.txt"
        with open(summary_path, 'w') as f:
            f.write("SUMMARY ACROSS ALL SEQUENCES\n")
            f.write(f"{'='*60}\n")
            for seq_name, results in all_results.items():
                f.write(f"\n{seq_name}:\n")
                f.write(f"  Mean Translation Error : {results['metrics']['avg_translation_error']:.4f} m\n")
                f.write(f"  RMSE                   : {results['metrics']['rmse']:.4f} m\n")
                f.write(f"  Mean Rotation Error    : {np.mean(results['rotation_errors']):.4f} deg\n")
                f.write(f"  Median Rotation Error  : {np.median(results['rotation_errors']):.4f} deg\n")
            f.write(f"\n{'='*60}\n")
            f.write(f"Overall Mean Translation Error : {np.mean(all_mean_te):.4f} m\n")
            f.write(f"Overall Mean RMSE              : {np.mean(all_rmses):.4f} m\n")
            f.write(f"Overall Mean Rotation Error    : {np.mean(all_re):.4f} deg\n")

        print(f"\nSummary saved to: {summary_path}")


if __name__ == "__main__":
    main()