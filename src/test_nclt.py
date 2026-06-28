#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This is the test script for MB-Loc on the NCLT dataset. Usage: python src/test_nclt.py --config config_files/config_nclt.json --checkpoint outputs_nclt/mbloc_best_model.pth
"""


import torch
import numpy as np
import argparse
import json
import os
import sys
import time
from pathlib import Path
from tqdm import tqdm
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import transforms3d.quaternions as txq
import transforms3d.euler as euler
import open3d
from concurrent.futures import ProcessPoolExecutor

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.model import create_mbloc_model
from src.loss import SceneCoordinateLoss
from data_loaders.dataloader_nclt import create_nclt_dataloaders


def qexp_nclt(q):
    """
    Applies the exponential map to log quaternion.
    :param q: (3,)
    :return: (4,)
    """
    n = np.linalg.norm(q)
    q = np.hstack((np.cos(n), np.sinc(n / np.pi) * q))
    return q


def compute_translation_error_nclt(pred_p, gt_p):
    """
    Compute translation error in meters.
    input:
        pred_p: [3,]
        gt_p: [3,]
    returns:
        translation error (m)
    """
    if isinstance(pred_p, np.ndarray):
        predicted = pred_p
        groundtruth = gt_p
    else:
        predicted = pred_p.cpu().numpy()
        groundtruth = gt_p.cpu().numpy()
    error = np.linalg.norm(groundtruth - predicted)
    return error


def compute_rotation_error_nclt(pred_q, gt_q):
    """
    Compute rotation error in degrees.
    input:
        pred_q: [4,]
        gt_q: [4,]
    returns:
        rotation error (degrees)
    """
    if isinstance(pred_q, np.ndarray):
        predicted = pred_q
        groundtruth = gt_q
    else:
        predicted = pred_q.cpu().numpy()
        groundtruth = gt_q.cpu().numpy()

    d = np.abs(np.dot(groundtruth, predicted))
    d = np.minimum(1.0, np.maximum(-1.0, d))
    error = 2 * np.arccos(d) * 180 / np.pi
    return error


def pin_axes_origin(ax, ax2=None):
    """Pin plot axes at the origin while preserving top/right limits."""
    _, x_right = ax.get_xlim()
    _, y_top = ax.get_ylim()
    ax.set_xlim(0, x_right)
    ax.set_ylim(0, y_top)
    ax.margins(x=0, y=0)
    if ax2 is not None:
        _, y2_top = ax2.get_ylim()
        ax2.set_ylim(0, y2_top)
        ax2.margins(y=0)


def estimate_pose_ransac_single_nclt(source_pts, target_pts, threshold=1.4, max_points=30000, max_iter=10000, confidence=0.95):
    """
    Use RANSAC to estimate 6DOF pose from point correspondences.
    Estimate 6DOF pose from point correspondences via numpy RANSAC.

    Args:
        source_pts: [N, 3] source points (lidar frame)
        target_pts: [N, 3] target points (predicted world frame)
        threshold: RANSAC inlier threshold
        max_points: Maximum points to use for RANSAC (subsampling for speed)
        max_iter: Maximum RANSAC iterations (default 10000, was 100000)
        confidence: RANSAC confidence threshold (default 0.95, was 0.999)

    Returns:
        pred_t: [3] translation
        pred_q: [4] quaternion
    """
    source_pc = source_pts.reshape(-1, 3)
    target_pc = target_pts.reshape(-1, 3)
    num_points = source_pc.shape[0]

    pred_t = np.zeros(3)
    pred_q = np.array([1.0, 0.0, 0.0, 0.0])  # Identity quaternion

    if num_points < 10:
        return pred_t, pred_q

    # Subsample points for faster RANSAC
    if num_points > max_points:
        indices = np.random.choice(num_points, max_points, replace=False)
        source_pc = source_pc[indices]
        target_pc = target_pc[indices]
        num_points = max_points

    def svd_rigid_transform(src, dst):
        """Estimate rigid transform via SVD. src, dst: [3, 3] (3 point pairs)."""
        centroid_src = src.mean(axis=0)
        centroid_dst = dst.mean(axis=0)
        H = (src - centroid_src).T @ (dst - centroid_dst)
        U, _, Vt = np.linalg.svd(H)
        R = Vt.T @ U.T
        if np.linalg.det(R) < 0:
            Vt[-1, :] *= -1
            R = Vt.T @ U.T
        t = centroid_dst - R @ centroid_src
        return R, t

    def ransac_numpy(src, dst, threshold=1.4, max_iter=10000, confidence=0.95):
        best_inliers = 0
        best_R, best_t = np.eye(3), np.zeros(3)
        n = len(src)
        thresh_sq = threshold ** 2
        log1p = np.log(1 - confidence)

        for i in range(max_iter):
            idx = np.random.choice(n, 3, replace=False)
            R, t = svd_rigid_transform(src[idx], dst[idx])
            residuals = np.sum((src @ R.T + t - dst) ** 2, axis=1)
            inliers = np.sum(residuals < thresh_sq)

            if inliers > best_inliers:
                best_inliers = inliers
                best_R, best_t = R, t
                # Early termination
                inlier_ratio = inliers / n
                if inlier_ratio > 0:
                    k = log1p / np.log(1 - inlier_ratio**3 + 1e-10)
                    if i >= k:
                        break

        # Final refinement on all inliers
        residuals = np.sum((src @ best_R.T + best_t - dst) ** 2, axis=1)
        inlier_mask = residuals < thresh_sq
        if inlier_mask.sum() >= 3:
            best_R, best_t = svd_rigid_transform(src[inlier_mask], dst[inlier_mask])

        pred_t = best_t
        pred_q = txq.mat2quat(best_R)
        return pred_t, pred_q

    return ransac_numpy(source_pc, target_pc, threshold, max_iter, confidence)


def ransac_worker_nclt(args):
    """
    Worker function for parallel RANSAC processing.
    Must be defined at module level for multiprocessing to work.

    Args:
        args: tuple of (lidar_pts, pred_world_pts, threshold, max_points, max_iter, confidence)

    Returns:
        tuple of (pred_t, pred_q)
    """
    lidar_pts, pred_world_pts, threshold, max_points, max_iter, confidence = args
    return estimate_pose_ransac_single_nclt(lidar_pts, pred_world_pts, threshold, max_points, max_iter, confidence)


def test_nclt_parallel(config, checkpoint_path, ransac_threshold=1.4, num_workers=8, batch_chunk_size=16,
                       max_points=27000, max_iter=10000, confidence=0.95, use_augmentation=False,
                       combined_error_ylim=600.0, combined_variance_ylim=400000.0,
                       combined_xlim_max=None):
    """
    Run testing on validation set with PARALLEL RANSAC pose estimation.

    Args:
        config: Configuration dictionary
        checkpoint_path: Path to model checkpoint
        ransac_threshold: RANSAC inlier threshold
        num_workers: Number of parallel workers for RANSAC
        batch_chunk_size: Number of samples to accumulate before parallel RANSAC
        max_points: Maximum points per RANSAC call
        max_iter: Maximum RANSAC iterations
        confidence: RANSAC confidence threshold
    """
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"Using device: {device}")
    print(f"Augmentation: {'ON' if use_augmentation else 'OFF'}")
    print(f"Parallel RANSAC: {num_workers} workers, batch size {batch_chunk_size}")
    print(f"RANSAC params: max_points={max_points}, max_iter={max_iter}, confidence={confidence}")

    # Load model
    model = create_mbloc_model(config['model']).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    # Loss function for L1 loss reporting
    criterion = SceneCoordinateLoss().to(device)

    # Create validation dataloader (batch_size=1 for per-sample processing)
    _, val_loader = create_nclt_dataloaders(
        nclt_root=config['data']['nclt_root'],
        train_sequences=config['data']['train_sequences'],
        val_sequences=config['data']['val_sequences'],
        batch_size=1,  # Process one at a time for network, batch RANSAC
        num_workers=config['training']['num_workers'],
        use_augmentation=use_augmentation,
        augment_val=use_augmentation,
        bounds_zyx=config['data']['bounds_zyx'],
        num_planes=config['data']['num_planes'],
        grid_size=config['data']['grid_size'],
        mode='scr',
    )

    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"RANSAC threshold: {ransac_threshold}")

    # Try to load pose stats for denormalization
    pose_stats_file = os.path.join(config['data']['nclt_root'], 'NCLT', 'NCLT_pose_stats.txt')
    if os.path.exists(pose_stats_file):
        pose_stats = np.loadtxt(pose_stats_file)
        pose_m = pose_stats[0]  # Mean
        pose_s = pose_stats[1]  # Std
        print(f"Loaded pose stats from {pose_stats_file}")
    else:
        # Try alternate location
        alt_pose_stats = os.path.join(config['data']['nclt_root'], 'NCLT_pose_stats.txt')
        if os.path.exists(alt_pose_stats):
            pose_stats = np.loadtxt(alt_pose_stats)
            pose_m = pose_stats[0]
            pose_s = pose_stats[1]
            print(f"Loaded pose stats from {alt_pose_stats}")
        else:
            print("Warning: pose_stats file not found, using zeros for mean")
            pose_m = np.zeros(3)
            pose_s = np.ones(3)

    # Storage for results
    error_t_list = []
    error_t_xy_list = []
    error_q_list = []
    l1_loss_list = []
    pose_var_list = []

    time_results_network = []
    time_results_ransac = []

    # Accumulators for batched RANSAC
    ransac_batch = []
    gt_poses_batch = []
    l1_losses_batch = []
    pose_vars_batch = []

    def process_ransac_batch():
        """Process accumulated RANSAC jobs in parallel."""
        nonlocal ransac_batch, gt_poses_batch, l1_losses_batch, pose_vars_batch

        if not ransac_batch:
            return

        start_ransac = time.time()
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(ransac_worker_nclt, ransac_batch))
        end_ransac = time.time()

        # Record time per sample
        time_per_sample = (end_ransac - start_ransac) / len(ransac_batch)
        for _ in range(len(ransac_batch)):
            time_results_ransac.append(time_per_sample)

        # Process results
        for (pred_t, pred_q), gt_pose, l1_val, pose_var in zip(results, gt_poses_batch, l1_losses_batch, pose_vars_batch):
            gt_t = gt_pose[:3] + pose_m
            gt_q = qexp_nclt(gt_pose[3:])

            error_t = compute_translation_error_nclt(pred_t, gt_t)
            error_t_xy = compute_translation_error_nclt(pred_t[:2], gt_t[:2])
            error_q = compute_rotation_error_nclt(pred_q, gt_q)

            error_t_list.append(error_t)
            error_t_xy_list.append(error_t_xy)
            error_q_list.append(error_q)
            l1_loss_list.append(l1_val)
            pose_var_list.append(pose_var)

        # Clear batches
        ransac_batch = []
        gt_poses_batch = []
        l1_losses_batch = []
        pose_vars_batch = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Testing (Parallel RANSAC)")

        for batch in pbar:
            # Get data
            planes = batch['planes'].to(device)           # [1, num_planes, H, W]
            delta_coords_gt = batch['delta_coords'].to(device)  # [1, num_planes*3, H, W]
            lidar_coords = batch['lidar_coords']          # [1, num_planes, 3, H, W]
            valid_mask = batch['valid_mask']              # [1, num_planes, H, W]
            gt_pose = batch['poses'].numpy()[0]           # [6] normalized pose

            # Network inference
            start_net = time.time()
            pred_delta = model(planes)  # [1, num_planes*3, H, W]
            torch.cuda.synchronize() if device.type == 'cuda' else None
            end_net = time.time()
            time_results_network.append(end_net - start_net)

            # Compute L1 loss
            l1_loss = criterion(pred_delta, delta_coords_gt, valid_mask.to(device))

            # Reshape pred_delta to [1, num_planes, 3, H, W]
            B, C, H, W = pred_delta.shape
            num_planes = C // 3
            pred_delta_reshaped = pred_delta.view(B, num_planes, 3, H, W).cpu()

            # Compute predicted world coordinates: world = lidar + delta
            pred_world = lidar_coords + pred_delta_reshaped  # [1, num_planes, 3, H, W]

            # Extract valid points for RANSAC
            mask = valid_mask[0].bool()  # [num_planes, H, W]

            # lidar_coords: [1, num_planes, 3, H, W] -> extract valid points
            lidar_flat = lidar_coords[0].permute(0, 2, 3, 1)  # [num_planes, H, W, 3]
            lidar_pts = lidar_flat[mask].numpy()  # [N, 3]

            # pred_world: [1, num_planes, 3, H, W] -> extract valid points
            pred_flat = pred_world[0].permute(0, 2, 3, 1)  # [num_planes, H, W, 3]
            pred_world_pts = pred_flat[mask].numpy()  # [N, 3]
            pose_var = float(np.mean(np.var(pred_world_pts, axis=0))) if len(pred_world_pts) > 0 else 0.0

            # Accumulate for batch RANSAC
            ransac_batch.append((lidar_pts, pred_world_pts, ransac_threshold, max_points, max_iter, confidence))
            gt_poses_batch.append(gt_pose)
            l1_losses_batch.append(l1_loss.item())
            pose_vars_batch.append(pose_var)

            # Process batch when full
            if len(ransac_batch) >= batch_chunk_size:
                process_ransac_batch()

                if error_t_list:
                    pbar.set_postfix({
                        'TE': f'{error_t_list[-1]:.2f}m',
                        'RE': f'{error_q_list[-1]:.2f}°',
                        'L1': f'{l1_losses_batch[-1] if l1_losses_batch else l1_loss_list[-1]:.2f}'
                    })

        # Process remaining samples
        process_ransac_batch()

    # Compute statistics
    error_t_arr = np.array(error_t_list)
    error_t_xy_arr = np.array(error_t_xy_list)
    error_q_arr = np.array(error_q_list)
    l1_arr = np.array(l1_loss_list)

    mean_time_network = np.mean(time_results_network)
    mean_time_ransac = np.mean(time_results_ransac)

    print("\n" + "="*60)
    print("TEST RESULTS - PARALLEL RANSAC")
    print("="*60)
    print(f"Mean Translation Error (XYZ):   {np.mean(error_t_arr):.4f} m")
    print(f"Mean Translation Error (XY):    {np.mean(error_t_xy_arr):.4f} m")
    print(f"Mean Rotation Error:            {np.mean(error_q_arr):.4f} deg")
    print("-"*60)
    print(f"Median Translation Error (XYZ): {np.median(error_t_arr):.4f} m")
    print(f"Median Translation Error (XY):  {np.median(error_t_xy_arr):.4f} m")
    print(f"Median Rotation Error:          {np.median(error_q_arr):.4f} deg")
    print("-"*60)
    print(f"Mean L1 Loss:                   {np.mean(l1_arr):.4f}")
    print(f"Mean Network Time:              {mean_time_network*1000:.2f} ms")
    print(f"Mean RANSAC Time (per sample):  {mean_time_ransac*1000:.2f} ms")
    print(f"Parallel workers:               {num_workers}")
    print(f"Batch chunk size:               {batch_chunk_size}")
    print("="*60)

    # Save results to file
    output_dir = Path(checkpoint_path).parent
    aug_tag = "_aug" if use_augmentation else "_noaug"
    results_file = output_dir / f'mbloc_test_results_nclt{aug_tag}.txt'
    with open(results_file, 'w') as f:
        f.write("MB-Loc Test Results (Parallel RANSAC)\n")
        f.write("="*60 + "\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"RANSAC threshold: {ransac_threshold}\n")
        f.write(f"RANSAC max_points: {max_points}\n")
        f.write(f"RANSAC max_iter: {max_iter}\n")
        f.write(f"RANSAC confidence: {confidence}\n")
        f.write(f"Parallel workers: {num_workers}\n")
        f.write(f"Batch chunk size: {batch_chunk_size}\n")
        f.write(f"Samples: {len(error_t_arr)}\n")
        f.write("-"*60 + "\n")
        f.write(f"Mean Translation Error (XYZ):   {np.mean(error_t_arr):.4f} m\n")
        f.write(f"Mean Translation Error (XY):    {np.mean(error_t_xy_arr):.4f} m\n")
        f.write(f"Mean Rotation Error:            {np.mean(error_q_arr):.4f} deg\n")
        f.write("-"*60 + "\n")
        f.write(f"Median Translation Error (XYZ): {np.median(error_t_arr):.4f} m\n")
        f.write(f"Median Translation Error (XY):  {np.median(error_t_xy_arr):.4f} m\n")
        f.write(f"Median Rotation Error:          {np.median(error_q_arr):.4f} deg\n")
        f.write("-"*60 + "\n")
        f.write(f"Mean L1 Loss:                   {np.mean(l1_arr):.4f}\n")
        f.write(f"Mean Network Time:              {mean_time_network*1000:.2f} ms\n")
        f.write(f"Mean RANSAC Time (per sample):  {mean_time_ransac*1000:.2f} ms\n")
    print(f"\nResults saved to: {results_file}")

    # Save per-sample errors for analysis
    np.savetxt(output_dir / f'mbloc_error_t_nclt{aug_tag}.txt', error_t_arr, fmt='%8.7f')
    np.savetxt(output_dir / f'mbloc_error_q_nclt{aug_tag}.txt', error_q_arr, fmt='%8.7f')

    # Save frame-wise error and variance plots
    framewise_dir = Path("outputs") / "mbloc_framewiseerror"
    framewise_dir.mkdir(parents=True, exist_ok=True)
    pose_var_arr = np.array(pose_var_list)
    frame_idx = np.arange(len(error_t_arr))

    plot_style = {
        "font.size": 13,
        "axes.labelsize": 20,
        "axes.titlesize": 20,
        "xtick.labelsize": 14,
        "ytick.labelsize": 14,
        "legend.fontsize": 14,
    }

    with plt.rc_context(plot_style):
        # Translation error vs frame
        fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
        ax.plot(frame_idx, error_t_arr, color="red", marker="o", markersize=2.0, linewidth=1.0, alpha=0.9)
        ax.set_xlabel("Frame Number")
        ax.set_ylabel("Translation Error (m)")
        ax.set_title("Frame-wise Translation Error")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(framewise_dir / f"mbloc_translation_error_vs_frame{aug_tag}.png")
        plt.close(fig)

        # Rotation error vs frame
        fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
        ax.plot(frame_idx, error_q_arr, color="blue", marker="o", markersize=2.0, linewidth=1.0, alpha=0.9)
        ax.set_xlabel("Frame Number")
        ax.set_ylabel("Rotation Error (degree)")
        ax.set_title("Frame-wise Rotation Error")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(framewise_dir / f"mbloc_rotation_error_vs_frame{aug_tag}.png")
        plt.close(fig)

        # Pose variance vs frame
        fig, ax = plt.subplots(figsize=(16, 8), dpi=150)
        ax.plot(frame_idx, pose_var_arr, color="deepskyblue", marker="*", markersize=4.0, linewidth=1.0, alpha=0.9)
        ax.set_xlabel("Frame Number")
        ax.set_ylabel("Pose Variance (m^2)")
        ax.set_title("Frame-wise Pose Variance")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(framewise_dir / f"mbloc_pose_variance_vs_frame{aug_tag}.png")
        plt.close(fig)

        # Combined translation error + pose variance (dual y-axis)
        fig, ax1 = plt.subplots(figsize=(12, 7), dpi=150)
        ax2 = ax1.twinx()

        err_line = ax1.plot(
            frame_idx, error_t_arr,
            color="purple", linewidth=0.8, alpha=1.0,
            label="Position Error"
        )
        var_line = ax2.plot(
            frame_idx, pose_var_arr,
            color="#33c7db", linewidth=0.8, alpha=1.0,
            label="Position Variance"
        )

        ax1.set_xlabel("Frame Number")
        ax1.set_ylabel("Position Error (m)", color="purple")
        ax2.set_ylabel("Position Variance (m$^2$)", color="#1ba9c0")
        ax1.tick_params(axis="y", labelcolor="purple")
        ax2.tick_params(axis="y", labelcolor="#1ba9c0")
        ax1.grid(True, alpha=0.2)

        # Fixed axes for side-by-side comparison with reference plots
        ax1.set_ylim(0, combined_error_ylim)
        ax2.set_ylim(0, combined_variance_ylim)
        x_max = combined_xlim_max if combined_xlim_max is not None else max(len(frame_idx) - 1, 1)
        ax1.set_xlim(0, x_max)

        # Fixed major tick spacing for comparable plots.
        ax1.set_yticks(np.arange(0, 601, 100))
        ax2.set_yticks(np.arange(0, 400001, 100000))
        x_tick_step = 5000
        ax1.set_xticks(np.arange(0, x_max + 1, x_tick_step))
        ax1.minorticks_off()
        ax2.minorticks_off()
        pin_axes_origin(ax1, ax2)

        lines = err_line + var_line
        labels = [line.get_label() for line in lines]
        ax1.legend(lines, labels, loc="upper left")

        fig.tight_layout()
        fig.savefig(framewise_dir / f"mbloc_position_error_variance_combined{aug_tag}.png")
        plt.close(fig)

    print(f"Frame-wise plots saved to: {framewise_dir}")

    return {
        'mean_te': np.mean(error_t_arr),
        'mean_te_xy': np.mean(error_t_xy_arr),
        'mean_re': np.mean(error_q_arr),
        'median_te': np.median(error_t_arr),
        'median_te_xy': np.median(error_t_xy_arr),
        'median_re': np.median(error_q_arr),
        'mean_l1': np.mean(l1_arr),
    }


def main():
    parser = argparse.ArgumentParser(description="Test MB-Loc on NCLT with parallel RANSAC")
    parser.add_argument("--config", required=True, help="Path to config file")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument("--ransac_threshold", type=float, default=1.4,
                        help="RANSAC inlier threshold (default: 1.4)")

    # Parallel processing options
    parser.add_argument("--num_workers", type=int, default=8,
                        help="Number of parallel workers for RANSAC (default: 8)")
    parser.add_argument("--batch_chunk_size", type=int, default=16,
                        help="Number of samples to batch before parallel RANSAC (default: 16)")

    # Augmentation option
    parser.add_argument("--use_augmentation", action="store_true",
                        help="Apply data augmentation to validation set during testing")

    # RANSAC tuning options
    parser.add_argument("--max_points", type=int, default=5000,
                        help="Maximum points for RANSAC subsampling (default: 20000)")
    parser.add_argument("--max_iter", type=int, default=10000,
                        help="Maximum RANSAC iterations (default: 10000)")
    parser.add_argument("--confidence", type=float, default=0.95,
                        help="RANSAC confidence threshold (default: 0.95)")

    # Combined framewise plot axis limits (for comparison with reference figures)
    parser.add_argument("--combined_error_ylim", type=float, default=680.0,
                        help="Upper limit for Position Error y-axis on combined plot (default: 680, headroom above 600)")
    parser.add_argument("--combined_variance_ylim", type=float, default=460000.0,
                        help="Upper limit for Position Variance y-axis on combined plot (default: 460000, headroom above 400000)")
    parser.add_argument("--combined_xlim_max", type=float, default=None,
                        help="Upper frame index for x-axis on combined plot (default: auto from data)")

    args = parser.parse_args()

    # Load config
    config_path = args.config
    if not os.path.isabs(config_path):
        config_files_path = os.path.join(parent_dir, "config_files", config_path)
        if os.path.exists(config_files_path):
            config_path = config_files_path
        elif os.path.exists(os.path.join(parent_dir, config_path)):
            config_path = os.path.join(parent_dir, config_path)

    with open(config_path, 'r') as f:
        config = json.load(f)

    print(f"Config: {config_path}")
    print(f"Checkpoint: {args.checkpoint}")

    test_nclt_parallel(
        config,
        args.checkpoint,
        ransac_threshold=args.ransac_threshold,
        num_workers=args.num_workers,
        batch_chunk_size=args.batch_chunk_size,
        max_points=args.max_points,
        max_iter=args.max_iter,
        confidence=args.confidence,
        use_augmentation=args.use_augmentation,
        combined_error_ylim=args.combined_error_ylim,
        combined_variance_ylim=args.combined_variance_ylim,
        combined_xlim_max=args.combined_xlim_max,
    )


if __name__ == "__main__":
    main()