#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This is the test script for MB-Loc on the Oxford RobotCar dataset. Usage: python src/test_oxford.py --config config_files/config_oxford.json --checkpoint outputs_oxford/mbloc_best_model.pth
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
import transforms3d.quaternions as txq
from concurrent.futures import ProcessPoolExecutor

# Add parent directory to path
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.model import create_mbloc_model
from src.loss import SceneCoordinateLoss
from data_loaders.dataloader_oxford import create_oxford_dataloaders

# Fallbacks when config omits keys under `testing` and CLI does not set a value.
# `num_workers` is taken from config `training.num_workers` when not in `testing`.
_DEFAULT_TESTING = {
    "ransac_threshold": 1.4,
    "batch_size": 1,
    "batch_chunk_size": 16,
    "max_points": 5000,
    "max_iter": 10000,
    "confidence": 0.95,
}


def qexp(q):
    """Exponential map: log quaternion (3,) -> unit quaternion (4,)."""
    n = np.linalg.norm(q)
    q = np.hstack((np.cos(n), np.sinc(n / np.pi) * q))
    return q


def val_translation(pred_p, gt_p):
    """Translation error (m)."""
    if isinstance(pred_p, np.ndarray):
        predicted = pred_p
        groundtruth = gt_p
    else:
        predicted = pred_p.cpu().numpy()
        groundtruth = gt_p.cpu().numpy()
    return np.linalg.norm(groundtruth - predicted)


def val_rotation(pred_q, gt_q):
    """Rotation error (degrees)."""
    if isinstance(pred_q, np.ndarray):
        predicted = pred_q
        groundtruth = gt_q
    else:
        predicted = pred_q.cpu().numpy()
        groundtruth = gt_q.cpu().numpy()
    d = np.abs(np.dot(groundtruth, predicted))
    d = np.minimum(1.0, np.maximum(-1.0, d))
    return 2 * np.arccos(d) * 180 / np.pi


def estimate_pose_ransac_single(
    source_pts, target_pts, threshold=1.4, max_points=30000, max_iter=10000, confidence=0.95
):
    """
    RANSAC 6DOF pose from point correspondences (numpy), matching the optimized NCLT path.
    source_pts: lidar frame, target_pts: predicted world (same convention as training).
    """
    source_pc = source_pts.reshape(-1, 3)
    target_pc = target_pts.reshape(-1, 3)
    num_points = source_pc.shape[0]

    pred_t = np.zeros(3)
    pred_q = np.array([1.0, 0.0, 0.0, 0.0])

    if num_points < 10:
        return pred_t, pred_q

    if num_points > max_points:
        indices = np.random.choice(num_points, max_points, replace=False)
        source_pc = source_pc[indices]
        target_pc = target_pc[indices]
        num_points = max_points

    def svd_rigid_transform(src, dst):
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
                inlier_ratio = inliers / n
                if inlier_ratio > 0:
                    k = log1p / np.log(1 - inlier_ratio**3 + 1e-10)
                    if i >= k:
                        break

        residuals = np.sum((src @ best_R.T + best_t - dst) ** 2, axis=1)
        inlier_mask = residuals < thresh_sq
        if inlier_mask.sum() >= 3:
            best_R, best_t = svd_rigid_transform(src[inlier_mask], dst[inlier_mask])

        pred_t = best_t
        pred_q = txq.mat2quat(best_R)
        return pred_t, pred_q

    return ransac_numpy(source_pc, target_pc, threshold, max_iter, confidence)


def ransac_worker(args):
    """Module-level worker for ProcessPoolExecutor."""
    lidar_pts, pred_world_pts, threshold, max_points, max_iter, confidence = args
    return estimate_pose_ransac_single(
        lidar_pts, pred_world_pts, threshold, max_points, max_iter, confidence
    )


def merge_testing_config(config):
    """Merge defaults, optional config['testing'], and training.num_workers for RANSAC pool size."""
    merged = dict(_DEFAULT_TESTING)
    extra = config.get("testing")
    explicit = set()
    if isinstance(extra, dict):
        explicit = {k for k, v in extra.items() if v is not None}
        merged.update({k: v for k, v in extra.items() if v is not None})
    if "num_workers" not in explicit:
        tw = config.get("training", {}).get("num_workers")
        if tw is not None:
            merged["num_workers"] = tw
        else:
            merged["num_workers"] = 8
    return merged


def test_parallel(
    config,
    checkpoint_path,
    ransac_threshold=1.4,
    batch_size=1,
    num_workers=8,
    batch_chunk_size=16,
    max_points=5000,
    max_iter=10000,
    confidence=0.95,
    use_augmentation=False,
):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")
    print(f"Augmentation: {'ON' if use_augmentation else 'OFF'}")
    print(f"DataLoader batch size: {batch_size}")
    print(f"Parallel RANSAC: {num_workers} workers, batch chunk size {batch_chunk_size}")
    print(f"RANSAC params: max_points={max_points}, max_iter={max_iter}, confidence={confidence}")

    data_cfg = config["data"]
    train_cfg = config["training"]

    model = create_mbloc_model(config["model"]).to(device)
    checkpoint = torch.load(checkpoint_path, map_location=device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()
    print(f"Loaded checkpoint from epoch {checkpoint['epoch']}")

    criterion = SceneCoordinateLoss().to(device)

    _, val_loader = create_oxford_dataloaders(
        oxford_root=data_cfg["oxford_root"],
        train_sequences=data_cfg["train_sequences"],
        val_sequences=data_cfg["val_sequences"],
        batch_size=batch_size,
        num_workers=train_cfg["num_workers"],
        use_augmentation=use_augmentation,
        augment_val=use_augmentation,
        num_planes=data_cfg["num_planes"],
        grid_size=data_cfg["grid_size"],
        mode="scr",
    )

    print(f"Validation samples: {len(val_loader.dataset)}")
    print(f"RANSAC threshold: {ransac_threshold}")

    oxford_root = data_cfg["oxford_root"]
    pose_stats_file = os.path.join(oxford_root, "Oxford_pose_stats.txt")
    if os.path.exists(pose_stats_file):
        print(f"Found pose stats at {pose_stats_file}")
    else:
        print(f"Warning: pose stats not found at {pose_stats_file} (required for training; eval uses batch poses)")

    error_t_list = []
    error_t_xy_list = []
    error_q_list = []
    l1_loss_list = []

    time_results_network = []
    time_results_ransac = []

    ransac_batch = []
    gt_poses_batch = []
    l1_losses_batch = []

    def process_ransac_batch():
        nonlocal ransac_batch, gt_poses_batch, l1_losses_batch

        if not ransac_batch:
            return

        start_ransac = time.time()
        with ProcessPoolExecutor(max_workers=num_workers) as executor:
            results = list(executor.map(ransac_worker, ransac_batch))
        end_ransac = time.time()

        time_per_sample = (end_ransac - start_ransac) / len(ransac_batch)
        for _ in range(len(ransac_batch)):
            time_results_ransac.append(time_per_sample)

        for (pred_t, pred_q), gt_pose, l1_val in zip(results, gt_poses_batch, l1_losses_batch):
            # Same mean-centered frame as plane encoding (see dataloader_oxford.OxfordDataset)
            gt_t = gt_pose[:3]
            gt_q = qexp(gt_pose[3:])

            error_t = val_translation(pred_t, gt_t)
            error_t_xy = val_translation(pred_t[:2], gt_t[:2])
            error_q = val_rotation(pred_q, gt_q)

            error_t_list.append(error_t)
            error_t_xy_list.append(error_t_xy)
            error_q_list.append(error_q)
            l1_loss_list.append(l1_val)

        ransac_batch = []
        gt_poses_batch = []
        l1_losses_batch = []

    with torch.no_grad():
        pbar = tqdm(val_loader, desc="Testing (Parallel RANSAC)")

        for batch in pbar:
            planes = batch["planes"].to(device)
            delta_coords_gt = batch["delta_coords"].to(device)
            lidar_coords = batch["lidar_coords"]
            valid_mask = batch["valid_mask"]
            gt_pose_batch = batch["poses"].numpy()

            start_net = time.time()
            pred_delta = model(planes)
            torch.cuda.synchronize() if device.type == "cuda" else None
            end_net = time.time()
            time_results_network.append(end_net - start_net)

            l1_loss = criterion(pred_delta, delta_coords_gt, valid_mask.to(device))

            B, C, H, W = pred_delta.shape
            num_planes = C // 3
            pred_delta_reshaped = pred_delta.view(B, num_planes, 3, H, W).cpu()

            pred_world = lidar_coords + pred_delta_reshaped
            for b in range(B):
                mask = valid_mask[b].bool()
                lidar_flat = lidar_coords[b].permute(0, 2, 3, 1)
                lidar_pts = lidar_flat[mask].numpy()
                pred_flat = pred_world[b].permute(0, 2, 3, 1)
                pred_world_pts = pred_flat[mask].numpy()

                ransac_batch.append(
                    (lidar_pts, pred_world_pts, ransac_threshold, max_points, max_iter, confidence)
                )
                gt_poses_batch.append(gt_pose_batch[b])
                l1_losses_batch.append(l1_loss.item())

            if len(ransac_batch) >= batch_chunk_size:
                process_ransac_batch()

                if error_t_list:
                    pbar.set_postfix(
                        {
                            "TE": f"{error_t_list[-1]:.2f}m",
                            "RE": f"{error_q_list[-1]:.2f}°",
                            "L1": f"{l1_losses_batch[-1] if l1_losses_batch else l1_loss_list[-1]:.2f}",
                        }
                    )

        process_ransac_batch()

    error_t_arr = np.array(error_t_list)
    error_t_xy_arr = np.array(error_t_xy_list)
    error_q_arr = np.array(error_q_list)
    l1_arr = np.array(l1_loss_list)

    mean_time_network = np.mean(time_results_network)
    mean_time_ransac = np.mean(time_results_ransac)

    print("\n" + "=" * 60)
    print("TEST RESULTS (Oxford RobotCar) - PARALLEL RANSAC (numpy)")
    print("=" * 60)
    print(f"Mean Translation Error (XYZ):   {np.mean(error_t_arr):.4f} m")
    print(f"Mean Translation Error (XY):    {np.mean(error_t_xy_arr):.4f} m")
    print(f"Mean Rotation Error:            {np.mean(error_q_arr):.4f} deg")
    print("-" * 60)
    print(f"Median Translation Error (XYZ): {np.median(error_t_arr):.4f} m")
    print(f"Median Translation Error (XY):  {np.median(error_t_xy_arr):.4f} m")
    print(f"Median Rotation Error:          {np.median(error_q_arr):.4f} deg")
    print("-" * 60)
    print(f"Mean L1 Loss:                   {np.mean(l1_arr):.4f}")
    print(f"Mean Network Time:              {mean_time_network*1000:.2f} ms")
    print(f"Mean RANSAC Time (per sample):  {mean_time_ransac*1000:.2f} ms")
    print(f"DataLoader batch size:          {batch_size}")
    print(f"Parallel workers:               {num_workers}")
    print(f"Batch chunk size:               {batch_chunk_size}")
    print("=" * 60)

    output_dir = Path(checkpoint_path).parent
    aug_tag = "_aug" if use_augmentation else "_noaug"
    results_file = output_dir / f"mbloc_test_results_oxford{aug_tag}.txt"
    with open(results_file, "w") as f:
        f.write("MB-Loc Test Results - Oxford RobotCar (Parallel RANSAC)\n")
        f.write("=" * 60 + "\n")
        f.write(f"Checkpoint: {checkpoint_path}\n")
        f.write(f"RANSAC threshold: {ransac_threshold}\n")
        f.write(f"RANSAC max_points: {max_points}\n")
        f.write(f"RANSAC max_iter: {max_iter}\n")
        f.write(f"RANSAC confidence: {confidence}\n")
        f.write(f"DataLoader batch size: {batch_size}\n")
        f.write(f"Parallel workers: {num_workers}\n")
        f.write(f"Batch chunk size: {batch_chunk_size}\n")
        f.write(f"Samples: {len(error_t_arr)}\n")
        f.write("-" * 60 + "\n")
        f.write(f"Mean Translation Error (XYZ):   {np.mean(error_t_arr):.4f} m\n")
        f.write(f"Mean Translation Error (XY):    {np.mean(error_t_xy_arr):.4f} m\n")
        f.write(f"Mean Rotation Error:            {np.mean(error_q_arr):.4f} deg\n")
        f.write("-" * 60 + "\n")
        f.write(f"Median Translation Error (XYZ): {np.median(error_t_arr):.4f} m\n")
        f.write(f"Median Translation Error (XY):  {np.median(error_t_xy_arr):.4f} m\n")
        f.write(f"Median Rotation Error:          {np.median(error_q_arr):.4f} deg\n")
        f.write("-" * 60 + "\n")
        f.write(f"Mean L1 Loss:                   {np.mean(l1_arr):.4f}\n")
        f.write(f"Mean Network Time:              {mean_time_network*1000:.2f} ms\n")
        f.write(f"Mean RANSAC Time (per sample):  {mean_time_ransac*1000:.2f} ms\n")
    print(f"\nResults saved to: {results_file}")

    np.savetxt(output_dir / f"mbloc_error_t_oxford{aug_tag}.txt", error_t_arr, fmt="%8.7f")
    np.savetxt(output_dir / f"mbloc_error_q_oxford{aug_tag}.txt", error_q_arr, fmt="%8.7f")

    return {
        "mean_te": np.mean(error_t_arr),
        "mean_te_xy": np.mean(error_t_xy_arr),
        "mean_re": np.mean(error_q_arr),
        "median_te": np.median(error_t_arr),
        "median_te_xy": np.median(error_t_xy_arr),
        "median_re": np.median(error_q_arr),
        "mean_l1": np.mean(l1_arr),
    }


def main():
    parser = argparse.ArgumentParser(
        description="Test MB-Loc on Oxford RobotCar with parallel RANSAC"
    )
    parser.add_argument("--config", required=True, help="Path to config JSON")
    parser.add_argument("--checkpoint", required=True, help="Path to model checkpoint")
    parser.add_argument(
        "--ransac_threshold",
        type=float,
        default=None,
        help="RANSAC inlier threshold (default: config testing or built-in default)",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=None,
        help="DataLoader batch size (default: config testing.batch_size or built-in default)",
    )
    parser.add_argument(
        "--num_workers",
        type=int,
        default=None,
        help="Parallel RANSAC workers (default: config training.num_workers or testing)",
    )
    parser.add_argument(
        "--batch_chunk_size",
        type=int,
        default=None,
        help="Samples per parallel RANSAC batch",
    )
    parser.add_argument(
        "--use_augmentation",
        action="store_true",
        help="Apply val augmentation if enabled in pipeline",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=None,
        help="Max points subsampled per RANSAC solve",
    )
    parser.add_argument(
        "--max_iter",
        type=int,
        default=None,
        help="Max RANSAC iterations",
    )
    parser.add_argument(
        "--confidence",
        type=float,
        default=None,
        help="RANSAC confidence",
    )

    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        config_files_path = os.path.join(parent_dir, "config_files", config_path)
        if os.path.exists(config_files_path):
            config_path = config_files_path
        elif os.path.exists(os.path.join(parent_dir, config_path)):
            config_path = os.path.join(parent_dir, config_path)

    with open(config_path, "r") as f:
        config = json.load(f)

    tc = merge_testing_config(config)

    ransac_threshold = args.ransac_threshold if args.ransac_threshold is not None else tc["ransac_threshold"]
    batch_size = args.batch_size if args.batch_size is not None else tc["batch_size"]
    num_workers = args.num_workers if args.num_workers is not None else tc["num_workers"]
    batch_chunk_size = args.batch_chunk_size if args.batch_chunk_size is not None else tc["batch_chunk_size"]
    max_points = args.max_points if args.max_points is not None else tc["max_points"]
    max_iter = args.max_iter if args.max_iter is not None else tc["max_iter"]
    confidence = args.confidence if args.confidence is not None else tc["confidence"]

    print(f"Config: {config_path}")
    print(f"Checkpoint: {args.checkpoint}")

    test_parallel(
        config,
        args.checkpoint,
        ransac_threshold=ransac_threshold,
        batch_size=batch_size,
        num_workers=num_workers,
        batch_chunk_size=batch_chunk_size,
        max_points=max_points,
        max_iter=max_iter,
        confidence=confidence,
        use_augmentation=args.use_augmentation,
    )


if __name__ == "__main__":
    main()
