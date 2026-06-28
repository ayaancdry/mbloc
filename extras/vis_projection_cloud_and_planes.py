#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script visualizes a point cloud and its plane projections. Usage: python extras/vis_projection_cloud_and_planes.py --config config_files/config_oxford.json
"""


import json
import argparse
from pathlib import Path
import math

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

# project imports
import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loaders.dataloader_oxford import OxfordDataset
from data_loaders.planeProjection import encode_planes_with_coordinates


def load_config(config_path: str):
    with open(config_path, "r") as f:
        return json.load(f)


def make_dataset(cfg, split: str):
    data_cfg = cfg["data"]
    seqs = data_cfg["val_sequences"] if split == "val" else data_cfg["train_sequences"]
    return OxfordDataset(
        oxford_root=data_cfg["oxford_root"],
        sequence_ids=seqs,
        train=(split == "train"),
        valid=(split != "train"),
        augmentation=None,
        bounds_zyx=data_cfg["bounds_zyx"],
        num_planes=data_cfg["num_planes"],
        grid_size=data_cfg["grid_size"],
        mode="scr",
    )


def filter_points_with_bounds(points_xyz: np.ndarray, bounds_zyx):
    z_min_b, z_max_b, y_min_b, y_max_b, x_min_b, x_max_b = bounds_zyx
    mask = (
        (points_xyz[:, 0] >= x_min_b) & (points_xyz[:, 0] <= x_max_b) &
        (points_xyz[:, 1] >= y_min_b) & (points_xyz[:, 1] <= y_max_b) &
        (points_xyz[:, 2] >= z_min_b) & (points_xyz[:, 2] <= z_max_b)
    )
    return points_xyz[mask]


def compute_plane_point_counts(filtered_points: np.ndarray, num_planes: int):
    """
    Match plane assignment logic used in encode_planes_with_coordinates:
    plane_idx = floor((z_max - z) / z_slice_width), clamped to [0, num_planes-1]
    """
    counts = np.zeros(num_planes, dtype=np.int64)
    if filtered_points.shape[0] == 0:
        return counts

    z_vals = filtered_points[:, 2]
    z_min = float(np.min(z_vals))
    z_max = float(np.max(z_vals))
    z_slice_width = (z_max - z_min) / max(1, num_planes)

    plane_idx = np.floor((z_max - z_vals) / (z_slice_width + 1e-8)).astype(np.int64)
    plane_idx = np.clip(plane_idx, 0, num_planes - 1)

    for i in range(num_planes):
        counts[i] = np.sum(plane_idx == i)
    return counts


def resolve_index(sample_index: int, dataset_len: int) -> int:
    if dataset_len <= 0:
        raise RuntimeError("Dataset is empty.")
    if sample_index == -1:
        return dataset_len // 2
    if sample_index < 0 or sample_index >= dataset_len:
        raise IndexError(f"sample_index={sample_index} out of range [0, {dataset_len - 1}]")
    return sample_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config_files/config_oxford.json")
    ap.add_argument("--split", type=str, choices=["train", "val"], default="val")
    ap.add_argument("--sample_index", type=int, default=-1, help="Use -1 for middle scan")
    ap.add_argument(
        "--use_bounds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply config bounds_zyx before projection",
    )
    ap.add_argument("--output_dir", type=str, default="visualisationcloud")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dataset = make_dataset(cfg, args.split)
    idx = resolve_index(args.sample_index, len(dataset))
    sample = dataset[idx]

    scan_path = sample["scan_path"]
    points = np.load(scan_path).astype(np.float32)  # (N,3)
    points[:, 2] *= -1.0  # same as Oxford dataloader

    num_planes = cfg["data"]["num_planes"]
    grid_size = cfg["data"]["grid_size"]
    bounds_zyx = cfg["data"]["bounds_zyx"]
    projection_bounds = bounds_zyx if args.use_bounds else None
    suffix = f"{num_planes}_{grid_size}"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    planes, _, _, valid_mask, _ = encode_planes_with_coordinates(
        bin_file_path=scan_path,
        bounds_zyx=projection_bounds,
        num_planes=num_planes,
        grid_size=grid_size,
        rot_matrix=None,
        translation=None,
        device="cpu",
        points_xyz=points,
    )

    # 3D cloud image
    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points[:, 0], points[:, 1], points[:, 2], s=1, c="steelblue", alpha=0.5)
    ax.set_title(f"Input Point Cloud ({args.split} idx={idx}, use_bounds={args.use_bounds})")
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    fig.savefig(out_dir / f"pointcloud3d_{suffix}.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # Compute projected counts per plane using same plane-index logic
    points_for_projection = filter_points_with_bounds(points, bounds_zyx) if args.use_bounds else points
    plane_counts = compute_plane_point_counts(points_for_projection, num_planes)

    # Single combined subplot image for all planes
    planes_np = planes.numpy()
    mask_np = valid_mask.numpy()

    n_cols = int(math.ceil(math.sqrt(num_planes)))
    n_rows = int(math.ceil(num_planes / n_cols))

    fig2, axes = plt.subplots(n_rows, n_cols, figsize=(4 * n_cols, 4 * n_rows))
    if isinstance(axes, np.ndarray):
        axes_flat = axes.flatten()
    else:
        axes_flat = [axes]

    for i in range(num_planes):
        ax_i = axes_flat[i]
        vis = np.where(mask_np[i] > 0, planes_np[i], np.nan)
        im = ax_i.imshow(vis, cmap="viridis", origin="lower")
        ax_i.set_title(f"Plane {i} | projected pts: {int(plane_counts[i])}")
        ax_i.set_xlabel("grid x")
        ax_i.set_ylabel("grid y")
        fig2.colorbar(im, ax=ax_i, fraction=0.046, pad=0.04)

    # Hide any extra unused subplot axes
    for j in range(num_planes, len(axes_flat)):
        axes_flat[j].axis("off")

    fig2.suptitle(f"All projected planes ({num_planes}) @ resolution {grid_size}", fontsize=14)
    fig2.tight_layout(rect=[0, 0, 1, 0.97])
    fig2.savefig(out_dir / f"planes2d_all_{suffix}.png", dpi=220, bbox_inches="tight")
    plt.close(fig2)

    print(f"Saved outputs to: {out_dir.resolve()}")


if __name__ == "__main__":
    main()