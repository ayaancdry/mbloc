#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script visualizes an input Oxford point cloud only. Usage: python extras/vis_input_pointcloud_only.py --config config_files/config_oxford.json
"""


import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loaders.dataloader_oxford import OxfordDataset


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


def apply_bounds(points_xyz: np.ndarray, bounds_zyx):
    z_min_b, z_max_b, y_min_b, y_max_b, x_min_b, x_max_b = bounds_zyx
    mask = (
        (points_xyz[:, 0] >= x_min_b) & (points_xyz[:, 0] <= x_max_b) &
        (points_xyz[:, 1] >= y_min_b) & (points_xyz[:, 1] <= y_max_b) &
        (points_xyz[:, 2] >= z_min_b) & (points_xyz[:, 2] <= z_max_b)
    )
    return points_xyz[mask]


def resolve_index(sample_index: int, dataset_len: int) -> int:
    if dataset_len <= 0:
        raise RuntimeError("Dataset is empty.")
    if sample_index == -1:
        return dataset_len // 2  # middle
    if sample_index < 0 or sample_index >= dataset_len:
        raise IndexError(f"sample_index={sample_index} out of range [0, {dataset_len - 1}]")
    return sample_index


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", type=str, default="config_files/config_oxford.json")
    ap.add_argument("--split", type=str, choices=["train", "val"], default="val")
    ap.add_argument(
        "--sample_index",
        type=int,
        default=-1,
        help="Index to visualize. Use -1 for middle scan."
    )
    ap.add_argument(
        "--use_bounds",
        action=argparse.BooleanOptionalAction,
        default=False,
        help="Whether to apply config bounds_zyx filtering before plotting."
    )
    ap.add_argument("--output_dir", type=str, default="visualisationcloud")
    args = ap.parse_args()

    cfg = load_config(args.config)
    dataset = make_dataset(cfg, args.split)
    idx = resolve_index(args.sample_index, len(dataset))
    sample = dataset[idx]

    scan_path = sample["scan_path"]
    points = np.load(scan_path).astype(np.float32)  # full input cloud
    points[:, 2] *= -1.0  # Oxford convention used in your pipeline

    if args.use_bounds:
        points_plot = apply_bounds(points, cfg["data"]["bounds_zyx"])
    else:
        points_plot = points

    num_planes = cfg["data"]["num_planes"]
    grid_size = cfg["data"]["grid_size"]
    suffix = f"{num_planes}_{grid_size}"
    bounds_tag = "bounds" if args.use_bounds else "nobounds"

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"input_pointcloud_{bounds_tag}_{suffix}.png"

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")
    ax.scatter(points_plot[:, 0], points_plot[:, 1], points_plot[:, 2], s=1, c="steelblue", alpha=0.5)
    ax.set_title(
        f"Input Point Cloud ({args.split} idx={idx}, use_bounds={args.use_bounds})\n"
        f"points shown: {len(points_plot)} / {len(points)}"
    )
    ax.set_xlabel("X")
    ax.set_ylabel("Y")
    ax.set_zlabel("Z")
    fig.savefig(out_path, dpi=220, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved: {out_path.resolve()}")
    print(f"Dataset size: {len(dataset)} | selected index: {idx}")


if __name__ == "__main__":
    main()