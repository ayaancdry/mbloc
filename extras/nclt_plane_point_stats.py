#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script reports NCLT plane occupancy and point statistics. Usage: python extras/nclt_plane_point_stats.py --config config_files/config_nclt.json
"""


from __future__ import annotations

import argparse
import json
import os
import sys
from typing import Tuple

import numpy as np

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from data_loaders.dataloader_nclt import NCLTDataset, PlaneTransform
from data_loaders.planeProjection import encode_planes_with_coordinates


def resolve_config_path(config_arg: str) -> str:
    if os.path.isabs(config_arg):
        return config_arg
    cand = os.path.join(parent_dir, "config_files", config_arg)
    if os.path.exists(cand):
        return cand
    root = os.path.join(parent_dir, config_arg)
    if os.path.exists(root):
        return root
    return config_arg


def count_in_bounds(points_xyz: np.ndarray, bounds_zyx) -> int:
    z_min_b, z_max_b, y_min_b, y_max_b, x_min_b, x_max_b = bounds_zyx
    m = (
        (points_xyz[:, 0] >= x_min_b)
        & (points_xyz[:, 0] <= x_max_b)
        & (points_xyz[:, 1] >= y_min_b)
        & (points_xyz[:, 1] <= y_max_b)
        & (points_xyz[:, 2] >= z_min_b)
        & (points_xyz[:, 2] <= z_max_b)
    )
    return int(m.sum())


def one_sample_counts(
    scan_path: str,
    rot: np.ndarray,
    raw_translation: np.ndarray,
    bounds_zyx,
    num_planes: int,
    grid_size: int,
    augmentor,
) -> Tuple[int, int, int]:
    points = np.fromfile(scan_path, dtype=np.float32).reshape(-1, 4)[:, :3]
    n_raw = int(points.shape[0])

    aug_rot = rot.copy()
    aug_trans = raw_translation.copy()
    if augmentor is not None:
        points, aug_rot_matrix, aug_translation = augmentor.doAugmentation(points.copy())
        aug_rot = rot @ aug_rot_matrix.T
        aug_trans = raw_translation - aug_rot @ aug_translation

    n_bounds = count_in_bounds(points, bounds_zyx)

    _, _, _, valid_mask, _ = encode_planes_with_coordinates(
        scan_path,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
        rot_matrix=aug_rot,
        translation=aug_trans,
        device="cpu",
        points_xyz=points,
    )
    n_proj = int(valid_mask.sum().item())
    return n_raw, n_bounds, n_proj


def build_dataset(config: dict, split: str, use_augmentation: bool, augment_val: bool):
    data = config["data"]
    if split == "train":
        seq_ids = data["train_sequences"]
        train, valid = True, False
        aug_flag = use_augmentation
    else:
        seq_ids = data["val_sequences"]
        train, valid = False, True
        aug_flag = use_augmentation and augment_val

    plane_transform = None
    if aug_flag:
        plane_transform = PlaneTransform(
            rotation_range=0.0,
            translation_range=0.0,
            noise_std=0.01,
            flip_prob=0.5,
        )

    return NCLTDataset(
        nclt_root=data["nclt_root"],
        sequence_ids=seq_ids,
        train=train,
        valid=valid,
        augmentation=plane_transform,
        bounds_zyx=data["bounds_zyx"],
        num_planes=int(data["num_planes"]),
        grid_size=int(data["grid_size"]),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", required=True)
    parser.add_argument("--split", choices=("train", "val"), default="train")
    parser.add_argument("--use_augmentation", type=int, choices=(0, 1), default=None)
    parser.add_argument(
        "--augment_val",
        action="store_true",
        help="With --split val, enable 3D augmentor when training aug is on",
    )
    parser.add_argument("--num_samples", type=int, default=500)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    config_path = resolve_config_path(args.config)
    with open(config_path, "r") as f:
        config = json.load(f)

    use_aug = bool(config["training"]["use_augmentation"])
    if args.use_augmentation is not None:
        use_aug = bool(args.use_augmentation)

    ds = build_dataset(config, args.split, use_aug, args.augment_val)
    n_total = len(ds)
    if n_total == 0:
        print("Dataset is empty.")
        return

    bounds_zyx = config["data"]["bounds_zyx"]
    num_planes = int(config["data"]["num_planes"])
    grid_size = int(config["data"]["grid_size"])

    if args.num_samples < 0:
        indices = np.arange(n_total)
    else:
        rng = np.random.default_rng(args.seed)
        k = min(args.num_samples, n_total)
        indices = rng.choice(n_total, size=k, replace=False)

    sums = np.zeros(3, dtype=np.float64)
    for idx in indices:
        i = int(idx)
        a, b, c = one_sample_counts(
            ds.pcs[i],
            ds.rots[i],
            ds.raw_translations[i],
            bounds_zyx,
            num_planes,
            grid_size,
            ds.augmentor,
        )
        sums += (a, b, c)

    n = len(indices)
    mean_raw, mean_bounds, mean_proj = (sums / n).tolist()
    pct_bounds = 100.0 * (mean_bounds - mean_proj) / mean_bounds if mean_bounds > 0 else float("nan")
    pct_raw = 100.0 * (mean_raw - mean_proj) / mean_raw if mean_raw > 0 else float("nan")

    print("NCLT plane / point statistics")
    print("-" * 50)
    print(f"config: {config_path}")
    print(f"split: {args.split}  |  use_augmentation: {use_aug}  |  val aug: {args.augment_val}")
    print(f"num_planes: {num_planes}  grid_size: {grid_size}")
    print(f"scans: {n} / {n_total}")
    print("-" * 50)
    print(f"mean Velodyne points (full .bin):   {mean_raw:.1f}")
    print(f"mean in-bounds after aug:           {mean_bounds:.1f}")
    print(f"mean projected cells (valid_mask):  {mean_proj:.1f}")
    print("-" * 50)
    print(f"percent loss vs in-bounds:          {pct_bounds:.2f}%")
    print(f"percent loss vs raw scan:           {pct_raw:.2f}%")


if __name__ == "__main__":
    main()