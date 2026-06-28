#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script animates projected points on planes for Oxford data. Usage: python extras/vis_projection_animation_points.py --config config_files/config_oxford.json
"""


import json
import argparse
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation, FFMpegWriter, PillowWriter

import sys
ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from data_loaders.dataloader_oxford import OxfordDataset


def load_config(path):
    with open(path, "r") as f:
        return json.load(f)


def make_dataset(cfg, split):
    seqs = cfg["data"]["val_sequences"] if split == "val" else cfg["data"]["train_sequences"]
    return OxfordDataset(
        oxford_root=cfg["data"]["oxford_root"],
        sequence_ids=seqs,
        train=(split == "train"),
        valid=(split != "train"),
        augmentation=None,
        bounds_zyx=cfg["data"]["bounds_zyx"],
        num_planes=cfg["data"]["num_planes"],
        grid_size=cfg["data"]["grid_size"],
        mode="scr",
    )


def filter_and_plane_index(points_xyz, bounds_zyx, num_planes):
    if bounds_zyx is None:
        pts = points_xyz
    else:
        zmin_b, zmax_b, ymin_b, ymax_b, xmin_b, xmax_b = bounds_zyx
        m = (
            (points_xyz[:, 0] >= xmin_b) & (points_xyz[:, 0] <= xmax_b) &
            (points_xyz[:, 1] >= ymin_b) & (points_xyz[:, 1] <= ymax_b) &
            (points_xyz[:, 2] >= zmin_b) & (points_xyz[:, 2] <= zmax_b)
        )
        pts = points_xyz[m]
    if len(pts) == 0:
        return pts, np.zeros((0,), dtype=np.int64)

    zmin = pts[:, 2].min()
    zmax = pts[:, 2].max()
    z_slice = (zmax - zmin) / max(1, num_planes)
    idx = np.floor((zmax - pts[:, 2]) / (z_slice + 1e-8)).astype(np.int64)
    idx = np.clip(idx, 0, num_planes - 1)
    return pts, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config_files/config_oxford.json")
    ap.add_argument("--split", choices=["train", "val"], default="val")
    ap.add_argument("--sample_index", type=int, default=0)
    ap.add_argument(
        "--use_bounds",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Apply config bounds_zyx before projection animation",
    )
    ap.add_argument("--output_dir", default="vis_animation")
    ap.add_argument("--format", choices=["mp4", "gif"], default="mp4")
    ap.add_argument("--fps", type=int, default=3)
    args = ap.parse_args()

    cfg = load_config(args.config)
    ds = make_dataset(cfg, args.split)
    sample = ds[args.sample_index]

    points = np.load(sample["scan_path"]).astype(np.float32)
    points[:, 2] *= -1.0

    num_planes = cfg["data"]["num_planes"]
    grid_size = cfg["data"]["grid_size"]
    bounds_zyx = cfg["data"]["bounds_zyx"]
    bounds_tag = "bound" if args.use_bounds else "nobound"
    suffix = f"{num_planes}_{grid_size}_{bounds_tag}"

    projection_bounds = bounds_zyx if args.use_bounds else None
    pts, pidx = filter_and_plane_index(points, projection_bounds, num_planes)

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"projection_points_order_{suffix}.{args.format}"

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot(111, projection="3d")

    def update(frame):
        ax.clear()
        # all filtered points in gray
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=1, c="lightgray", alpha=0.25)
        # cumulative projected points in red
        sel = pidx <= frame
        if np.any(sel):
            ax.scatter(pts[sel, 0], pts[sel, 1], pts[sel, 2], s=2, c="red", alpha=0.85)

        ax.set_title(f"Projection order: plane 0 -> {frame} (use_bounds={args.use_bounds})")
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    anim = FuncAnimation(fig, update, frames=num_planes, interval=1000 // max(1, args.fps), repeat=False)

    if args.format == "mp4":
        try:
            anim.save(out_path, writer=FFMpegWriter(fps=args.fps))
        except Exception:
            # fallback if ffmpeg is missing
            gif_path = out_dir / f"projection_points_order_{suffix}.gif"
            anim.save(gif_path, writer=PillowWriter(fps=args.fps))
            out_path = gif_path
    else:
        anim.save(out_path, writer=PillowWriter(fps=args.fps))

    plt.close(fig)
    print(f"Saved animation: {out_path.resolve()}")


if __name__ == "__main__":
    main()