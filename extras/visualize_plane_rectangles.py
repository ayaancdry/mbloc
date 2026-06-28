#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script visualizes plane rectangles over a point cloud. Usage: python extras/visualize_plane_rectangles.py --config config_files/config_nclt.json --bin_file PATH/scan.bin
"""


import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation
from mpl_toolkits.mplot3d.art3d import Poly3DCollection

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)
if current_dir not in sys.path:
    sys.path.insert(0, current_dir)

from viz_config import (
    load_config,
    get_plane_projection_params,
    params_suffix,
    default_visualisation_output_dir,
)


def add_rectangle(ax, x_min, x_max, y_min, y_max, z, color="cyan", alpha=0.12, lw=1.0):
    verts = [[
        (x_min, y_min, z),
        (x_max, y_min, z),
        (x_max, y_max, z),
        (x_min, y_max, z)
    ]]
    poly = Poly3DCollection(verts, alpha=alpha, facecolor=color, edgecolor=color, linewidths=lw)
    ax.add_collection3d(poly)


def apply_bounds(points_xyz, bounds_zyx):
    z_min_b, z_max_b, y_min_b, y_max_b, x_min_b, x_max_b = bounds_zyx
    m = (
        (points_xyz[:, 0] >= x_min_b) & (points_xyz[:, 0] <= x_max_b) &
        (points_xyz[:, 1] >= y_min_b) & (points_xyz[:, 1] <= y_max_b) &
        (points_xyz[:, 2] >= z_min_b) & (points_xyz[:, 2] <= z_max_b)
    )
    return points_xyz[m]


def main():
    parser = argparse.ArgumentParser("Visualize plane rectangles/slabs over point cloud")
    parser.add_argument("--config", type=str, default="config_files/config_nclt.json")
    parser.add_argument("--bin_file", type=str, required=True)
    parser.add_argument("--mode", choices=["static", "animate"], default="animate")
    parser.add_argument("--interval_ms", type=int, default=700)
    parser.add_argument("--sample_points", type=int, default=80000)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Override output directory (default: outputs/visualisation/visualize_plane_rectangles)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save figure/animation under output_dir with name *_<numplanes>_<grid_size>.png|.gif",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    num_planes, grid_size, bounds_zyx = get_plane_projection_params(cfg)
    suffix = params_suffix(num_planes, grid_size)
    out_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else str(default_visualisation_output_dir("visualize_plane_rectangles"))
    )

    pts = np.fromfile(args.bin_file, dtype=np.float32).reshape(-1, 4)[:, :3]
    pts = apply_bounds(pts, bounds_zyx)
    if pts.shape[0] == 0:
        raise RuntimeError("No points after bounds filtering.")

    if pts.shape[0] > args.sample_points:
        idx = np.random.choice(pts.shape[0], args.sample_points, replace=False)
        pts = pts[idx]

    x_min, x_max = pts[:, 0].min(), pts[:, 0].max()
    y_min, y_max = pts[:, 1].min(), pts[:, 1].max()
    z_min, z_max = pts[:, 2].min(), pts[:, 2].max()

    z_slice_width = (z_max - z_min) / max(num_planes, 1)
    plane_idx = ((z_max - pts[:, 2]) / (z_slice_width + 1e-8)).astype(np.int64)
    plane_idx = np.clip(plane_idx, 0, num_planes - 1)

    fig = plt.figure(figsize=(11, 8))
    ax = fig.add_subplot(111, projection="3d")

    def set_limits():
        ax.set_xlim(x_min, x_max)
        ax.set_ylim(y_min, y_max)
        ax.set_zlim(z_min, z_max)
        ax.set_xlabel("X")
        ax.set_ylabel("Y")
        ax.set_zlabel("Z")

    if args.mode == "static":
        # all points faint
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.6, c="gray", alpha=0.12)

        # color by plane index
        cmap = plt.get_cmap("tab20")
        colors = np.array([cmap(i % 20)[:3] for i in plane_idx])
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=2.0, c=colors, alpha=0.9)

        # draw all slice boundary rectangles (num_planes+1 boundaries)
        for b in range(num_planes + 1):
            z_b = z_max - b * z_slice_width
            add_rectangle(ax, x_min, x_max, y_min, y_max, z_b, color="cyan", alpha=0.06, lw=0.7)

        ax.set_title(
            f"Plane rectangles over cloud\n"
            f"plane 0=top slice, plane {num_planes-1}=bottom slice"
        )
        set_limits()
        plt.tight_layout()
        if args.save:
            os.makedirs(out_dir, exist_ok=True)
            out_path = os.path.join(out_dir, f"plane_rectangles_static_{suffix}.png")
            plt.savefig(out_path, dpi=150)
            print(f"Saved: {out_path}")
        plt.show()
        return

    # animate mode: show one slab at a time
    def update(i):
        ax.clear()

        # all points faint background
        ax.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.5, c="gray", alpha=0.08)

        # current slice points highlighted
        m = plane_idx == i
        if np.any(m):
            ax.scatter(pts[m, 0], pts[m, 1], pts[m, 2], s=3.0, c="red", alpha=0.95)

        # current slab boundaries
        z_top = z_max - i * z_slice_width
        z_bottom = z_max - (i + 1) * z_slice_width
        add_rectangle(ax, x_min, x_max, y_min, y_max, z_top, color="deepskyblue", alpha=0.15, lw=1.4)
        add_rectangle(ax, x_min, x_max, y_min, y_max, z_bottom, color="deepskyblue", alpha=0.15, lw=1.4)

        # optional: all boundaries faint
        for b in range(num_planes + 1):
            z_b = z_max - b * z_slice_width
            add_rectangle(ax, x_min, x_max, y_min, y_max, z_b, color="cyan", alpha=0.03, lw=0.5)

        ax.set_title(
            f"Slice {i}/{num_planes-1}  (top->bottom)\n"
            f"z in ({z_bottom:.3f}, {z_top:.3f}]"
        )
        set_limits()

    ani = FuncAnimation(fig, update, frames=num_planes, interval=args.interval_ms, repeat=True)
    plt.tight_layout()
    if args.save:
        os.makedirs(out_dir, exist_ok=True)
        gif_path = os.path.join(out_dir, f"plane_rectangles_animate_{suffix}.gif")
        ani.save(gif_path, writer="pillow", fps=max(1, int(1000 / max(args.interval_ms, 1))))
        print(f"Saved: {gif_path}")
    plt.show()


if __name__ == "__main__":
    main()