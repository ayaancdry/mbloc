#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script animates plane slicing and projection for a point cloud. Usage: python extras/animate_plane_projection.py --config config_files/config_nclt.json --bin_file PATH/scan.bin
"""


import os
import sys
import argparse
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.animation import FuncAnimation

# Make repo root importable when running from extras/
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
from data_loaders.planeProjection import encode_planes_with_coordinates


def main():
    parser = argparse.ArgumentParser("Animate point-cloud -> plane slicing/projection")
    parser.add_argument("--config", type=str, default="config_files/config_nclt.json")
    parser.add_argument("--bin_file", type=str, required=True)
    parser.add_argument("--interval_ms", type=int, default=700, help="Frame delay in ms")
    parser.add_argument("--repeat", action="store_true")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Directory for default GIF (default: outputs/visualisation/animate_plane_projection)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Save animation GIF as plane_projection_animation_<numplanes>_<res>.gif under output_dir",
    )
    parser.add_argument(
        "--save_gif",
        type=str,
        default=None,
        help="Explicit GIF output path (overrides --save default path)",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    num_planes, grid_size, bounds_zyx = get_plane_projection_params(cfg)
    suffix = params_suffix(num_planes, grid_size)
    out_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else str(default_visualisation_output_dir("animate_plane_projection"))
    )

    points = np.fromfile(args.bin_file, dtype=np.float32).reshape(-1, 4)[:, :3]

    planes, lidar_coords, world_coords, valid_mask, bounds_info = encode_planes_with_coordinates(
        bin_file_path=args.bin_file,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
        points_xyz=points,
        device="cpu",
    )

    z_min, z_max = bounds_info["z_bounds"]
    z_slice_width = (z_max - z_min) / max(num_planes, 1)

    # Filter with config bounds for clean left-panel view
    z_min_b, z_max_b, y_min_b, y_max_b, x_min_b, x_max_b = bounds_zyx
    in_bounds = (
        (points[:, 0] >= x_min_b) & (points[:, 0] <= x_max_b) &
        (points[:, 1] >= y_min_b) & (points[:, 1] <= y_max_b) &
        (points[:, 2] >= z_min_b) & (points[:, 2] <= z_max_b)
    )
    pts = points[in_bounds]

    # Compute plane index exactly like encoder
    plane_idx = ((z_max - pts[:, 2]) / (z_slice_width + 1e-8)).astype(np.int64)
    plane_idx = np.clip(plane_idx, 0, num_planes - 1)

    # Precompute masks
    slice_masks = [plane_idx == i for i in range(num_planes)]

    valid_np = valid_mask.numpy().astype(bool)
    planes_np = planes.numpy()

    fig = plt.figure(figsize=(13, 6))
    ax_left = fig.add_subplot(1, 2, 1, projection="3d")
    ax_right = fig.add_subplot(1, 2, 2)

    cumulative = np.zeros((grid_size, grid_size), dtype=bool)

    def draw_frame(i):
        nonlocal cumulative
        ax_left.clear()
        ax_right.clear()

        # LEFT: original bounded cloud + current slice highlighted
        ax_left.scatter(pts[:, 0], pts[:, 1], pts[:, 2], s=0.4, alpha=0.08, c="gray")
        m = slice_masks[i]
        if m.any():
            ax_left.scatter(pts[m, 0], pts[m, 1], pts[m, 2], s=2.0, alpha=0.95, c="red")

        z_start = z_max - (i + 1) * z_slice_width
        z_end = z_max - i * z_slice_width
        ax_left.set_title(f"3D cloud: highlighting slice Plane {i}\n(z in ({z_start:.3f}, {z_end:.3f}])")
        ax_left.set_xlabel("X")
        ax_left.set_ylabel("Y")
        ax_left.set_zlabel("Z")

        # RIGHT: current plane raster (depth at valid cells)
        m2 = valid_np[i]
        d = np.where(m2, planes_np[i], np.nan)
        im = ax_right.imshow(d, cmap="viridis")
        ax_right.set_title(f"Projected raster: Plane {i}")
        ax_right.axis("off")
        fig.colorbar(im, ax=ax_right, fraction=0.046, pad=0.04)

        # cumulative occupied pixels up to i
        cumulative = cumulative | m2
        cur = int(m2.sum())
        cum = int(cumulative.sum())
        total = grid_size * grid_size
        ax_right.text(
            0.02, -0.08,
            f"current valid cells: {cur} | cumulative occupied cells: {cum}/{total} ({100.0*cum/total:.2f}%)",
            transform=ax_right.transAxes,
            fontsize=10
        )

    ani = FuncAnimation(
        fig,
        draw_frame,
        frames=num_planes,
        interval=args.interval_ms,
        repeat=args.repeat
    )

    plt.tight_layout()

    gif_path = None
    if args.save_gif:
        gif_path = args.save_gif
    elif args.save:
        os.makedirs(out_dir, exist_ok=True)
        gif_path = os.path.join(out_dir, f"plane_projection_animation_{suffix}.gif")

    if gif_path:
        _d = os.path.dirname(os.path.abspath(gif_path))
        if _d:
            os.makedirs(_d, exist_ok=True)
        ani.save(gif_path, writer="pillow", fps=max(1, int(1000 / max(args.interval_ms, 1))))
        print(f"Saved animation GIF: {gif_path}")

    plt.show()


if __name__ == "__main__":
    main()