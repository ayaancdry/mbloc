#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script visualizes multi-plane projection of a point cloud. Usage: python extras/visualize_projection_planes.py --config config_files/config_nclt.json --bin_file PATH/scan.bin
"""


import argparse
import os
import sys
import numpy as np
import matplotlib.pyplot as plt
import open3d as o3d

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


def save_open3d_screenshot(pcd_raw, pcd_proj, point_size, out_path, visible=False):
    """Render two point clouds to a PNG (visible=False for headless file output)."""
    vis = o3d.visualization.Visualizer()
    vis.create_window(visible=visible, width=1400, height=900)
    vis.add_geometry(pcd_raw)
    vis.add_geometry(pcd_proj)
    opt = vis.get_render_option()
    opt.point_size = point_size
    vis.poll_events()
    vis.update_renderer()
    img = vis.capture_screen_float_buffer(True)
    vis.destroy_window()
    arr = (np.asarray(img) * 255.0).clip(0, 255).astype(np.uint8)
    try:
        from PIL import Image

        Image.fromarray(arr).save(out_path)
    except Exception:
        plt.imsave(out_path, arr)
    return True


def open3d_interactive(pcd_raw, pcd_proj, point_size):
    vis = o3d.visualization.Visualizer()
    vis.create_window(window_name="Projection Visualization", width=1400, height=900)
    vis.add_geometry(pcd_raw)
    vis.add_geometry(pcd_proj)
    opt = vis.get_render_option()
    opt.point_size = point_size
    vis.run()
    vis.destroy_window()


def colorize_by_plane(n_planes):
    cmap = plt.get_cmap("tab20")
    colors = np.array([cmap(i % 20)[:3] for i in range(n_planes)], dtype=np.float64)
    return colors


def main():
    parser = argparse.ArgumentParser("Visualize point-cloud -> multi-plane projection")
    parser.add_argument("--config", type=str, default="config_files/config_nclt.json")
    parser.add_argument("--bin_file", type=str, required=True, help="Path to .bin scan")
    parser.add_argument(
        "--num_show_planes",
        type=int,
        default=None,
        help="Number of plane subplots to render (default: all planes from config)",
    )
    parser.add_argument("--point_size", type=float, default=2.0)
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Directory for all outputs (default: outputs/visualisation/visualize_projection_planes)",
    )
    parser.add_argument(
        "--show",
        action="store_true",
        help="Also open interactive Open3D and matplotlib windows after saving",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    num_planes, grid_size, bounds_zyx = get_plane_projection_params(cfg)
    suffix = params_suffix(num_planes, grid_size)
    out_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else str(default_visualisation_output_dir("visualize_projection_planes"))
    )

    # Load raw point cloud (x,y,z,intensity -> keep xyz)
    points = np.fromfile(args.bin_file, dtype=np.float32).reshape(-1, 4)[:, :3]

    planes, lidar_coords, world_coords, valid_mask, bounds_info = encode_planes_with_coordinates(
        bin_file_path=args.bin_file,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
        points_xyz=points,
        device="cpu",
    )

    point_counts = [int(valid_mask[p].sum().item()) for p in range(num_planes)]

    # Collect projected points per plane from lidar_coords + valid_mask
    proj_points = []
    proj_colors = []
    plane_colors = colorize_by_plane(num_planes)

    for p in range(num_planes):
        m = valid_mask[p].bool().numpy()            # [H, W]
        coords = lidar_coords[p].permute(1, 2, 0).numpy()  # [H, W, 3]
        pts_p = coords[m]                           # [Np, 3]
        if pts_p.shape[0] == 0:
            continue
        proj_points.append(pts_p)
        proj_colors.append(np.repeat(plane_colors[p][None, :], pts_p.shape[0], axis=0))

    if len(proj_points) == 0:
        raise RuntimeError("No projected points found (empty after bounds filtering).")

    proj_points = np.concatenate(proj_points, axis=0)
    proj_colors = np.concatenate(proj_colors, axis=0)

    # Original cloud (gray)
    pcd_raw = o3d.geometry.PointCloud()
    pcd_raw.points = o3d.utility.Vector3dVector(points.astype(np.float64))
    pcd_raw.paint_uniform_color([0.6, 0.6, 0.6])

    # Projected cloud (colored by plane index)
    pcd_proj = o3d.geometry.PointCloud()
    pcd_proj.points = o3d.utility.Vector3dVector(proj_points.astype(np.float64))
    pcd_proj.colors = o3d.utility.Vector3dVector(proj_colors.astype(np.float64))

    print(f"Raw points: {points.shape[0]}")
    print(f"Projected valid points: {proj_points.shape[0]}")
    print(f"z bounds used by projection: {bounds_info['z_bounds']}")
    print(f"xy bounds used by projection: {bounds_info['xy_bounds']}")
    print("Saved outputs: gray=raw cloud, colored=projected-by-plane (in Open3D PNG).")

    os.makedirs(out_dir, exist_ok=True)
    o3d_png = os.path.join(out_dir, f"projection_open3d_{suffix}.png")
    try:
        save_open3d_screenshot(pcd_raw, pcd_proj, args.point_size, o3d_png, visible=False)
        print(f"Saved: {o3d_png}")
    except Exception as e:
        print(f"Open3D screenshot failed ({e}); skipped. Matplotlib rasters still saved.")

    if args.show:
        open3d_interactive(pcd_raw, pcd_proj, args.point_size)

    # 2D view of plane rasters
    n_show_cap = args.num_show_planes if args.num_show_planes is not None else num_planes
    n_show = min(n_show_cap, num_planes)
    cols = 5
    rows = int(np.ceil(n_show / cols))
    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 3 * rows))
    axes = np.array(axes).reshape(-1)

    for i in range(n_show):
        ax = axes[i]
        depth = planes[i].numpy()
        mask = valid_mask[i].numpy()
        depth_vis = np.where(mask > 0, depth, np.nan)
        im = ax.imshow(depth_vis, cmap="viridis")
        n_pts = point_counts[i]
        ax.set_title(f"Plane {i}  ({n_pts} pts)")
        ax.axis("off")
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    for j in range(n_show, len(axes)):
        axes[j].axis("off")

    plt.tight_layout()
    rasters_path = os.path.join(out_dir, f"plane_rasters_{suffix}.png")
    plt.savefig(rasters_path, dpi=150)
    print(f"Saved: {rasters_path}")

    if args.show:
        plt.show()
    else:
        plt.close(fig)


if __name__ == "__main__":
    main()