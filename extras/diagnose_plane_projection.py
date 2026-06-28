#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script diagnoses plane projection for a single NCLT scan. Usage: python extras/diagnose_plane_projection.py --config config_files/config_nclt.json --bin_file PATH/scan.bin
"""


import os
import sys
import argparse
import numpy as np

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


def fmt(x, nd=4):
    return f"{x:.{nd}f}"


def build_diagnostics_text(
    bin_file,
    points,
    points_in_bounds,
    num_planes,
    grid_size,
    bounds_info,
    total_valid_cells,
    overall_coverage,
    valid_np,
    planes_np,
    per_plane_counts,
    per_plane_coverage,
    top_k,
):
    lines = []
    lines.append("=" * 90)
    lines.append("PLANE PROJECTION DIAGNOSTICS")
    lines.append("=" * 90)
    lines.append(f"Scan file                  : {bin_file}")
    lines.append(f"Raw points                 : {points.shape[0]}")
    lines.append(f"Points in config bounds    : {points_in_bounds.shape[0]}")
    lines.append(f"num_planes, grid_size      : {num_planes}, {grid_size}")
    lines.append(f"z bounds used (dynamic)    : {bounds_info['z_bounds']}")
    lines.append(f"xy bounds used (dynamic)   : {bounds_info['xy_bounds']}")
    lines.append(f"Total valid projected cells: {total_valid_cells}")
    lines.append(f"Overall grid coverage      : {fmt(overall_coverage * 100, 2)}%")
    lines.append("-" * 90)
    lines.append(
        f"{'Plane':>6} | {'Valid Cells':>12} | {'Coverage %':>10} | "
        f"{'Depth Min':>9} | {'Depth Max':>9} | {'Depth Mean':>10}"
    )
    lines.append("-" * 90)
    for p in range(num_planes):
        c = int(per_plane_counts[p])
        cov = per_plane_coverage[p] * 100.0
        if c > 0:
            d = planes_np[p][valid_np[p]]
            dmin, dmax, dmean = float(d.min()), float(d.max()), float(d.mean())
            dmin_s, dmax_s, dmean_s = fmt(dmin, 4), fmt(dmax, 4), fmt(dmean, 4)
        else:
            dmin_s, dmax_s, dmean_s = "n/a", "n/a", "n/a"
        lines.append(f"{p:6d} | {c:12d} | {cov:10.3f} | {dmin_s:>9} | {dmax_s:>9} | {dmean_s:>10}")
    lines.append("-" * 90)
    densest_idx = np.argsort(-per_plane_counts)[: max(1, min(top_k, num_planes))]
    lines.append(f"Top {len(densest_idx)} densest planes (plane_id:valid_cells):")
    lines.append(", ".join([f"{int(i)}:{int(per_plane_counts[i])}" for i in densest_idx]))
    lines.append("=" * 90)
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser("Diagnose point-cloud plane projection")
    parser.add_argument("--config", type=str, default="config_files/config_nclt.json")
    parser.add_argument("--bin_file", type=str, required=True)
    parser.add_argument("--top_k", type=int, default=10, help="Show top-k densest planes")
    parser.add_argument(
        "--output_dir",
        type=str,
        default="",
        help="Directory for optional report file (default: outputs/visualisation/diagnose_plane_projection)",
    )
    parser.add_argument(
        "--save",
        action="store_true",
        help="Write plane_projection_diagnostics_<numplanes>_<res>.txt under output_dir",
    )
    args = parser.parse_args()

    cfg = load_config(args.config)
    num_planes, grid_size, bounds_zyx = get_plane_projection_params(cfg)
    suffix = params_suffix(num_planes, grid_size)
    out_dir = (
        os.path.abspath(args.output_dir)
        if args.output_dir
        else str(default_visualisation_output_dir("diagnose_plane_projection"))
    )

    points = np.fromfile(args.bin_file, dtype=np.float32).reshape(-1, 4)[:, :3]

    # Approximate in-bounds count using configured bounds
    z_min_b, z_max_b, y_min_b, y_max_b, x_min_b, x_max_b = bounds_zyx
    in_bounds_mask = (
        (points[:, 0] >= x_min_b) & (points[:, 0] <= x_max_b) &
        (points[:, 1] >= y_min_b) & (points[:, 1] <= y_max_b) &
        (points[:, 2] >= z_min_b) & (points[:, 2] <= z_max_b)
    )
    points_in_bounds = points[in_bounds_mask]

    planes, lidar_coords, world_coords, valid_mask, bounds_info = encode_planes_with_coordinates(
        bin_file_path=args.bin_file,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
        points_xyz=points,
        device="cpu",
    )

    valid_np = valid_mask.numpy().astype(bool)
    planes_np = planes.numpy()

    total_cells_per_plane = grid_size * grid_size
    per_plane_counts = valid_np.reshape(num_planes, -1).sum(axis=1)
    per_plane_coverage = per_plane_counts / float(total_cells_per_plane)

    total_valid_cells = int(per_plane_counts.sum())
    overall_coverage = total_valid_cells / float(num_planes * total_cells_per_plane)

    text = build_diagnostics_text(
        args.bin_file,
        points,
        points_in_bounds,
        num_planes,
        grid_size,
        bounds_info,
        total_valid_cells,
        overall_coverage,
        valid_np,
        planes_np,
        per_plane_counts,
        per_plane_coverage,
        args.top_k,
    )
    print(text, end="")

    if args.save:
        os.makedirs(out_dir, exist_ok=True)
        report_path = os.path.join(out_dir, f"plane_projection_diagnostics_{suffix}.txt")
        with open(report_path, "w") as f:
            f.write(text)
        print(f"Saved report: {report_path}")


if __name__ == "__main__":
    main()