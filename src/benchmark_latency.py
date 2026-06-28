#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script benchmarks per-frame network and RANSAC latency for MB-Loc. Usage: python src/benchmark_latency.py --config config_files/config_nclt.json --checkpoint outputs_nclt/mbloc_best_model.pth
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

current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.model import create_mbloc_model
from src.test_nclt import estimate_pose_ransac_single_nclt
from data_loaders.dataloader_nclt import create_nclt_dataloaders


def _require_section(config, key):
    if key not in config or not isinstance(config[key], dict):
        raise KeyError(
            f"Config must define a '{key}' object (see config_files/config_nclt.json)."
        )
    return config[key]


def _require_keys(section, section_name, keys):
    missing = [k for k in keys if k not in section]
    if missing:
        raise KeyError(
            f"Config section '{section_name}' is missing keys: {missing}. "
            f"Required: {keys}"
        )


def benchmark(config, checkpoint_path, ransac_threshold_override=None, max_points_override=None):
    ransac_cfg = _require_section(config, "ransac")
    bench_cfg = _require_section(config, "latency_benchmark")
    _require_keys(
        ransac_cfg,
        "ransac",
        ("threshold", "max_points", "max_iter", "confidence"),
    )
    _require_keys(
        bench_cfg,
        "latency_benchmark",
        ("warmup_frames", "num_frames", "num_workers", "use_augmentation"),
    )

    ransac_threshold = (
        ransac_threshold_override
        if ransac_threshold_override is not None
        else ransac_cfg["threshold"]
    )
    max_points = (
        max_points_override
        if max_points_override is not None
        else ransac_cfg["max_points"]
    )
    max_iter = ransac_cfg["max_iter"]
    confidence = ransac_cfg["confidence"]
    warmup_frames = bench_cfg["warmup_frames"]
    num_frames = bench_cfg["num_frames"]
    dl_num_workers = bench_cfg["num_workers"]
    use_augmentation = bench_cfg["use_augmentation"]

    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nDevice         : {device}")
    print(f"Checkpoint     : {checkpoint_path}")
    if ransac_threshold_override is not None:
        print(f"RANSAC thresh  : {ransac_threshold}  (CLI override)")
    else:
        print(f"RANSAC thresh  : {ransac_threshold}")
    if max_points_override is not None:
        print(f"Max points     : {max_points}  (CLI override)")
    else:
        print(f"Max points     : {max_points}")
    print(f"Max iterations : {max_iter}")
    print(f"Confidence     : {confidence}")
    print(f"Warmup frames  : {warmup_frames}  (discarded from stats)")
    print(f"Measured frames: {num_frames}")

    # ── Load model ──────────────────────────────────────────────────────────
    model = create_mbloc_model(config['model']).to(device)
    # checkpoint = torch.load(checkpoint_path, map_location=device)
    checkpoint = torch.load(checkpoint_path, map_location=device, weights_only=False)
    model.load_state_dict(checkpoint['model_state_dict'])
    model.eval()
    print(f"Loaded epoch   : {checkpoint['epoch']}\n")

    # ── Dataloader ───────────────────────────────────────────────────────────
    _, val_loader = create_nclt_dataloaders(
        nclt_root=config['data']['nclt_root'],
        train_sequences=config['data']['train_sequences'],
        val_sequences=config['data']['val_sequences'],
        batch_size=1,
        num_workers=dl_num_workers,
        use_augmentation=use_augmentation,
        augment_val=use_augmentation,
        bounds_zyx=config['data']['bounds_zyx'],
        num_planes=config['data']['num_planes'],
        grid_size=config['data']['grid_size'],
        mode='scr',
    )

    total_frames_needed = warmup_frames + num_frames
    print(f"Val set size   : {len(val_loader.dataset)} frames")
    if len(val_loader.dataset) < total_frames_needed:
        print(f"WARNING: Only {len(val_loader.dataset)} frames available, "
              f"need {total_frames_needed}. Reducing num_frames.")
        num_frames = max(0, len(val_loader.dataset) - warmup_frames)
        total_frames_needed = warmup_frames + num_frames

    # ── GPU warm-up ─────────────────────────────────────────────────────────
    print(f"Running {warmup_frames} warm-up frames (not counted)...")
    dummy = torch.zeros(
        1, config['data']['num_planes'],
        config['data']['grid_size'], config['data']['grid_size'],
        device=device
    )
    with torch.no_grad():
        for _ in range(warmup_frames):
            _ = model(dummy)
    if device.type == 'cuda':
        torch.cuda.synchronize()
    print("Warm-up done.\n")

    # ── Measurement loop ─────────────────────────────────────────────────────
    net_times   = []   # ms
    ransac_times = []  # ms
    e2e_times   = []   # ms

    frames_done = 0
    with torch.no_grad():
        for batch in tqdm(val_loader, desc="Benchmarking", total=total_frames_needed):
            planes      = batch['planes'].to(device)
            lidar_coords = batch['lidar_coords']
            valid_mask  = batch['valid_mask']

            # ── START end-to-end clock ───────────────────────────────────────
            t_e2e_start = time.perf_counter()

            # Network forward pass
            t_net_start = time.perf_counter()
            pred_delta = model(planes)
            if device.type == 'cuda':
                torch.cuda.synchronize()   # wait for GPU to actually finish
            t_net_end = time.perf_counter()

            # Prepare point clouds (CPU work, part of the pipeline)
            B, C, H, W = pred_delta.shape
            n_planes = C // 3
            pred_delta_r = pred_delta.view(B, n_planes, 3, H, W).cpu()
            pred_world   = lidar_coords + pred_delta_r

            mask = valid_mask[0].bool()
            lidar_pts     = lidar_coords[0].permute(0,2,3,1)[mask].numpy()
            pred_world_pts = pred_world[0].permute(0,2,3,1)[mask].numpy()

            # RANSAC — single frame, no parallelism
            t_ransac_start = time.perf_counter()
            estimate_pose_ransac_single_nclt(
                lidar_pts, pred_world_pts,
                ransac_threshold, max_points, max_iter, confidence
            )
            t_ransac_end = time.perf_counter()

            # ── END end-to-end clock ─────────────────────────────────────────
            t_e2e_end = time.perf_counter()

            frames_done += 1

            # Skip warm-up frames from stats
            if frames_done <= warmup_frames:
                continue

            net_times.append((t_net_end    - t_net_start)    * 1000)
            ransac_times.append((t_ransac_end  - t_ransac_start) * 1000)
            e2e_times.append((t_e2e_end    - t_e2e_start)    * 1000)

            if frames_done >= total_frames_needed:
                break

    # ── Report ───────────────────────────────────────────────────────────────
    net_arr   = np.array(net_times)
    ransac_arr = np.array(ransac_times)
    e2e_arr   = np.array(e2e_times)

    print("\n" + "="*65)
    print("  SINGLE-FRAME END-TO-END LATENCY BENCHMARK")
    print("="*65)
    print(f"  Frames measured : {len(e2e_arr)}")
    print(f"  {'Metric':<35} {'Mean':>8}  {'Median':>8}  {'P95':>8}")
    print(f"  {'-'*63}")
    print(f"  {'Network forward pass (ms)':<35} "
          f"{np.mean(net_arr):>8.2f}  {np.median(net_arr):>8.2f}  {np.percentile(net_arr,95):>8.2f}")
    print(f"  {'RANSAC single-frame (ms)':<35} "
          f"{np.mean(ransac_arr):>8.2f}  {np.median(ransac_arr):>8.2f}  {np.percentile(ransac_arr,95):>8.2f}")
    print(f"  {'END-TO-END total (ms)':<35} "
          f"{np.mean(e2e_arr):>8.2f}  {np.median(e2e_arr):>8.2f}  {np.percentile(e2e_arr,95):>8.2f}")
    print("="*65)
    print(f"\n  Median end-to-end latency : {np.median(e2e_arr):.1f} ms\n")

    # Save
    out_dir = Path(checkpoint_path).parent
    results_file = out_dir / 'mbloc_latency_benchmark.txt'
    with open(results_file, 'w') as f:
        f.write("Single-Frame End-to-End Latency Benchmark\n")
        f.write("="*65 + "\n")
        f.write(f"Checkpoint     : {checkpoint_path}\n")
        f.write(f"Device         : {device}\n")
        f.write(f"RANSAC thresh  : {ransac_threshold}\n")
        f.write(f"Max points     : {max_points}\n")
        f.write(f"Max iterations : {max_iter}\n")
        f.write(f"Confidence     : {confidence}\n")
        f.write(f"Frames measured: {len(e2e_arr)}\n")
        f.write("-"*65 + "\n")
        f.write(f"{'Metric':<35} {'Mean':>8}  {'Median':>8}  {'P95':>8}\n")
        f.write(f"{'Network forward pass (ms)':<35} "
                f"{np.mean(net_arr):>8.2f}  {np.median(net_arr):>8.2f}  {np.percentile(net_arr,95):>8.2f}\n")
        f.write(f"{'RANSAC single-frame (ms)':<35} "
                f"{np.mean(ransac_arr):>8.2f}  {np.median(ransac_arr):>8.2f}  {np.percentile(ransac_arr,95):>8.2f}\n")
        f.write(f"{'END-TO-END total (ms)':<35} "
                f"{np.mean(e2e_arr):>8.2f}  {np.median(e2e_arr):>8.2f}  {np.percentile(e2e_arr,95):>8.2f}\n")
    print(f"Results saved to: {results_file}")


def main():
    parser = argparse.ArgumentParser(description="Single-frame end-to-end latency benchmark")
    parser.add_argument("--config", required=True, help="JSON config with 'ransac' and 'latency_benchmark' sections")
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument(
        "--ransac_threshold",
        type=float,
        default=None,
        help="Override config ransac.threshold",
    )
    parser.add_argument(
        "--max_points",
        type=int,
        default=None,
        help="Override config ransac.max_points",
    )
    args = parser.parse_args()

    config_path = args.config
    if not os.path.isabs(config_path):
        alt = os.path.join(parent_dir, "config_files", config_path)
        if os.path.exists(alt):
            config_path = alt
        elif os.path.exists(os.path.join(parent_dir, config_path)):
            config_path = os.path.join(parent_dir, config_path)

    with open(config_path) as f:
        config = json.load(f)

    print(f"Config: {config_path}")
    benchmark(
        config,
        args.checkpoint,
        ransac_threshold_override=args.ransac_threshold,
        max_points_override=args.max_points,
    )


if __name__ == "__main__":
    main()