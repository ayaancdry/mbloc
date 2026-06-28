#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

Convert NCLT velodyne_sync scans to float32 velodyne_left bins for MB-Loc.

Usage:
  python nclt_process.py --nclt_root /path/to/NCLT --sequences 2012-02-02 2012-02-18
"""

import argparse
import glob
import os
import struct

import numpy as np


def convert_nclt(x_s, y_s, z_s):
    scaling = 0.005  # 5 mm
    offset = -100.0
    x = x_s * scaling + offset
    y = y_s * scaling + offset
    z = z_s * scaling + offset
    return x, y, z


def load_velodyne_binary_nclt(filename):
    hits = []
    with open(filename, "rb") as f_bin:
        while True:
            x_str = f_bin.read(2)
            if x_str == b"":
                break
            x = struct.unpack("<H", x_str)[0]
            y = struct.unpack("<H", f_bin.read(2))[0]
            z = struct.unpack("<H", f_bin.read(2))[0]
            struct.unpack("B", f_bin.read(1))[0]  # intensity
            struct.unpack("B", f_bin.read(1))[0]  # label
            x, y, z = convert_nclt(x, y, z)
            hits.append([x, y, z])
    return np.array(hits)


def processing(nclt_root, seq):
    sync_dir = os.path.join(nclt_root, seq, "velodyne_sync")
    out_dir = os.path.join(nclt_root, seq, "velodyne_left")
    os.makedirs(out_dir, exist_ok=True)

    file_list = glob.glob(os.path.join(sync_dir, "*.bin"))
    if not file_list:
        print(f"Warning: no .bin files in {sync_dir}")
        return

    for file in file_list:
        print(file)
        scan = load_velodyne_binary_nclt(file).astype(np.float32)
        scan.tofile(os.path.join(out_dir, os.path.basename(file)))


def main():
    parser = argparse.ArgumentParser(
        description="Convert NCLT velodyne_sync to velodyne_left float32 bins"
    )
    parser.add_argument(
        "--nclt_root",
        default="NCLT",
        help="Root directory of the NCLT dataset (default: NCLT)",
    )
    parser.add_argument(
        "--sequences",
        nargs="+",
        default=["2012-02-02"],
        help="Sequence date folders to process (e.g. 2012-02-18 2012-02-12)",
    )
    args = parser.parse_args()

    for seq in args.sequences:
        print(f"Processing {seq} ...")
        processing(args.nclt_root, seq)


if __name__ == "__main__":
    main()
