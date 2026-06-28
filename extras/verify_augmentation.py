#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script checks that 3D data augmentation works for NCLT. Usage: python extras/verify_augmentation.py
"""


import sys, os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import torch
import json

from data_loaders.dataloader_nclt import NCLTDataset, PlaneTransform
from data_loaders.augmentor import Augmentor, AugmentParams

# Load config
with open('config_files/config_nclt.json', 'r') as f:
    config = json.load(f)

# Create dataset WITH augmentation (same as training)
transform = PlaneTransform(noise_std=0.01, flip_prob=0.5)
ds_aug = NCLTDataset(
    nclt_root=config['data']['nclt_root'],
    sequence_ids=config['data']['train_sequences'][:1],  # just 1 sequence for speed
    train=True,
    augmentation=transform,
    bounds_zyx=config['data']['bounds_zyx'],
    num_planes=config['data']['num_planes'],
    grid_size=config['data']['grid_size'],
)

# Create dataset WITHOUT augmentation
ds_no_aug = NCLTDataset(
    nclt_root=config['data']['nclt_root'],
    sequence_ids=config['data']['train_sequences'][:1],
    train=True,
    augmentation=None,
    bounds_zyx=config['data']['bounds_zyx'],
    num_planes=config['data']['num_planes'],
    grid_size=config['data']['grid_size'],
)

print(f"Augmentor present: {ds_aug.augmentor is not None}")
print(f"Augmentor type: {type(ds_aug.augmentor)}")
print(f"No-aug augmentor: {ds_no_aug.augmentor}")
print()

# Fetch same sample index
idx = 42
sample_no_aug = ds_no_aug[idx]
sample_aug_1 = ds_aug[idx]
sample_aug_2 = ds_aug[idx]  # fetch again - should be different due to random aug

planes_no_aug = sample_no_aug['planes']
planes_aug_1 = sample_aug_1['planes']
planes_aug_2 = sample_aug_2['planes']

delta_no_aug = sample_no_aug['delta_coords']
delta_aug_1 = sample_aug_1['delta_coords']
delta_aug_2 = sample_aug_2['delta_coords']

# Check 1: Augmented planes should differ from non-augmented
diff_vs_original = (planes_aug_1 - planes_no_aug).abs().sum().item()
print(f"[CHECK 1] Planes diff (aug vs no-aug): {diff_vs_original:.4f}")
if diff_vs_original > 0:
    print("  ✅ PASS - Augmented planes differ from original")
else:
    print("  ❌ FAIL - Planes are identical (augmentation may not be applied)")

# Check 2: Two augmented fetches should differ (random augmentation)
diff_aug_runs = (planes_aug_1 - planes_aug_2).abs().sum().item()
print(f"\n[CHECK 2] Planes diff (aug run1 vs aug run2): {diff_aug_runs:.4f}")
if diff_aug_runs > 0:
    print("  ✅ PASS - Two augmented samples differ (randomness confirmed)")
else:
    print("  ⚠️  Same result twice (possible but unlikely - try again)")

# Check 3: Delta coords should also differ
diff_delta = (delta_aug_1 - delta_no_aug).abs().sum().item()
print(f"\n[CHECK 3] Delta coords diff (aug vs no-aug): {diff_delta:.4f}")
if diff_delta > 0:
    print("  ✅ PASS - Delta coordinates properly updated after augmentation")
else:
    print("  ❌ FAIL - Delta coords unchanged")

# Stats
print(f"\nPlanes shape: {planes_aug_1.shape}")
print(f"Delta coords shape: {delta_aug_1.shape}")
print(f"Non-zero pixels (no-aug): {(planes_no_aug != 0).sum().item()}")
print(f"Non-zero pixels (aug): {(planes_aug_1 != 0).sum().item()}")