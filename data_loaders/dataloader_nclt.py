#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

PyTorch dataloader for the NCLT dataset. Imported by src/train_nclt.py and src/test_nclt.py.
"""


import os
import os.path as osp
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import random

import numpy as np
import h5py

import torch
from torch.utils.data import Dataset, DataLoader

from data_loaders.planeProjection import (
    # encode_to_multi_xy_planes,
    encode_planes_with_coordinates,
    compute_delta_coordinates,
)


# Pose utilities import: prefer local pose_util.py
try:
    # Try importing from current or parent directory
    sys.path.append(os.path.join(os.path.dirname(__file__), '..'))
    import pose_util
except ImportError:
    raise ImportError("Could not find pose_util.py. Please ensure it is in the search path.")

# Explicitly import required functions from pose_util
from pose_util import (
    filter_overflow_nclt,
    interpolate_pose_nclt,
    so3_to_euler_nclt,
    process_poses,
    qexp,
)
import transforms3d.quaternions as txq



################################################################################
class NCLTDataset(Dataset):
    """
    NCLT dataset that provides plane-encoded frames and corresponding 6DOF poses.

    - Sequences are directories named by date (e.g., 2012-01-08) under nclt_root
    - Each sequence must contain 'velodyne_left' with .bin scans and a groundtruth CSV
      named 'groundtruth_<seq>.csv'
    - Load or compute valid timestamps and interpolated poses,
      compute normalization stats (mean/std of translation), and return normalized 6DOF poses
      in log-quaternion format [tx, ty, tz, log_qx, log_qy, log_qz]
    """

    def __init__(
        self,
        nclt_root: str,
        sequence_ids: Optional[List[str]] = None,
        train: bool = True,
        valid: bool = False,
        augmentation: Optional["PlaneTransform"] = None,
        bounds_zyx: List[float] = [-7, 1, -55, 60, -40, 40],
        num_planes: int = 30,
        grid_size: int = 512,
        real: bool = False,
        **kwargs,  # Ignore legacy arguments like 'mode'
    ) -> None:
        self.nclt_root = Path(nclt_root).expanduser().resolve()
        self.train = train
        self.valid = valid
        self.augmentation = augmentation
        
        # 3D point cloud augmentor (for MBLoc mode)
        self.use_augmentation = augmentation is not None
        if self.use_augmentation:
            from data_loaders.augmentor import Augmentor, AugmentParams
            params = AugmentParams(
                p_rot_yaw=0.8, rot_yawmin=-180.0, rot_yawmax=180.0,
                p_transx=0.5, trans_xmin=-2.0, trans_xmax=2.0,
                p_transy=0.5, trans_ymin=-2.0, trans_ymax=2.0
            )
            self.augmentor = Augmentor(params)
        else:
            self.augmentor = None
        
        self.bounds_zyx = bounds_zyx
        self.num_planes = num_planes
        self.grid_size = grid_size
        self.real = real

        if sequence_ids is None:
            # Auto-discover sequences: directories that contain 'velodyne_left'
            sequence_ids = [
                p.name
                for p in sorted(self.nclt_root.iterdir())
                if p.is_dir() and (p / "velodyne_left").exists()
            ]

        self.sequence_ids = sequence_ids

        # Per-sequence data
        self.sequence_data: Dict[str, Dict] = {}
        self.pcs: List[str] = []  # full paths to .bin files aligned with valid timestamps
        self.poses_all = np.empty((0, 12))  # concatenated 12D pose matrices rows for stats

        # Load or generate per-sequence timestamp and pose data
        ts_map: Dict[str, np.ndarray] = {}
        ps_map: Dict[str, np.ndarray] = {}
        vo_stats: Dict[str, Dict[str, np.ndarray]] = {}

        for seq in self.sequence_ids:
            seq_dir = self.nclt_root / seq
            lidar_dir = seq_dir / "velodyne_left"
            if not lidar_dir.exists():
                print(f"Warning: velodyne_left not found for sequence {seq}")
                continue

            h5_path = seq_dir / f"velodyne_left_{str(self.real)}.h5"

            if not osp.isfile(h5_path):
                # Build timestamp list from velodyne_left/*.bin
                vel_files = [f for f in os.listdir(str(lidar_dir)) if f.endswith('.bin')]
                if len(vel_files) == 0:
                    print(f"Warning: no .bin files in {lidar_dir}")
                    continue
                ts_raw = sorted([int(f[:-4]) for f in vel_files])

                gt_csv = seq_dir / f"groundtruth_{seq}.csv"
                if not gt_csv.exists():
                    print(f"Warning: groundtruth CSV not found for sequence {seq}: {gt_csv}")
                    continue

                # Generate valid timestamps and interpolated poses
                ts_map[seq] = filter_overflow_nclt(str(gt_csv), ts_raw)
                p = interpolate_pose_nclt(str(gt_csv), ts_map[seq])  # (n, 6) -> actually 4x4 then converted
                p = so3_to_euler_nclt(p)  # (n, 4, 4)
                ps_map[seq] = np.reshape(p[:, :3, :], (len(p), -1))  # (n, 12)

                # Persist to h5 for speed next time
                with h5py.File(str(h5_path), 'w') as h5_file:
                    h5_file.create_dataset('valid_timestamps', data=np.asarray(ts_map[seq], dtype=np.int64))
                    h5_file.create_dataset('poses', data=ps_map[seq])
            else:
                with h5py.File(str(h5_path), 'r') as h5_file:
                    ts_map[seq] = h5_file['valid_timestamps'][...]
                    ps_map[seq] = h5_file['poses'][...]

            vo_stats[seq] = {'R': np.eye(3), 't': np.zeros(3), 's': 1}

            # Build point cloud file list aligned with valid timestamps
            for t in ts_map[seq]:
                self.pcs.append(str(lidar_dir / f"{int(t)}.bin"))

            # Accumulate for stats
            self.poses_all = np.vstack((self.poses_all, ps_map[seq]))

        # Pose normalization stats (translation mean/std) stored at root
        pose_stats_file = self.nclt_root / 'NCLT_pose_stats.txt'
        if self.train:
            if self.poses_all.size == 0:
                raise RuntimeError("No poses collected; check NCLT root and sequences")
            mean_t = np.mean(self.poses_all[:, [3, 7, 11]], axis=0)
            std_t = np.std(self.poses_all[:, [3, 7, 11]], axis=0)
            np.savetxt(str(pose_stats_file), np.vstack((mean_t, std_t)), fmt='%8.7f')
        else:
            mean_t, std_t = np.loadtxt(str(pose_stats_file))

        # Convert per-sequence 12D poses to normalized translation + log-quaternion (6DOF) and store
        # process_poses already returns log-quaternions, so we keep them as-is
        self.poses_6dof = np.empty((0, 6))
        self.rots = np.empty((0, 3, 3))
        self.raw_translations = np.empty((0, 3))  # Store RAW (unnormalized) translations for MBLoc
            
        for seq in self.sequence_ids:
            if seq not in ps_map:
                continue
            pss, rotation, _, _ = process_poses(
                poses_in=ps_map[seq],
                mean_t=mean_t,
                std_t=std_t,
                align_R=vo_stats[seq]['R'],
                align_t=vo_stats[seq]['t'],
                align_s=vo_stats[seq]['s'],
            )
            # process_poses returns pss as (n, 6): tx, ty, tz, log_qx, log_qy, log_qz
            # Keep as-is since it's already in log-quaternion format
            self.poses_6dof = np.vstack((self.poses_6dof, pss))
            self.rots = np.vstack((self.rots, rotation))
            
            # Extract RAW translations from 12D poses (columns 3, 7, 11 are tx, ty, tz)
            # These are NOT normalized - needed for computing world coords in MB-Loc mode
            raw_t = ps_map[seq][:, [3, 7, 11]]  # (n, 3)
            self.raw_translations = np.vstack((self.raw_translations, raw_t))
        
        # Set total number of samples (should match len(self.pcs) and len(self.poses_6dof))
        self.total_samples = len(self.pcs)
        if len(self.poses_6dof) != self.total_samples:
            raise RuntimeError(f"Mismatch: {len(self.pcs)} point clouds but {len(self.poses_6dof)} poses")
            
    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        scan_path = self.pcs[index]

        # Get pose and rotation matrix
        pose_6dof = self.poses_6dof[index]  # [6] (tx, ty, tz, log_qx, log_qy, log_qz) - NORMALIZED
        rot = self.rots[index]  # (3, 3) rotation matrix
        raw_translation = self.raw_translations[index]  # [3] RAW translation (not normalized)

        # --- 3D AUGMENTATION ---
        # Load raw points first
        points = np.fromfile(scan_path, dtype=np.float32).reshape(-1, 4)[:, :3]
        
        aug_rot = rot.copy()
        aug_trans = raw_translation.copy()
        
        if self.augmentor is not None:
            points, aug_rot_matrix, aug_translation = self.augmentor.doAugmentation(points.copy())
            
            # Update ground truth pose to account for augmentation:
            # If lidar points were rotated by R_aug and translated by t_aug:
            #   new_rot = original_rot @ R_aug^T
            #   new_trans = original_trans - new_rot @ t_aug
            aug_rot = rot @ aug_rot_matrix.T
            aug_trans = raw_translation - aug_rot @ aug_translation
        
        # Encode augmented points to planes (pass points directly, not file path)
        try:
            planes, lidar_coords, world_coords, valid_mask, bounds_info = encode_planes_with_coordinates(
                scan_path,
                bounds_zyx=self.bounds_zyx,
                num_planes=self.num_planes,
                grid_size=self.grid_size,
                rot_matrix=aug_rot,
                translation=aug_trans,
                device='cpu',
                points_xyz=points  # Pass augmented points directly!
            )
            
            delta_coords = compute_delta_coordinates(lidar_coords, world_coords, valid_mask)
            
        except Exception as e:
            print(f"Error processing scan {scan_path} in MB-Loc mode: {e}")
            planes = torch.zeros(self.num_planes, self.grid_size, self.grid_size)
            lidar_coords = torch.zeros(self.num_planes, 3, self.grid_size, self.grid_size)
            delta_coords = torch.zeros(self.num_planes * 3, self.grid_size, self.grid_size)
            valid_mask = torch.zeros(self.num_planes, self.grid_size, self.grid_size)
        
        # If augmentation was applied, return the augmented pose so error
        # computation in test scripts compares against the correct ground truth.
        if self.augmentor is not None:
            mean_t, _ = np.loadtxt(str(self.nclt_root / 'NCLT_pose_stats.txt'))
            q = txq.mat2quat(aug_rot)
            q *= np.sign(q[0])
            if all(q[1:] == 0):
                log_q = np.zeros(3)
            else:
                log_q = np.arccos(q[0]) * q[1:] / np.linalg.norm(q[1:])
            aug_pose_6dof = np.zeros(6)
            aug_pose_6dof[:3] = aug_trans - mean_t
            aug_pose_6dof[3:] = log_q
            return_pose = aug_pose_6dof
        else:
            return_pose = pose_6dof
        
        return {
            'planes': planes,
            'delta_coords': delta_coords,
            'lidar_coords': lidar_coords,
            'valid_mask': valid_mask,
            'poses': torch.from_numpy(return_pose).float(),
            'frame_id': index,
            'scan_path': scan_path,
        }


class PlaneTransform:
    def __init__(
        self,
        rotation_range: float = 0.0,
        translation_range: float = 0.0,
        noise_std: float = 0.0,
        flip_prob: float = 0.0,
    ) -> None:
        self.rotation_range = rotation_range
        self.translation_range = translation_range
        self.noise_std = noise_std
        self.flip_prob = flip_prob

    def __call__(self, planes: torch.Tensor) -> torch.Tensor:
        transformed = planes.clone()
        if self.noise_std > 0:
            transformed = transformed + torch.randn_like(transformed) * self.noise_std
        if self.flip_prob > 0 and random.random() < self.flip_prob:
            transformed = torch.flip(transformed, dims=[2])
        if self.rotation_range > 0 and random.random() < 0.5:
            k = random.randint(1, 3)
            transformed = torch.rot90(transformed, k=k, dims=[1, 2])
        return transformed


def collate_nclt_batch_scr(batch):
    """
    Custom collate function for NCLT dataset in MB-Loc mode.
    All tensors have fixed size, so simple stacking works.
    
    Args:
        batch: List of samples from dataset (MB-Loc mode)
    """
    planes = torch.stack([item['planes'] for item in batch])
    delta_coords = torch.stack([item['delta_coords'] for item in batch])
    lidar_coords = torch.stack([item['lidar_coords'] for item in batch])
    valid_mask = torch.stack([item['valid_mask'] for item in batch])
    poses = torch.stack([item['poses'] for item in batch])
    
    frame_ids = [item['frame_id'] for item in batch]
    scan_paths = [item['scan_path'] for item in batch]
    
    return {
        'planes': planes,              # [B, num_planes, H, W]
        'delta_coords': delta_coords,  # [B, num_planes*3, H, W]
        'lidar_coords': lidar_coords,  # [B, num_planes, 3, H, W] for RANSAC
        'valid_mask': valid_mask,      # [B, num_planes, H, W]
        'poses': poses,                # [B, 6]
        'frame_id': frame_ids,
        'scan_path': scan_paths,
    }


def collate_nclt_batch(batch):
    """
    Collate function for NCLT dataset in MB-Loc mode.
    """
    return collate_nclt_batch_scr(batch)

def create_nclt_dataloaders(
    nclt_root: str,
    train_sequences: Optional[List[str]] = None,
    val_sequences: Optional[List[str]] = None,
    batch_size: int = 4,
    num_workers: int = 4,
    use_augmentation: bool = True,
    bounds_zyx: List[float] = [-11, 1, -55, 60, -40, 40],
    num_planes: int = 6,
    grid_size: int = 512,
    augment_val: bool = False,  # Whether to also apply augmentation to validation set
    **kwargs,  # Ignore legacy arguments like 'mode' or 'max_points_per_cloud'
) -> Tuple[DataLoader, DataLoader]:
    """
    Build training and validation DataLoaders for NCLT (MB-Loc only).
    
    Args:
        nclt_root: Root directory of NCLT dataset
        train_sequences: List of training sequence IDs
        val_sequences: List of validation sequence IDs
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes
        use_augmentation: Whether to use data augmentation
        bounds_zyx: Bounds for point cloud filtering
        num_planes: Number of XY planes
        grid_size: Resolution of each plane
        augment_val: Whether to also apply augmentation to validation set (for testing)
    """
    train_transform = None
    if use_augmentation:
        train_transform = PlaneTransform(
            rotation_range=0.0,
            translation_range=0.0,
            noise_std=0.01,
            flip_prob=0.5,
        )

    train_dataset = NCLTDataset(
        nclt_root=nclt_root,
        sequence_ids=train_sequences,
        train=True,
        valid=False,
        augmentation=train_transform,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
    )

    val_transform = None
    if augment_val and use_augmentation:
        val_transform = PlaneTransform(
            rotation_range=0.0,
            translation_range=0.0,
            noise_std=0.01,
            flip_prob=0.5,
        )

    val_dataset = NCLTDataset(
        nclt_root=nclt_root,
        sequence_ids=val_sequences,
        train=False,
        valid=True,
        augmentation=val_transform,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_nclt_batch,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=False,
    )

    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=False,
        collate_fn=collate_nclt_batch,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=False,
    )

    return train_loader, val_loader