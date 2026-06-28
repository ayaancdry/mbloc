#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

PyTorch dataloader for the Oxford RobotCar dataset. Imported by src/train_oxford.py and src/test_oxford.py.
"""


import os
import os.path as osp
import sys
from pathlib import Path
from typing import List, Dict, Optional, Tuple
from copy import deepcopy
import random

import numpy as np
import h5py
import pandas as pd

import torch
from torch.utils.data import Dataset, DataLoader

from data_loaders.planeProjection import (
    encode_planes_with_coordinates,
    compute_delta_coordinates,
)

# Add parent directory to path for imports
_CURRENT_DIR = os.path.dirname(os.path.abspath(__file__))
_PARENT_DIR = os.path.dirname(_CURRENT_DIR)
if _PARENT_DIR not in sys.path:
    sys.path.insert(0, _PARENT_DIR)

# Import robotcar SDK utilities
from data.robotcar_sdk.python.interpolate_poses import interpolate_ins_poses
from data.robotcar_sdk.python.transform import build_se3_transform

# Import pose processing utilities
try:
    from pose_util import process_poses, qlog, qexp
except ImportError:
    sys.path.append(_PARENT_DIR)
    from pose_util import process_poses, qlog, qexp

import transforms3d.quaternions as txq

# Path to extrinsics files (relative to this file's parent)
EXTRINSICS_DIR = osp.join(_PARENT_DIR, 'data', 'robotcar_sdk', 'extrinsics')


def filter_overflow_ts(filename, ts_raw):
    """
    Filter timestamps that fall outside the range of the pose source file.
    Filter timestamps to the valid pose file range.

    Args:
        filename: path to CSV file (e.g., gps/ins.csv or vo/vo.csv)
        ts_raw: list of raw timestamps from velodyne_left.timestamps

    Returns:
        list of filtered timestamps within the valid range
    """
    file_data = pd.read_csv(filename)
    base_name = osp.basename(filename)

    if base_name.find('vo') > -1:
        ts_key = 'source_timestamp'
    else:
        ts_key = 'timestamp'

    pose_timestamps = file_data[ts_key].values
    min_pose_timestamps = min(pose_timestamps)
    max_pose_timestamps = max(pose_timestamps)
    ts_filtered = [t for t in ts_raw if min_pose_timestamps < t < max_pose_timestamps]
    abandon_num = len(ts_raw) - len(ts_filtered)
    print('Abandoned %d pointclouds that exceed the range of %s' % (abandon_num, filename))

    return ts_filtered


class OxfordDataset(Dataset):
    """
    Oxford RobotCar dataset that provides plane-encoded frames and corresponding
    6DOF poses for MB-Loc training and evaluation.

    - Sequences are directories named like '2019-01-11-14-02-26-radar-oxford-10k'
    - Each sequence has:
      - 'velodyne_left_fps_4096_3_float32_npy/' with .npy point cloud files
      - 'velodyne_left.timestamps' with timestamps
      - 'gps/ins.csv' with INS poses
    - Poses are interpolated from INS data, transformed to velodyne frame via extrinsics
    - Z-axis is flipped for Oxford velodyne data
    """

    def __init__(
        self,
        oxford_root: str,
        sequence_ids: Optional[List[str]] = None,
        train: bool = True,
        valid: bool = False,
        augmentation: Optional[object] = None,
        bounds_zyx: Optional[List[float]] = None,
        num_planes: int = 10,
        grid_size: int = 256,
        mode: str = 'scr',
    ) -> None:
        self.oxford_root = Path(oxford_root).expanduser().resolve()
        self.train = train
        self.valid = valid
        self.augmentation = augmentation

        # 3D point cloud augmentor (for MBLoc mode)
        self.use_augmentation = augmentation is not None
        if self.use_augmentation and mode.lower() == 'scr':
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
        self.mode = mode.lower()

        if self.mode not in ['scr']:
            raise ValueError(f"Only 'scr' mode is supported, got '{mode}'")

        if sequence_ids is None:
            raise ValueError("sequence_ids must be provided for Oxford dataset")

        self.sequence_ids = sequence_ids

        # ----- Read extrinsics: velodyne_left -> INS -----
        lidar = 'velodyne_left'
        with open(os.path.join(EXTRINSICS_DIR, lidar + '.txt')) as extrinsics_file:
            extrinsics = next(extrinsics_file)
        G_posesource_laser = build_se3_transform([float(x) for x in extrinsics.split(' ')])

        with open(os.path.join(EXTRINSICS_DIR, 'ins.txt')) as extrinsics_file:
            extrinsics = next(extrinsics_file)
        # G_posesource_laser = inv(G_ins) @ G_laser  -> transforms laser poses to INS frame
        G_posesource_laser = np.linalg.solve(
            build_se3_transform([float(x) for x in extrinsics.split(' ')]),
            G_posesource_laser
        )  # (4, 4)

        # ----- Per-sequence data loading -----
        self.pcs: List[str] = []
        ts_map: Dict[str, np.ndarray] = {}
        ps_map: Dict[str, np.ndarray] = {}
        vo_stats: Dict[str, Dict[str, np.ndarray]] = {}

        for seq in self.sequence_ids:
            seq_dir = self.oxford_root / (seq + '-radar-oxford-10k')
            if not seq_dir.exists():
                print(f"Warning: sequence directory not found: {seq_dir}")
                continue

            # Check for cached pose h5 file
            h5_path = seq_dir / (lidar + '_False.h5')

            if not h5_path.is_file():
                print(f'Interpolating poses for {seq}...')
                # Read timestamps
                ts_filename = seq_dir / (lidar + '.timestamps')
                with open(str(ts_filename), 'r') as f:
                    ts_raw = [int(l.rstrip().split(' ')[0]) for l in f]

                # Filter timestamps to valid INS range
                ins_filename = str(seq_dir / 'gps' / 'ins.csv')
                ts_map[seq] = filter_overflow_ts(ins_filename, ts_raw)

                # Interpolate INS poses at valid timestamps
                p = np.asarray(interpolate_ins_poses(
                    ins_filename, deepcopy(ts_map[seq]), ts_map[seq][0]
                ))  # (n, 4, 4)

                # Apply extrinsic calibration: transform poses from INS to velodyne frame
                p = np.asarray([np.dot(pose, G_posesource_laser) for pose in p])  # (n, 4, 4)

                # Flatten to (n, 12)
                ps_map[seq] = np.reshape(p[:, :3, :], (len(p), -1))

                # Cache to h5 file for next time
                print(f'Writing interpolated poses to {h5_path}')
                h5_file = h5py.File(str(h5_path), 'w')
                h5_file.create_dataset('valid_timestamps', data=np.asarray(ts_map[seq], dtype=np.int64))
                h5_file.create_dataset('poses', data=ps_map[seq])
                h5_file.close()
            else:
                # Load cached h5 file
                print(f"Loading {seq} poses from {h5_path}")
                h5_file = h5py.File(str(h5_path), 'r')
                ts_map[seq] = h5_file['valid_timestamps'][...]
                ps_map[seq] = h5_file['poses'][...]
                h5_file.close()

            vo_stats[seq] = {'R': np.eye(3), 't': np.zeros(3), 's': 1}

            # Build point cloud file paths
            npy_dir = seq_dir / 'velodyne_left_fps_4096_3_float32_npy'
            for t in ts_map[seq]:
                self.pcs.append(str(npy_dir / f'{int(t)}.npy'))

        # ----- Pose normalization -----
        poses_all = np.empty((0, 12))
        for p in ps_map.values():
            poses_all = np.vstack((poses_all, p))

        pose_stats_filename = str(self.oxford_root / 'Oxford_pose_stats.txt')

        if self.train:
            if poses_all.size == 0:
                raise RuntimeError("No poses collected; check Oxford root and sequences")
            mean_t = np.mean(poses_all[:, [3, 7, 11]], axis=0)  # (3,)
            std_t = np.std(poses_all[:, [3, 7, 11]], axis=0)    # (3,)
            np.savetxt(pose_stats_filename, np.vstack((mean_t, std_t)), fmt='%8.7f')
        else:
            mean_t, std_t = np.loadtxt(pose_stats_filename)
        
        self.mean_t = np.array(mean_t, dtype=np.float32)

        # ----- Convert poses to normalized translation + log-quaternion -----
        self.poses_6dof = np.empty((0, 6))
        self.rots = np.empty((0, 3, 3))
        self.raw_translations = np.empty((0, 3))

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
            self.poses_6dof = np.vstack((self.poses_6dof, pss))
            self.rots = np.vstack((self.rots, rotation))

            # Extract RAW translations from 12D poses (columns 3, 7, 11 are tx, ty, tz)
            raw_t = ps_map[seq][:, [3, 7, 11]]  # (n, 3)
            self.raw_translations = np.vstack((self.raw_translations, raw_t))

        # Validate
        self.total_samples = len(self.pcs)
        if len(self.poses_6dof) != self.total_samples:
            raise RuntimeError(
                f"Mismatch: {len(self.pcs)} point clouds but {len(self.poses_6dof)} poses"
            )

        if train:
            print(f"Oxford train data: {self.total_samples} samples")
        else:
            print(f"Oxford val/test data: {self.total_samples} samples")

    def __len__(self) -> int:
        return self.total_samples

    def __getitem__(self, index: int) -> Dict[str, torch.Tensor]:
        scan_path = self.pcs[index]

        # Get pose and rotation matrix
        pose_6dof = self.poses_6dof[index]  # [6] normalized
        rot = self.rots[index]              # (3, 3)
        raw_translation = self.raw_translations[index]  # [3] RAW

        # ----- Load point cloud -----
        # Oxford .npy files are (4096, 3) float32
        points = np.load(scan_path).astype(np.float32)  # (4096, 3)

        # Z-axis flip for Oxford velodyne data
        points[:, 2] = -1 * points[:, 2]

        # ----- 3D Augmentation -----
        aug_rot = rot.copy()
        aug_trans = raw_translation.copy()

        if self.augmentor is not None:
            points, aug_rot_matrix, aug_translation = self.augmentor.doAugmentation(points.copy())
            # Update ground truth pose for augmentation:
            # new_rot = original_rot @ R_aug^T
            # new_trans = original_trans - new_rot @ t_aug
            aug_rot = rot @ aug_rot_matrix.T
            aug_trans = raw_translation - aug_rot @ aug_translation

        # ----- Encode to planes -----
        try:
            planes, lidar_coords, world_coords, valid_mask, bounds_info = encode_planes_with_coordinates(
                scan_path,  # Not used when points_xyz is provided
                bounds_zyx=self.bounds_zyx,
                num_planes=self.num_planes,
                grid_size=self.grid_size,
                rot_matrix=aug_rot,
                translation=aug_trans - self.mean_t,
                device='cpu',
                points_xyz=points,  # Pass pre-loaded (and z-flipped) points
            )

            delta_coords = compute_delta_coordinates(lidar_coords, world_coords, valid_mask)

        except Exception as e:
            print(f"Error processing scan {scan_path}: {e}")
            planes = torch.zeros(self.num_planes, self.grid_size, self.grid_size)
            lidar_coords = torch.zeros(self.num_planes, 3, self.grid_size, self.grid_size)
            delta_coords = torch.zeros(self.num_planes * 3, self.grid_size, self.grid_size)
            valid_mask = torch.zeros(self.num_planes, self.grid_size, self.grid_size)

        # ----- Compute return pose -----
        if self.augmentor is not None:
            mean_t, _ = np.loadtxt(str(self.oxford_root / 'Oxford_pose_stats.txt'))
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
            'planes': planes,                                      # [num_planes, H, W]
            'delta_coords': delta_coords,                          # [num_planes*3, H, W]
            'lidar_coords': lidar_coords,                          # [num_planes, 3, H, W]
            'valid_mask': valid_mask,                               # [num_planes, H, W]
            'poses': torch.from_numpy(return_pose).float(),        # [6]
            'frame_id': index,
            'scan_path': scan_path,
        }


class PlaneTransform:
    """Simple augmentation for plane representations."""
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


def collate_oxford_batch_scr(batch):
    """
    Custom collate function for Oxford dataset in MB-Loc mode.
    All tensors have fixed size, so simple stacking works.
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
        'lidar_coords': lidar_coords,  # [B, num_planes, 3, H, W]
        'valid_mask': valid_mask,       # [B, num_planes, H, W]
        'poses': poses,                # [B, 6]
        'frame_id': frame_ids,
        'scan_path': scan_paths,
    }


def create_oxford_dataloaders(
    oxford_root: str = "/scratch/pydah/Radar_RobotCar",
    train_sequences: Optional[List[str]] = None,
    val_sequences: Optional[List[str]] = None,
    batch_size: int = 8,
    num_workers: int = 4,
    use_augmentation: bool = True,
    bounds_zyx: Optional[List[float]] = None,
    num_planes: int = 10,
    grid_size: int = 256,
    mode: str = 'scr',
    augment_val: bool = False,
) -> Tuple[DataLoader, DataLoader]:
    """
    Build training and validation DataLoaders for Oxford RobotCar.

    Args:
        oxford_root: Root directory of Oxford RobotCar dataset
        train_sequences: List of training sequence IDs (e.g., ['2019-01-11-14-02-26', ...])
        val_sequences: List of validation/test sequence IDs
        batch_size: Batch size for dataloaders
        num_workers: Number of worker processes
        use_augmentation: Whether to use data augmentation for training
        bounds_zyx: Optional bounds for point cloud filtering [z_min, z_max, y_min, y_max, x_min, x_max]; None disables filtering
        num_planes: Number of XY planes
        grid_size: Resolution of each plane
        mode: Only 'scr' mode is supported
        augment_val: Whether to also apply augmentation to validation set
    """
    train_transform = None
    if use_augmentation:
        train_transform = PlaneTransform(
            rotation_range=0.0,
            translation_range=0.0,
            noise_std=0.01,
            flip_prob=0.5,
        )

    train_dataset = OxfordDataset(
        oxford_root=oxford_root,
        sequence_ids=train_sequences,
        train=True,
        valid=False,
        augmentation=train_transform,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
        mode=mode,
    )

    val_transform = None
    if augment_val and use_augmentation:
        val_transform = PlaneTransform(
            rotation_range=0.0,
            translation_range=0.0,
            noise_std=0.01,
            flip_prob=0.5,
        )

    val_dataset = OxfordDataset(
        oxford_root=oxford_root,
        sequence_ids=val_sequences,
        train=False,
        valid=True,
        augmentation=val_transform,
        bounds_zyx=bounds_zyx,
        num_planes=num_planes,
        grid_size=grid_size,
        mode=mode,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=True,
        drop_last=True,
        collate_fn=collate_oxford_batch_scr,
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
        collate_fn=collate_oxford_batch_scr,
        prefetch_factor=2 if num_workers > 0 else None,
        persistent_workers=False,
    )

    return train_loader, val_loader
