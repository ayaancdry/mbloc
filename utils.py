#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

Training and evaluation helper utilities for MB-Loc. Imported by analysis scripts as needed.
"""


import torch
import torch.nn as nn
import numpy as np
from typing import Dict, List, Tuple
import math
import os
import sys
import importlib.util

# Import pose_util functions
current_dir = os.path.dirname(os.path.abspath(__file__))
pose_util_path = os.path.join(current_dir, 'pose_util.py')
if os.path.isfile(pose_util_path):
    spec = importlib.util.spec_from_file_location("pose_util", pose_util_path)
    pose_util = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(pose_util)
    qexp = pose_util.qexp
    qexp_t = pose_util.qexp_t
    quaternion_to_matrix = pose_util.quaternion_to_matrix
else:
    raise ImportError(f"Could not find pose_util.py at {pose_util_path}")

def chamfer_distance_numpy(A: np.ndarray, B: np.ndarray) -> float:
    """
    Compute Chamfer Distance between two point sets using NumPy/Scipy.

    Args:
        A: Array of shape [N, D]
        B: Array of shape [M, D]

    Returns:
        Chamfer distance (float): mean_{a in A} min_{b in B} ||a-b|| + mean_{b in B} min_{a in A} ||b-a||
    """
    # Import locally to avoid hard dependency unless used
    try:
        from scipy.spatial import cKDTree as KDTree  # faster KDTree implementation
    except Exception:
        from scipy.spatial import KDTree  # fallback if cKDTree unavailable

    tree_B = KDTree(B)
    dist_A, _ = tree_B.query(A)  # distances from A to nearest in B

    tree_A = KDTree(A)
    dist_B, _ = tree_A.query(B)  # distances from B to nearest in A

    return float(np.mean(dist_A) + np.mean(dist_B))

def chamfer_distance_torch(points_src: torch.Tensor, 
                           points_tgt: torch.Tensor, 
                           squared: bool = False) -> torch.Tensor:
    """
    Compute differentiable Chamfer Distance between two point clouds using PyTorch.

    Supports shapes [N, D] or batched [B, N, D] and [B, M, D].

    Args:
        points_src: Source points (float tensor)
        points_tgt: Target points (float tensor)
        squared: If True, return squared distances; otherwise Euclidean

    Returns:
        Scalar tensor: batch-averaged Chamfer distance
    """
    if points_src.dim() == 2:
        points_src = points_src.unsqueeze(0)
    if points_tgt.dim() == 2:
        points_tgt = points_tgt.unsqueeze(0)

    # [B, Ns, Nt] pairwise distances
    dists = torch.cdist(points_src, points_tgt, p=2)  # Euclidean distances

    # For each point, distance to nearest neighbor in the other set
    min_src, _ = dists.min(dim=2)  # [B, Ns]
    min_tgt, _ = dists.min(dim=1)  # [B, Nt]

    if squared:
        min_src = min_src.pow(2)
        min_tgt = min_tgt.pow(2)

    # Mean over points, then average over batch
    cd_batch = min_src.mean(dim=1) + min_tgt.mean(dim=1)  # [B]
    return cd_batch.mean()

class ChamferDistanceLoss(nn.Module):
    """
    PyTorch nn.Module for Chamfer Distance loss.
    """
    def __init__(self, squared: bool = False):
        super(ChamferDistanceLoss, self).__init__()
        self.squared = squared

    def forward(self, points_src: torch.Tensor, points_tgt: torch.Tensor) -> torch.Tensor:
        return chamfer_distance_torch(points_src, points_tgt, squared=self.squared)

def quaternion_xyzw_to_rotation_matrix(quat: torch.Tensor) -> torch.Tensor:
    """
    Convert quaternion in (x, y, z, w) format to rotation matrix.
    
    Args:
        quat: Quaternion tensor of shape [..., 4] or [4] in (x, y, z, w) order
        
    Returns:
        Rotation matrix tensor of shape [..., 3, 3] or [3, 3]
    """
    single = False
    if quat.dim() == 1:
        quat = quat.unsqueeze(0)
        single = True
    
    # Extract quaternion components (x, y, z, w)
    qx, qy, qz, qw = quat[..., 0], quat[..., 1], quat[..., 2], quat[..., 3]
    
    # Normalize quaternion
    norm = torch.sqrt(qx**2 + qy**2 + qz**2 + qw**2 + 1e-12)
    qx, qy, qz, qw = qx / norm, qy / norm, qz / norm, qw / norm
    
    # Convert to rotation matrix
    # R = [1-2(y^2+z^2)   2(xy-wz)     2(xz+wy)    ]
    #     [2(xy+wz)       1-2(x^2+z^2) 2(yz-wx)    ]
    #     [2(xz-wy)       2(yz+wx)     1-2(x^2+y^2)]
    
    xx, yy, zz = qx * qx, qy * qy, qz * qz
    xy, xz, yz = qx * qy, qx * qz, qy * qz
    xw, yw, zw = qx * qw, qy * qw, qz * qw
    
    R = torch.stack([
        torch.stack([1 - 2 * (yy + zz), 2 * (xy - zw), 2 * (xz + yw)], dim=-1),
        torch.stack([2 * (xy + zw), 1 - 2 * (xx + zz), 2 * (yz - xw)], dim=-1),
        torch.stack([2 * (xz - yw), 2 * (yz + xw), 1 - 2 * (xx + yy)], dim=-1),
    ], dim=-2)
    
    if single:
        return R[0]
    return R

def point_cloud_transformation_loss(
    points_src: torch.Tensor,
    points_tgt: torch.Tensor,
    pose_7dof: torch.Tensor,
    reduction: str = 'mean'
) -> torch.Tensor:
    """
    Transform source point cloud using 7DOF pose (translation + quaternion) and compute
    Euclidean distance loss between corresponding points.
    
    Args:
        points_src: Source point cloud tensor of shape [N, 3] or [B, N, 3]
        points_tgt: Target point cloud tensor of shape [N, 3] or [B, N, 3]
        pose_7dof: 7DOF pose tensor [7] or [B, 7] in format (tx, ty, tz, qx, qy, qz, qw)
        reduction: How to reduce the loss ('mean', 'sum', or 'none')
        
    Returns:
        Loss tensor (scalar if reduction='mean' or 'sum', [B, N] if reduction='none')
    """
    # Handle batching
    batch_mode = points_src.dim() == 3
    if not batch_mode:
        points_src = points_src.unsqueeze(0)
        points_tgt = points_tgt.unsqueeze(0)
        pose_7dof = pose_7dof.unsqueeze(0)
    
    batch_size = points_src.shape[0]
    device = points_src.device
    
    # Extract translation and quaternion from 7DOF pose
    translation = pose_7dof[:, :3]  # [B, 3] (tx, ty, tz)
    quaternion = pose_7dof[:, 3:]  # [B, 4] (qx, qy, qz, qw)
    
    # Convert quaternion to rotation matrix
    # quaternion_xyzw_to_rotation_matrix expects [..., 4]
    R = quaternion_xyzw_to_rotation_matrix(quaternion)  # [B, 3, 3]
    
    # Transform source point cloud: points_transformed = R @ points_src.T + t
    # points_src: [B, N, 3]
    # R: [B, 3, 3]
    # Translation: [B, 3] -> [B, 1, 3] for broadcasting
    points_src_T = points_src.transpose(-1, -2)  # [B, 3, N]
    points_transformed_T = torch.bmm(R, points_src_T)  # [B, 3, N]
    points_transformed = points_transformed_T.transpose(-1, -2)  # [B, N, 3]
    points_transformed = points_transformed + translation.unsqueeze(1)  # [B, N, 3]
    
    # Compute Euclidean distance between corresponding points
    # points_transformed: [B, N, 3]
    # points_tgt: [B, N, 3]
    distances = torch.norm(points_transformed - points_tgt, dim=-1)  # [B, N]
    
    # Mask out zero-padded points (points that are exactly at origin are likely padding)
    # Check if point is non-zero in any dimension
    valid_mask_src = (torch.norm(points_src, dim=-1) > 1e-6)  # [B, N]
    valid_mask_tgt = (torch.norm(points_tgt, dim=-1) > 1e-6)  # [B, N]
    valid_mask = valid_mask_src & valid_mask_tgt  # Both should be valid
    
    # Mask distances to only include valid points
    distances = distances * valid_mask.float()  # [B, N]
    num_valid = valid_mask.sum().float()  # Total number of valid points
    
    # Reduce loss
    if reduction == 'mean':
        if num_valid > 0:
            loss = distances.sum() / num_valid  # Mean over valid points only
        else:
            loss = distances.mean()  # Fallback if all points are invalid
    elif reduction == 'sum':
        loss = distances.sum()
    elif reduction == 'none':
        loss = distances
        # Remove batch dimension if input wasn't batched
        if not batch_mode:
            loss = loss.squeeze(0)
    else:
        raise ValueError(f"Invalid reduction: {reduction}. Must be 'mean', 'sum', or 'none'")
    
    return loss

class PointCloudTransformationLoss(nn.Module):
    """
    PyTorch nn.Module for point cloud transformation loss using 7DOF poses.
    
    This loss function:
    1. Takes a source point cloud, target point cloud, and predicted 7DOF pose
    2. Transforms the source point cloud using the predicted pose (rotation + translation)
    3. Computes Euclidean distance between corresponding points
    4. Returns the mean distance as loss
    
    Suitable for training pose estimation models where point clouds are available.
    """
    def __init__(self, reduction: str = 'mean'):
        """
        Initialize point cloud transformation loss.
        
        Args:
            reduction: How to reduce the loss ('mean', 'sum', or 'none')
                      'mean': Returns mean distance across all points (default)
                      'sum': Returns sum of all distances
                      'none': Returns per-point distances [B, N]
        """
        super(PointCloudTransformationLoss, self).__init__()
        self.reduction = reduction
    
    def forward(
        self,
        points_src: torch.Tensor,
        points_tgt: torch.Tensor,
        pose_7dof: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the loss function.
        
        Args:
            points_src: Source point cloud tensor of shape [B, N, 3]
            points_tgt: Target point cloud tensor of shape [B, N, 3]
            pose_7dof: Predicted 7DOF pose tensor [B, 7] in format (tx, ty, tz, qx, qy, qz, qw)
            
        Returns:
            Loss tensor (scalar if reduction='mean' or 'sum', [B, N] if reduction='none')
        """
        return point_cloud_transformation_loss(
            points_src=points_src,
            points_tgt=points_tgt,
            pose_7dof=pose_7dof,
            reduction=self.reduction
        )

class AtLocCriterion(nn.Module):
    """
    AtLoc loss function for pose prediction.
    Combines translation and quaternion losses with learnable weighting parameters.
    
    The loss uses exponential weighting: exp(-sax) * translation_loss + sax + 
    exp(-saq) * quaternion_loss + saq, where sax and saq are learnable parameters.
    """
    def __init__(self, t_loss_fn=nn.L1Loss(), q_loss_fn=nn.L1Loss(), sax=0.0, saq=0.0, learn_beta=False):
        """
        Initialize AtLoc criterion.
        
        Args:
            t_loss_fn: Loss function for translation (default: L1Loss)
            q_loss_fn: Loss function for quaternion (default: L1Loss)
            sax: Initial value for translation weight parameter (default: 0.0)
            saq: Initial value for quaternion weight parameter (default: 0.0)
            learn_beta: Whether to make sax and saq learnable (default: False)
        """
        super(AtLocCriterion, self).__init__()
        self.t_loss_fn = t_loss_fn
        self.q_loss_fn = q_loss_fn
        self.sax = nn.Parameter(torch.Tensor([sax]), requires_grad=learn_beta)
        self.saq = nn.Parameter(torch.Tensor([saq]), requires_grad=learn_beta)

    def forward(self, pred, targ):
        """
        Compute AtLoc loss.
        
        Args:
            pred: Predicted poses [B, 6] or [B, 7] in format (tx, ty, tz, ...)
                  For 6DOF: (tx, ty, tz, log_qx, log_qy, log_qz)
                  For 7DOF: (tx, ty, tz, qx, qy, qz, qw)
            targ: Target poses [B, 6] or [B, 7] in same format as pred
            
        Returns:
            Scalar loss tensor
        """
        loss = (torch.exp(-self.sax) * self.t_loss_fn(pred[:, :3], targ[:, :3]) + self.sax + \
               torch.exp(-self.saq) * self.q_loss_fn(pred[:, 3:], targ[:, 3:]) + self.saq)#/(torch.exp(-self.sax) + torch.exp(-self.saq))
        return loss

def log_quaternion_point_cloud_loss(
    points_gt: torch.Tensor,
    points_gt_transformed: torch.Tensor,
    translation: torch.Tensor,
    log_quaternion: torch.Tensor,
    reduction: str = 'mean',
    loss_type: str = 'l2'
) -> torch.Tensor:
    """
    Compute L1 or L2 loss between transformed point cloud and ground truth transformed point cloud.
    Uses log-quaternion representation and functions from pose_util.py.
    Uses qexp_t (PyTorch version) to maintain gradients.
    
    Args:
        points_gt: Ground truth point cloud tensor of shape [B, N, 3] or [N, 3]
        points_gt_transformed: Ground truth transformed point cloud tensor of shape [B, N, 3] or [N, 3]
        translation: Translation tensor of shape [B, 3] or [3] (tx, ty, tz)
        log_quaternion: Log-quaternion tensor of shape [B, 3] or [3] (log_qx, log_qy, log_qz)
        reduction: How to reduce the loss ('mean', 'sum', or 'none')
        loss_type: Type of loss to use ('l1' or 'l2'). 'l1' for Mean Absolute Error, 'l2' for Mean Squared Error (default)
        
    Returns:
        Loss tensor (scalar if reduction='mean' or 'sum', [B, N] if reduction='none')
    """
    # Handle batching
    batch_mode = points_gt.dim() == 3
    if not batch_mode:
        points_gt = points_gt.unsqueeze(0)
        points_gt_transformed = points_gt_transformed.unsqueeze(0)
        translation = translation.unsqueeze(0)
        log_quaternion = log_quaternion.unsqueeze(0)
    
    batch_size = points_gt.shape[0]
    device = points_gt.device
    
    # Convert log-quaternion to quaternion using qexp_t from pose_util (PyTorch version, maintains gradients)
    # log_quaternion: [B, 3]
    # qexp_t expects [B, 3] and returns [B, 4] with format [qw, qx, qy, qz] (real part first)
    quaternion = qexp_t(log_quaternion)  # [B, 4] (qw, qx, qy, qz)
    
    # Convert quaternion to rotation matrix using quaternion_to_matrix from pose_util
    # quaternion_to_matrix expects quaternions with real part last (..., 4)
    # qexp_t returns [B, 4] with format [qw, qx, qy, qz] (real part first)
    # But quaternion_to_matrix expects [..., 4] with format [qx, qy, qz, qw] (real part last)
    # We need to reorder to [qx, qy, qz, qw] for quaternion_to_matrix
    quaternion_reordered = torch.cat([quaternion[:, 1:], quaternion[:, :1]], dim=1)  # [B, 4] -> [qx, qy, qz, qw]
    R = quaternion_to_matrix(quaternion_reordered)  # [B, 3, 3]
    
    # Apply transformation: R @ points_gt.T + T
    # points_gt: [B, N, 3]
    # R: [B, 3, 3]
    # translation: [B, 3] -> [B, 1, 3] for broadcasting
    points_gt_T = points_gt.transpose(-1, -2)  # [B, 3, N]
    points_transformed_T = torch.bmm(R, points_gt_T)  # [B, 3, N]
    points_transformed = points_transformed_T.transpose(-1, -2)  # [B, N, 3]
    points_transformed = points_transformed + translation.unsqueeze(1)  # [B, N, 3]
    
    # Compute loss between transformed points and ground truth transformed points
    # points_transformed: [B, N, 3]
    # points_gt_transformed: [B, N, 3]
    if loss_type.lower() == 'l1':
        # L1 loss (Mean Absolute Error)
        abs_diff = torch.abs(points_transformed - points_gt_transformed)  # [B, N, 3]
        error_per_point = torch.sum(abs_diff, dim=-1)  # [B, N] - sum over x, y, z
        # Scale by 1e-2 to prevent gradient explosion (mean over 30k points already applied)
        error_per_point = error_per_point 
    elif loss_type.lower() == 'l2':
        # L2 loss (Mean Squared Error)
        squared_diff = (points_transformed - points_gt_transformed) ** 2  # [B, N, 3]
        error_per_point = torch.sum(squared_diff, dim=-1)  # [B, N] - sum over x, y, z
        # Scale by 1e-3 to prevent gradient explosion (squared values are larger, mean over 30k already applied)
        error_per_point = error_per_point 
    else:
        raise ValueError(f"Invalid loss_type: {loss_type}. Must be 'l1' or 'l2'")
    
    # Mask out zero-padded points (points that are exactly at origin are likely padding)
    valid_mask_gt = (torch.norm(points_gt, dim=-1) > 1e-6)  # [B, N]
    valid_mask_gt_transformed = (torch.norm(points_gt_transformed, dim=-1) > 1e-6)  # [B, N]
    valid_mask = valid_mask_gt & valid_mask_gt_transformed  # Both should be valid
    
    # Mask error to only include valid points
    error_per_point = error_per_point * valid_mask.float()  # [B, N]
    num_valid = valid_mask.sum().float()  # Total number of valid points
    
    # Reduce loss
    if reduction == 'mean':
        if num_valid > 0:
            # Mean over all valid points: sum all errors and divide by number of valid points
            loss = (error_per_point.sum() / num_valid) 
        else:
            loss = error_per_point.mean()  # Fallback if all points are invalid
    elif reduction == 'sum':
        loss = error_per_point.sum()
    elif reduction == 'none':
        loss = error_per_point
        # Remove batch dimension if input wasn't batched
        if not batch_mode:
            loss = loss.squeeze(0)
    else:
        raise ValueError(f"Invalid reduction: {reduction}. Must be 'mean', 'sum', or 'none'")
    
    return loss

class LogQuaternionPointCloudLoss(nn.Module):
    """
    PyTorch nn.Module for point cloud transformation loss using log-quaternion representation.
    
    This loss function:
    1. Takes ground truth point cloud, ground truth transformed point cloud, translation, and log-quaternion
    2. Converts log-quaternion to quaternion using qexp_t from pose_util.py (PyTorch version, maintains gradients)
    3. Converts quaternion to rotation matrix using quaternion_to_matrix from pose_util.py
    4. Transforms the ground truth point cloud using R @ points + T
    5. Computes L1 or L2 loss between transformed point cloud and ground truth transformed point cloud
    
    Uses qexp_t (PyTorch tensor version) which maintains gradient flow for training.
    
    Suitable for training pose estimation models with log-quaternion representation.
    """
    def __init__(self, reduction: str = 'mean', loss_type: str = 'l2'):
        """
        Initialize log-quaternion point cloud transformation loss.
        
        Args:
            reduction: How to reduce the loss ('mean', 'sum', or 'none')
                      'mean': Returns mean loss across all points (default)
                      'sum': Returns sum of all loss values
                      'none': Returns per-point loss [B, N]
            loss_type: Type of loss to use ('l1' or 'l2')
                      'l1': Mean Absolute Error (L1 loss)
                      'l2': Mean Squared Error (L2 loss, default)
        """
        super(LogQuaternionPointCloudLoss, self).__init__()
        self.reduction = reduction
        self.loss_type = loss_type.lower()
        if self.loss_type not in ['l1', 'l2']:
            raise ValueError(f"Invalid loss_type: {loss_type}. Must be 'l1' or 'l2'")
    
    def forward(
        self,
        points_gt: torch.Tensor,
        points_gt_transformed: torch.Tensor,
        translation: torch.Tensor,
        log_quaternion: torch.Tensor
    ) -> torch.Tensor:
        """
        Forward pass of the loss function.
        
        Args:
            points_gt: Ground truth point cloud tensor of shape [B, N, 3] or [N, 3]
            points_gt_transformed: Ground truth transformed point cloud tensor of shape [B, N, 3] or [N, 3]
            translation: Translation tensor of shape [B, 3] or [3] (tx, ty, tz)
            log_quaternion: Log-quaternion tensor of shape [B, 3] or [3] (log_qx, log_qy, log_qz)
            
        Returns:
            Loss tensor (scalar if reduction='mean' or 'sum', [B, N] if reduction='none')
        """
        return log_quaternion_point_cloud_loss(
            points_gt=points_gt,
            points_gt_transformed=points_gt_transformed,
            translation=translation,
            log_quaternion=log_quaternion,
            reduction=self.reduction,
            loss_type=self.loss_type
        )

class PoseLoss(nn.Module):
    """
    Loss function for pose prediction combining translation and rotation errors.
    Works with 6DOF poses (3 translation + 3 rotation).
    Uses L1 loss (Mean Absolute Error) with standard deviation weights and 180/π weight for angles.
    """
    
    def __init__(self, 
                 translation_weight: float = 1.0,
                 rotation_weight: float = 1.0,
                 sequence_weight: float = 0.1,
                 use_std_weights: bool = True,
                 angle_weight: float = 180.0 / 3.14159265359):  # 180/π
        """
        Initialize pose loss function.
        
        Args:
            translation_weight: Weight for translation loss
            rotation_weight: Weight for rotation loss
            sequence_weight: Weight for sequence consistency loss
            use_std_weights: Whether to use standard deviation as weights
            angle_weight: Weight for angle conversion (180/π for radians to degrees)
        """
        super(PoseLoss, self).__init__()
        self.translation_weight = translation_weight
        self.rotation_weight = rotation_weight
        self.sequence_weight = sequence_weight
        self.use_std_weights = use_std_weights
        self.angle_weight = angle_weight
        
        # Load pose statistics for standard deviation weights
        if self.use_std_weights:
            self._load_pose_statistics()
    
    def _load_pose_statistics(self):
        """Load pose statistics from JSON file."""
        try:
            import json
            with open('pose_translation_stats.json', 'r') as f:
                stats = json.load(f)
            
            # Extract standard deviations for translation (x, y, z) from sequence 00 ONLY
            # Sequence 00 std: [142.02, 3.52, 130.77]
            seq00_std = stats['sequence_stats']['00']['std']
            self.translation_std = torch.tensor(seq00_std, dtype=torch.float32)
            
            # For rotation, we'll use a default std since we don't have rotation stats
            # You can modify this if you have rotation statistics
            self.rotation_std = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
            
            print(f"Loaded translation std weights from sequence 00: {self.translation_std}")
            print(f"Using rotation std weights: {self.rotation_std}")
            
        except Exception as e:
            print(f"Warning: Could not load pose statistics: {e}")
            print("Using default std weights (1.0)")
            self.translation_std = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
            self.rotation_std = torch.tensor([1.0, 1.0, 1.0], dtype=torch.float32)
    
    def forward(self, pred_poses: torch.Tensor, target_poses: torch.Tensor) -> torch.Tensor:
        """
        Compute pose loss with L1 loss, standard deviation weights and angle conversion.
        
        Args:
            pred_poses: Predicted poses [batch_size, 6] (6DOF)
            target_poses: Target poses [batch_size, 6] (6DOF)
            
        Returns:
            Total L1 loss
        """
        # Extract translation and rotation components
        pred_translation = pred_poses[:, :3]  # [batch_size, 3]
        target_translation = target_poses[:, :3]
        
        pred_rotation = pred_poses[:, 3:]  # [batch_size, 3] (Euler angles in radians)
        target_rotation = target_poses[:, 3:]
        
        # Move std weights to same device as predictions
        if self.use_std_weights:
            translation_std = self.translation_std.to(pred_poses.device)
            rotation_std = self.rotation_std.to(pred_poses.device)
        else:
            translation_std = torch.ones(3, device=pred_poses.device)
            rotation_std = torch.ones(3, device=pred_poses.device)
        
        # Translation loss with std weights
        translation_error = pred_translation - target_translation
        if self.use_std_weights:
            # Data is already normalized; multiply by std to unnormalize error
            translation_error_weighted = translation_error * translation_std.unsqueeze(0)
        else:
            translation_error_weighted = translation_error
        
        translation_loss = torch.mean(torch.abs(translation_error_weighted))
        
        # Rotation loss with std weights and angle conversion
        rotation_error = pred_rotation - target_rotation
        if self.use_std_weights:
            # Weight by inverse of standard deviation
            rotation_error_weighted = rotation_error * rotation_std.unsqueeze(0)
        else:
            rotation_error_weighted = rotation_error
        
        # Apply angle weight (180/π) to convert radians to degrees for loss calculation
        rotation_error_weighted = rotation_error_weighted * self.angle_weight
        rotation_loss = torch.mean(torch.abs(rotation_error_weighted))
        
        # Sequence consistency loss is not applicable for single frames
        sequence_loss = 0.0
        
        # Total loss
        total_loss = (self.translation_weight * translation_loss + 
                     self.rotation_weight * rotation_loss + 
                     self.sequence_weight * sequence_loss)
        
        return total_loss

def compute_pose_metrics(pred_poses: torch.Tensor, target_poses: torch.Tensor) -> Dict[str, List[float]]:
    """
    Compute pose evaluation metrics.
    
    Args:
        pred_poses: Predicted poses [batch_size, 6] (6DOF)
        target_poses: Target poses [batch_size, 6] (6DOF)
        
    Returns:
        Dictionary containing various metrics
    """
    metrics = {
        'translation_error': [],
        'rotation_error': []
    }
    
    batch_size = pred_poses.shape[0]
    
    for b in range(batch_size):
        pred_pose = pred_poses[b]
        target_pose = target_poses[b]
        
        # Translation error (Euclidean distance) in REAL METERS
        pred_trans = pred_pose[:3]
        target_trans = target_pose[:3]
        
        # Convert to real meters by unnormalizing (use sequence 00 std: [142.02, 3.52, 130.77])
        translation_std = torch.tensor([142.02, 3.52, 130.77], device=pred_trans.device)
        trans_error = torch.norm((pred_trans - target_trans) * translation_std).item()
        
        metrics['translation_error'].append(trans_error)
        
        # Rotation error (angle difference between Euler angles)
        pred_rot = pred_pose[3:]  # [3] Euler angles
        target_rot = target_pose[3:]  # [3] Euler angles
        
        # Compute angle difference for each axis
        angle_diff = torch.abs(pred_rot - target_rot)
        # Handle angle wrapping (e.g., -π and π are the same)
        angle_diff = torch.min(angle_diff, 2 * math.pi - angle_diff)
        
        # Use L2 norm of angle differences as rotation error
        rot_error = torch.norm(angle_diff).item()
        metrics['rotation_error'].append(rot_error)
    
    return metrics

def pose_matrix_to_6dof(pose_matrix: torch.Tensor) -> torch.Tensor:
    """
    Convert 3x4 pose matrix to 6DOF representation.
    
    Args:
        pose_matrix: Pose matrix [3, 4] or [batch_size, 3, 4]
        
    Returns:
        6DOF pose [6] or [batch_size, 6] (3 translation + 3 rotation)
    """
    if pose_matrix.dim() == 2:
        # Single pose
        translation = pose_matrix[:, 3]  # [3]
        rotation_matrix = pose_matrix[:, :3]  # [3, 3]
        
        # Convert rotation matrix to Euler angles (ZYX order)
        # This is a simplified conversion - for production use, consider using proper quaternion conversion
        sy = torch.sqrt(rotation_matrix[0, 0] * rotation_matrix[0, 0] + rotation_matrix[1, 0] * rotation_matrix[1, 0])
        singular = sy < 1e-6
        
        if not singular:
            x = torch.atan2(rotation_matrix[2, 1], rotation_matrix[2, 2])
            y = torch.atan2(-rotation_matrix[2, 0], sy)
            z = torch.atan2(rotation_matrix[1, 0], rotation_matrix[0, 0])
        else:
            x = torch.atan2(-rotation_matrix[1, 2], rotation_matrix[1, 1])
            y = torch.atan2(-rotation_matrix[2, 0], sy)
            z = 0
        
        rotation = torch.stack([x, y, z])
        return torch.cat([translation, rotation])
    else:
        # Batch of poses
        batch_size = pose_matrix.shape[0]
        translations = pose_matrix[:, :, 3]  # [batch_size, 3]
        rotation_matrices = pose_matrix[:, :, :3]  # [batch_size, 3, 3]
        
        # Convert rotation matrices to Euler angles
        rotations = []
        for i in range(batch_size):
            R = rotation_matrices[i]
            sy = torch.sqrt(R[0, 0] * R[0, 0] + R[1, 0] * R[1, 0])
            singular = sy < 1e-6
            
            if not singular:
                x = torch.atan2(R[2, 1], R[2, 2])
                y = torch.atan2(-R[2, 0], sy)
                z = torch.atan2(R[1, 0], R[0, 0])
            else:
                x = torch.atan2(-R[1, 2], R[1, 1])
                y = torch.atan2(-R[2, 0], sy)
                z = 0
            
            rotations.append(torch.stack([x, y, z]))
        
        rotations = torch.stack(rotations)  # [batch_size, 3]
        return torch.cat([translations, rotations], dim=1)  # [batch_size, 6]

def pose_6dof_to_matrix(pose_6dof: torch.Tensor) -> torch.Tensor:
    """
    Convert 6DOF pose to 3x4 pose matrix.
    
    Args:
        pose_6dof: 6DOF pose [6] or [batch_size, 6] (3 translation + 3 rotation)
        
    Returns:
        Pose matrix [3, 4] or [batch_size, 3, 4]
    """
    if pose_6dof.dim() == 1:
        # Single pose
        translation = pose_6dof[:3]  # [3]
        rotation_euler = pose_6dof[3:]  # [3] (roll, pitch, yaw)
        
        # Convert Euler angles to rotation matrix (ZYX order)
        x, y, z = rotation_euler[0], rotation_euler[1], rotation_euler[2]
        
        # Rotation matrices for each axis
        Rx = torch.tensor([[1, 0, 0],
                          [0, torch.cos(x), -torch.sin(x)],
                          [0, torch.sin(x), torch.cos(x)]], device=pose_6dof.device, dtype=pose_6dof.dtype)
        
        Ry = torch.tensor([[torch.cos(y), 0, torch.sin(y)],
                          [0, 1, 0],
                          [-torch.sin(y), 0, torch.cos(y)]], device=pose_6dof.device, dtype=pose_6dof.dtype)
        
        Rz = torch.tensor([[torch.cos(z), -torch.sin(z), 0],
                          [torch.sin(z), torch.cos(z), 0],
                          [0, 0, 1]], device=pose_6dof.device, dtype=pose_6dof.dtype)
        
        # Combined rotation matrix
        R = torch.mm(torch.mm(Rz, Ry), Rx)
        
        # Create 3x4 pose matrix
        pose_matrix = torch.cat([R, translation.unsqueeze(1)], dim=1)
        return pose_matrix
    else:
        # Batch of poses
        batch_size = pose_6dof.shape[0]
        translations = pose_6dof[:, :3]  # [batch_size, 3]
        rotation_eulers = pose_6dof[:, 3:]  # [batch_size, 3]
        
        pose_matrices = []
        for i in range(batch_size):
            translation = translations[i]
            x, y, z = rotation_eulers[i, 0], rotation_eulers[i, 1], rotation_eulers[i, 2]
            
            # Rotation matrices for each axis
            Rx = torch.tensor([[1, 0, 0],
                              [0, torch.cos(x), -torch.sin(x)],
                              [0, torch.sin(x), torch.cos(x)]], device=pose_6dof.device, dtype=pose_6dof.dtype)
            
            Ry = torch.tensor([[torch.cos(y), 0, torch.sin(y)],
                              [0, 1, 0],
                              [-torch.sin(y), 0, torch.cos(y)]], device=pose_6dof.device, dtype=pose_6dof.dtype)
            
            Rz = torch.tensor([[torch.cos(z), -torch.sin(z), 0],
                              [torch.sin(z), torch.cos(z), 0],
                              [0, 0, 1]], device=pose_6dof.device, dtype=pose_6dof.dtype)
            
            # Combined rotation matrix
            R = torch.mm(torch.mm(Rz, Ry), Rx)
            
            # Create 3x4 pose matrix
            pose_matrix = torch.cat([R, translation.unsqueeze(1)], dim=1)
            pose_matrices.append(pose_matrix)
        
        return torch.stack(pose_matrices)  # [batch_size, 3, 4]

def pose_to_transformation_matrix(pose: torch.Tensor) -> torch.Tensor:
    """
    Convert pose to 4x4 transformation matrix.
    
    Args:
        pose: Pose tensor [3, 4] or [batch_size, 3, 4]
        
    Returns:
        Transformation matrix [4, 4] or [batch_size, 4, 4]
    """
    if pose.dim() == 2:
        # Single pose
        T = torch.eye(4, device=pose.device, dtype=pose.dtype)
        T[:3, :] = pose
        return T
    else:
        # Batch of poses
        batch_size = pose.shape[0]
        T = torch.eye(4, device=pose.device, dtype=pose.dtype).unsqueeze(0).repeat(batch_size, 1, 1)
        T[:, :3, :] = pose
        return T

def transformation_matrix_to_pose(T: torch.Tensor) -> torch.Tensor:
    """
    Convert 4x4 transformation matrix to pose.
    
    Args:
        T: Transformation matrix [4, 4] or [batch_size, 4, 4]
        
    Returns:
        Pose tensor [3, 4] or [batch_size, 3, 4]
    """
    if T.dim() == 2:
        # Single transformation matrix
        return T[:3, :]
    else:
        # Batch of transformation matrices
        return T[:, :3, :]

def rotation_matrix_to_quaternion(R: torch.Tensor) -> torch.Tensor:
    """
    Convert rotation matrix/matrices to unit quaternions (w, x, y, z).

    Args:
        R: [..., 3, 3] rotation matrix or [3, 3]

    Returns:
        Quaternion tensor of shape [..., 4] or [4] in (w, x, y, z) order.
    """
    single = False
    if R.dim() == 2:
        R = R.unsqueeze(0)
        single = True

    trace = R[..., 0, 0] + R[..., 1, 1] + R[..., 2, 2]

    qw = torch.empty_like(trace)
    qx = torch.empty_like(trace)
    qy = torch.empty_like(trace)
    qz = torch.empty_like(trace)

    cond0 = trace > 0

    # Case 0: trace positive
    s0 = torch.sqrt(trace[cond0] + 1.0) * 2  # s = 4*qw
    qw[cond0] = 0.25 * s0
    qx[cond0] = (R[cond0, 2, 1] - R[cond0, 1, 2]) / s0
    qy[cond0] = (R[cond0, 0, 2] - R[cond0, 2, 0]) / s0
    qz[cond0] = (R[cond0, 1, 0] - R[cond0, 0, 1]) / s0

    # Remaining cases where trace <= 0
    cond1 = (~cond0) & (R[..., 0, 0] > R[..., 1, 1]) & (R[..., 0, 0] > R[..., 2, 2])
    s1 = torch.sqrt(1.0 + R[cond1, 0, 0] - R[cond1, 1, 1] - R[cond1, 2, 2]) * 2
    qw[cond1] = (R[cond1, 2, 1] - R[cond1, 1, 2]) / s1
    qx[cond1] = 0.25 * s1
    qy[cond1] = (R[cond1, 0, 1] + R[cond1, 1, 0]) / s1
    qz[cond1] = (R[cond1, 0, 2] + R[cond1, 2, 0]) / s1

    cond2 = (~cond0) & (~cond1) & (R[..., 1, 1] > R[..., 2, 2])
    s2 = torch.sqrt(1.0 + R[cond2, 1, 1] - R[cond2, 0, 0] - R[cond2, 2, 2]) * 2
    qw[cond2] = (R[cond2, 0, 2] - R[cond2, 2, 0]) / s2
    qx[cond2] = (R[cond2, 0, 1] + R[cond2, 1, 0]) / s2
    qy[cond2] = 0.25 * s2
    qz[cond2] = (R[cond2, 1, 2] + R[cond2, 2, 1]) / s2

    cond3 = (~cond0) & (~cond1) & (~cond2)
    s3 = torch.sqrt(1.0 + R[cond3, 2, 2] - R[cond3, 0, 0] - R[cond3, 1, 1]) * 2
    qw[cond3] = (R[cond3, 1, 0] - R[cond3, 0, 1]) / s3
    qx[cond3] = (R[cond3, 0, 2] + R[cond3, 2, 0]) / s3
    qy[cond3] = (R[cond3, 1, 2] + R[cond3, 2, 1]) / s3
    qz[cond3] = 0.25 * s3

    quat = torch.stack([qw, qx, qy, qz], dim=-1)
    # Normalize to guard against numerical drift
    quat = quat / torch.clamp(quat.norm(dim=-1, keepdim=True), min=1e-12)

    if single:
        return quat[0]
    return quat

def transformation_matrix_to_tq(T: torch.Tensor) -> torch.Tensor:
    """
    Convert a transformation matrix to [tx, ty, tz, qw, qx, qy, qz].

    Supports [3,4] or [4,4] or batched [..., 3, 4]/[..., 4, 4].

    Args:
        T: Transformation matrix tensor

    Returns:
        Vector of shape [7] or [..., 7] with translation + quaternion (w, x, y, z).
    """
    if T.dim() == 2:
        # Single matrix
        if T.shape == (4, 4):
            R = T[:3, :3]
            t = T[:3, 3]
        elif T.shape == (3, 4):
            R = T[:, :3]
            t = T[:, 3]
        else:
            raise ValueError("Expected T of shape [3,4] or [4,4]")
        q = rotation_matrix_to_quaternion(R)
        return torch.cat([t, q], dim=0)
    else:
        # Batched
        if T.shape[-2:] == (4, 4):
            R = T[..., :3, :3]
            t = T[..., :3, 3]
        elif T.shape[-2:] == (3, 4):
            R = T[..., :3, :3]
            t = T[..., :3, 3]
        else:
            raise ValueError("Expected T of shape [...,3,4] or [...,4,4]")
        q = rotation_matrix_to_quaternion(R)
        return torch.cat([t, q], dim=-1)

def compute_relative_poses(poses: torch.Tensor) -> torch.Tensor:
    """
    Compute relative poses between consecutive frames.
    For single frame processing, this function is not applicable.
    
    Args:
        poses: Absolute poses [batch_size, 3, 4]
        
    Returns:
        Empty tensor since relative poses don't apply to single frames
    """
    # For single frame processing, relative poses are not applicable
    # Return empty tensor with appropriate shape
    batch_size = poses.shape[0]
    return torch.empty(batch_size, 0, 3, 4, device=poses.device, dtype=poses.dtype)

def save_checkpoint(filepath: str, 
                   model: nn.Module, 
                   optimizer: torch.optim.Optimizer,
                   scheduler: torch.optim.lr_scheduler._LRScheduler,
                   epoch: int, 
                   val_loss: float, 
                   config: Dict,
                   best_val_loss: float = None,
                   train_losses: List[float] = None,
                   val_losses: List[float] = None,
                   atloc_criterion: nn.Module = None):
    """
    Save training checkpoint.
    
    Args:
        filepath: Path to save checkpoint
        model: Model to save
        optimizer: Optimizer state
        scheduler: Scheduler state
        epoch: Current epoch
        val_loss: Current validation loss
        config: Training configuration
        best_val_loss: Best validation loss so far
        train_losses: List of training losses
        val_losses: List of validation losses
        atloc_criterion: AtLocCriterion module to save (optional)
    """
    checkpoint = {
        'epoch': epoch,
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'val_loss': val_loss,
        'best_val_loss': best_val_loss if best_val_loss is not None else val_loss,
        'train_losses': train_losses if train_losses is not None else [],
        'val_losses': val_losses if val_losses is not None else [],
        'config': config
    }
    
    # Save AtLocCriterion state if provided
    if atloc_criterion is not None:
        checkpoint['atloc_criterion_state_dict'] = atloc_criterion.state_dict()
    
    torch.save(checkpoint, filepath)
    print(f"Checkpoint saved to {filepath}")

def load_checkpoint(filepath: str) -> Dict:
    """
    Load training checkpoint.
    
    Args:
        filepath: Path to checkpoint file
        
    Returns:
        Checkpoint dictionary
    """
    checkpoint = torch.load(filepath, map_location='cpu')
    print(f"Checkpoint loaded from {filepath}")
    return checkpoint

def compute_trajectory_metrics(pred_trajectory: np.ndarray, 
                              target_trajectory: np.ndarray) -> Dict[str, float]:
    """
    Compute trajectory-level metrics.
    
    Args:
        pred_trajectory: Predicted trajectory [N, 3] (x, y, z)
        target_trajectory: Target trajectory [N, 3] (x, y, z)
        
    Returns:
        Dictionary containing trajectory metrics
    """
    # Ensure same length
    min_len = min(len(pred_trajectory), len(target_trajectory))
    pred_traj = pred_trajectory[:min_len]
    target_traj = target_trajectory[:min_len]
    
    # Translation error at each timestep
    translation_errors = np.linalg.norm(pred_traj - target_traj, axis=1)
    
    # Average translation error
    avg_translation_error = np.mean(translation_errors)
    
    # Final translation error
    final_translation_error = translation_errors[-1]
    
    # Root mean square error
    rmse = np.sqrt(np.mean(translation_errors**2))
    
    # Maximum error
    max_error = np.max(translation_errors)
    
    return {
        'avg_translation_error': avg_translation_error,
        'final_translation_error': final_translation_error,
        'rmse': rmse,
        'max_error': max_error
    }

def visualize_trajectory(pred_trajectory: np.ndarray, 
                        target_trajectory: np.ndarray,
                        save_path: str = None):
    """
    Visualize predicted vs target trajectory.
    
    Args:
        pred_trajectory: Predicted trajectory [N, 3]
        target_trajectory: Target trajectory [N, 3]
        save_path: Path to save visualization
    """
    import matplotlib.pyplot as plt
    from mpl_toolkits.mplot3d import Axes3D
    
    fig = plt.figure(figsize=(12, 8))
    
    # 3D trajectory
    ax1 = fig.add_subplot(221, projection='3d')
    ax1.plot(target_trajectory[:, 0], target_trajectory[:, 1], target_trajectory[:, 2], 
             'b-', label='Ground Truth', linewidth=2)
    ax1.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], pred_trajectory[:, 2], 
             'r--', label='Predicted', linewidth=2)
    ax1.set_xlabel('X')
    ax1.set_ylabel('Y')
    ax1.set_zlabel('Z')
    ax1.legend()
    ax1.set_title('3D Trajectory')
    
    # XY plane
    ax2 = fig.add_subplot(222)
    ax2.plot(target_trajectory[:, 0], target_trajectory[:, 1], 'b-', label='Ground Truth', linewidth=2)
    ax2.plot(pred_trajectory[:, 0], pred_trajectory[:, 1], 'r--', label='Predicted', linewidth=2)
    ax2.set_xlabel('X')
    ax2.set_ylabel('Y')
    ax2.legend()
    ax2.set_title('XY Plane')
    ax2.axis('equal')
    
    # Translation error over time
    translation_errors = np.linalg.norm(pred_trajectory - target_trajectory, axis=1)
    ax3 = fig.add_subplot(223)
    ax3.plot(translation_errors, 'g-', linewidth=2)
    ax3.set_xlabel('Time Step')
    ax3.set_ylabel('Translation Error (m)')
    ax3.set_title('Translation Error Over Time')
    ax3.grid(True)
    
    # Cumulative error
    cumulative_error = np.cumsum(translation_errors)
    ax4 = fig.add_subplot(224)
    ax4.plot(cumulative_error, 'm-', linewidth=2)
    ax4.set_xlabel('Time Step')
    ax4.set_ylabel('Cumulative Error (m)')
    ax4.set_title('Cumulative Translation Error')
    ax4.grid(True)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"Trajectory visualization saved to {save_path}")
    
    plt.show()

if __name__ == "__main__":
    # Test utility functions
    print("Testing utility functions...")
    
    # Test pose loss with 6DOF poses
    pred_poses = torch.randn(2, 6)  # [batch_size, 6] (6DOF)
    target_poses = torch.randn(2, 6)
    
    loss_fn = PoseLoss()
    loss = loss_fn(pred_poses, target_poses)
    print(f"Pose loss: {loss.item():.6f}")
    
    # Test metrics
    metrics = compute_pose_metrics(pred_poses, target_poses)
    print(f"Translation error: {np.mean(metrics['translation_error']):.4f}")
    print(f"Rotation error: {np.mean(metrics['rotation_error']):.4f}")
    
    # Test pose conversion functions
    print("\nTesting pose conversion functions...")
    
    # Test 3x4 to 6DOF conversion
    pose_matrix = torch.randn(3, 4)
    pose_6dof = pose_matrix_to_6dof(pose_matrix)
    print(f"3x4 pose shape: {pose_matrix.shape}")
    print(f"6DOF pose shape: {pose_6dof.shape}")
    
    # Test 6DOF to 3x4 conversion
    pose_matrix_reconstructed = pose_6dof_to_matrix(pose_6dof)
    print(f"Reconstructed 3x4 pose shape: {pose_matrix_reconstructed.shape}")
    
    # Test batch conversion
    pose_matrices_batch = torch.randn(2, 3, 4)
    poses_6dof_batch = pose_matrix_to_6dof(pose_matrices_batch)
    print(f"Batch 3x4 poses shape: {pose_matrices_batch.shape}")
    print(f"Batch 6DOF poses shape: {poses_6dof_batch.shape}")
    
    print("Utility functions test completed!")
