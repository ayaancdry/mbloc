#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

Plane projection and delta-coordinate encoding utilities. Imported by dataloaders and training code.
"""


import torch
import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D
import open3d as o3d
import os
from matplotlib.colors import ListedColormap, BoundaryNorm
# fallback for older matplotlib
try:
    import matplotlib.colormaps as cmaps
    get_cmap = cmaps.get_cmap
except ImportError:
    get_cmap = plt.get_cmap


def encode_planes_with_coordinates(bin_file_path, bounds_zyx, num_planes, grid_size, 
                                    rot_matrix=None, translation=None, device='cpu',
                                    points_xyz=None):
    """
    Encode point cloud to planes AND compute coordinate grids for MBLoc.
    
    This function computes both the plane representation and the per-pixel
    lidar/world coordinates needed for MB-Loc.
    
    Args:
        bin_file_path: path to .bin point cloud file
        bounds_zyx: [z_min, z_max, y_min, y_max, x_min, x_max] bounds
        num_planes: number of XY plane slices
        grid_size: resolution of each XY plane grid
        rot_matrix: [3, 3] rotation matrix for lidar->world (optional)
        translation: [3] translation vector for lidar->world (optional)
        device: 'cuda' or 'cpu'
    
    Returns:
        planes: [num_planes, grid_size, grid_size] depth planes
        lidar_coords: [num_planes, 3, grid_size, grid_size] lidar (x,y,z) per pixel
        world_coords: [num_planes, 3, grid_size, grid_size] world (x',y',z') per pixel
        valid_mask: [num_planes, grid_size, grid_size] validity mask (1=valid, 0=invalid)
        bounds_info: dict with z_bounds and xy_bounds
    """
    # Load point cloud
    # points = torch.from_numpy(np.fromfile(bin_file_path, dtype=np.float32).reshape(-1, 4))
    # xyz = points[:, :3].to(device)

    if points_xyz is not None:
        xyz = torch.from_numpy(points_xyz.astype(np.float32)).to(device)
    else:
        points = torch.from_numpy(np.fromfile(bin_file_path, dtype=np.float32).reshape(-1, 4))
        xyz = points[:, :3].to(device)
    
    # Apply bounds filtering
    if bounds_zyx is not None:
        z_min_bound, z_max_bound, y_min_bound, y_max_bound, x_min_bound, x_max_bound = bounds_zyx
        mask = ((xyz[:, 0] >= x_min_bound) & (xyz[:, 0] <= x_max_bound) &
                (xyz[:, 1] >= y_min_bound) & (xyz[:, 1] <= y_max_bound) &
                (xyz[:, 2] >= z_min_bound) & (xyz[:, 2] <= z_max_bound))
        xyz = xyz[mask]
    
    # Handle empty point cloud
    if xyz.shape[0] == 0:
        empty_planes = torch.zeros(num_planes, grid_size, grid_size)
        empty_coords = torch.zeros(num_planes, 3, grid_size, grid_size)
        empty_mask = torch.zeros(num_planes, grid_size, grid_size)
        return empty_planes, empty_coords, empty_coords, empty_mask, {
            'z_bounds': (0.0, 0.0), 'xy_bounds': (0.0, 0.0, 0.0, 0.0)
        }
    
    # Compute bounds from filtered points
    x_min, x_max = xyz[:, 0].min(), xyz[:, 0].max()
    y_min, y_max = xyz[:, 1].min(), xyz[:, 1].max()
    z_min, z_max = xyz[:, 2].min(), xyz[:, 2].max()
    
    z_range = z_max - z_min
    z_slice_width = z_range / num_planes
    
    # Compute plane indices for each point
    plane_indices = ((z_max - xyz[:, 2]) / (z_slice_width + 1e-8)).long()
    plane_indices = plane_indices.clamp(0, num_planes - 1)
    
    # Compute grid indices
    x_idx = ((xyz[:, 0] - x_min) / (x_max - x_min + 1e-8) * (grid_size - 1)).long()
    y_idx = ((xyz[:, 1] - y_min) / (y_max - y_min + 1e-8) * (grid_size - 1)).long()
    x_idx = x_idx.clamp(0, grid_size - 1)
    y_idx = y_idx.clamp(0, grid_size - 1)
    
    # Compute signed depth
    z_starts = z_max - (plane_indices.float() + 1) * z_slice_width
    signed_depth = xyz[:, 2] - z_starts + 0.01
    
    # Create flat indices for 3D tensor [plane, y, x]
    flat_indices = plane_indices * (grid_size * grid_size) + y_idx * grid_size + x_idx
    
    # Sort by |signed_depth| descending so smallest wins during scatter
    abs_depth = signed_depth.abs()
    sorted_order = abs_depth.argsort(descending=True)
    
    flat_indices_sorted = flat_indices[sorted_order]
    signed_depth_sorted = signed_depth[sorted_order]
    xyz_sorted = xyz[sorted_order]  # Keep track of actual coordinates
    
    # Initialize output tensors
    planes_flat = torch.zeros(num_planes * grid_size * grid_size, device=device)
    lidar_coords_flat = torch.zeros(num_planes * grid_size * grid_size, 3, device=device)
    valid_mask_flat = torch.zeros(num_planes * grid_size * grid_size, device=device)
    
    # Scatter depth values (last write wins = smallest abs depth)
    planes_flat.scatter_(0, flat_indices_sorted, signed_depth_sorted)
    
    # Scatter lidar coordinates - VECTORIZED (no Python loop)
    flat_indices_expanded = flat_indices_sorted.unsqueeze(1).expand(-1, 3)
    lidar_coords_flat.scatter_(0, flat_indices_expanded, xyz_sorted)
    
    # Mark valid pixels
    valid_mask_flat.scatter_(0, flat_indices_sorted, torch.ones_like(flat_indices_sorted, dtype=torch.float32))
    
    # Reshape to [num_planes, grid_size, grid_size]
    planes = planes_flat.view(num_planes, grid_size, grid_size)
    lidar_coords = lidar_coords_flat.view(num_planes, grid_size, grid_size, 3).permute(0, 3, 1, 2)
    valid_mask = valid_mask_flat.view(num_planes, grid_size, grid_size)
    
    # Compute world coordinates if transformation is provided
    if rot_matrix is not None and translation is not None:
        rot_matrix = torch.as_tensor(rot_matrix, dtype=torch.float32, device=device)
        translation = torch.as_tensor(translation, dtype=torch.float32, device=device)
        
        # Reshape for transformation: [num_planes, 3, H, W] -> [num_planes * H * W, 3]
        lidar_flat = lidar_coords.permute(0, 2, 3, 1).reshape(-1, 3)
        
        # Apply transformation: world = R @ lidar + t
        world_flat = (rot_matrix @ lidar_flat.T).T + translation.unsqueeze(0)
        
        # Reshape back: [num_planes * H * W, 3] -> [num_planes, 3, H, W]
        world_coords = world_flat.reshape(num_planes, grid_size, grid_size, 3).permute(0, 3, 1, 2)
    else:
        world_coords = torch.zeros_like(lidar_coords)
    
    # Move to CPU
    planes = planes.cpu()
    lidar_coords = lidar_coords.cpu()
    world_coords = world_coords.cpu()
    valid_mask = valid_mask.cpu()
    
    bounds_info = {
        'z_bounds': (z_min.cpu().item(), z_max.cpu().item()),
        'xy_bounds': (x_min.cpu().item(), x_max.cpu().item(), y_min.cpu().item(), y_max.cpu().item())
    }
    
    return planes, lidar_coords, world_coords, valid_mask, bounds_info


def compute_delta_coordinates(lidar_coords, world_coords, valid_mask):
    """
    Compute delta coordinates (world - lidar) for MBLoc training.
    
    Args:
        lidar_coords: [num_planes, 3, H, W] lidar coordinates
        world_coords: [num_planes, 3, H, W] world coordinates
        valid_mask: [num_planes, H, W] validity mask
    
    Returns:
        delta_coords: [num_planes*3, H, W] flattened delta coordinates
                      Channels 0,1,2 = (dx,dy,dz) for plane 0
                      Channels 3,4,5 = (dx,dy,dz) for plane 1, etc.
    """
    # Compute delta: world - lidar
    delta = world_coords - lidar_coords  # [num_planes, 3, H, W]
    
    # Apply mask (set invalid pixels to 0)
    mask_expanded = valid_mask.unsqueeze(1)  # [num_planes, 1, H, W]
    delta = delta * mask_expanded
    
    # Flatten to [num_planes*3, H, W]
    num_planes, _, H, W = delta.shape
    delta_flat = delta.reshape(num_planes * 3, H, W)
    
    return delta_flat




















# def apply_bounds_filter(xyz, labels, bounds_zyx):
#     """
#     Apply bounds filtering to point cloud coordinates and labels.
#     
#     Args:
#         xyz: torch tensor of shape (N, 3) with [x, y, z] coordinates
#         labels: torch tensor of shape (N,) with semantic labels
#         bounds_zyx: [z_min, z_max, y_min, y_max, x_min, x_max] for filtering points
#     
#     Returns:
#         filtered_xyz: torch tensor with only points within bounds
#         filtered_labels: torch tensor with labels for filtered points
#         mask: boolean mask indicating which points were kept
#     """
#     z_min_bound, z_max_bound, y_min_bound, y_max_bound, x_min_bound, x_max_bound = bounds_zyx
#     
#     # Create mask for points within bounds
#     mask = ((xyz[:, 0] >= x_min_bound) & (xyz[:, 0] <= x_max_bound) &
#             (xyz[:, 1] >= y_min_bound) & (xyz[:, 1] <= y_max_bound) &
#             (xyz[:, 2] >= z_min_bound) & (xyz[:, 2] <= z_max_bound))
#     
#     # Filter points and labels to only include those within bounds
#     filtered_xyz = xyz[mask]
#     filtered_labels = labels[mask]
#     '''
#     print(f"[planeProjection.py] Bounds filtering: {mask.sum().item()}/{len(mask)} points within bounds")
#     print(f"[planeProjection.py] Bounds: X[{x_min_bound:.1f}, {x_max_bound:.1f}], Y[{y_min_bound:.1f}, {y_max_bound:.1f}], Z[{z_min_bound:.1f}, {z_max_bound:.1f}]")
#     print(f"[planeProjection.py] Filtered points: {len(filtered_xyz)}")
#     print(f"[planeProjection.py] Filtered labels: {len(filtered_labels)}")
#     '''
#     return filtered_xyz, filtered_labels, mask

# =============================================================================
# ORIGINAL CPU VERSION (commented out - replaced by GPU version below)
# =============================================================================
# def encode_to_multi_xy_planes(bin_file_path, label_file_path=None, bounds_zyx=[-3, 1, -70.4, 70.4, -40, 40], num_planes=100, grid_size=GRID_SIZE):
#     """
#     Encode point cloud from .bin file into multiple XY planes (bird's-eye view slices).
#     Each plane stores the signed depth value of points relative to the slice center.
#     
#     Args:
#         bin_file_path: path to .bin point cloud file (NCLT/KITTI-360 format)
#         label_file_path: path to .label file (optional)
#         bounds_zyx: [z_min, z_max, y_min, y_max, x_min, x_max] for filtering points
#         num_planes: number of XY plane slices (10-50)
#         grid_size: resolution of each XY plane grid 
#     
#     Returns:
#         planes: list of tensors, each representing an XY plane
#         label_planes: list of tensors, each representing label plane (if labels provided)
#         z_bounds: (z_min, z_max) for reconstruction
#         xy_bounds: (x_min, x_max, y_min, y_max) for reconstruction
#     """
#     # Read point cloud as tensor (assuming KITTI format: x,y,z,intensity)
#     points = torch.from_numpy(np.fromfile(bin_file_path, dtype=np.float32).reshape(-1, 4))
#     xyz = points[:, :3]  # Extract x, y, z coordinates
#     
#     # Read labels if provided
#     labels = None
#     if label_file_path and os.path.exists(label_file_path):
#         labels = np.fromfile(label_file_path, dtype=np.uint32)
#         # Extract semantic ID using bitwise AND with 0xFFFF
#         labels = labels & 0xFFFF
#         labels = torch.from_numpy(labels.astype(np.int32))
#         '''
#         print(f"[planeProjection.py] Loaded {len(labels)} labels from {label_file_path}")
#         print(f"[planeProjection.py] Label range: {labels.min().item()} to {labels.max().item()}")
#         '''
#     # Apply bounds filtering
#     if bounds_zyx != None:
#         if labels is not None:
#             xyz, labels, mask = apply_bounds_filter(xyz, labels, bounds_zyx)
#         else:
#             # Create dummy labels for filtering
#             dummy_labels = torch.zeros(len(xyz), dtype=torch.long)
#             xyz, labels, mask = apply_bounds_filter(xyz, dummy_labels, bounds_zyx)
#             labels = None  # Reset to None since we don't have real labels
#     
#     # Store the overall bounds for correct reconstruction (using filtered points)
#     x_min, x_max = xyz[:, 0].min(), xyz[:, 0].max()
#     y_min, y_max = xyz[:, 1].min(), xyz[:, 1].max()
#     z_min, z_max = xyz[:, 2].min(), xyz[:, 2].max()
#     
#     z_slice_width = (z_max - z_min) / num_planes
#     
#     planes = []
#     label_planes = []
#     
#     for i in range(num_planes):
#         z_start = z_max - (i + 1) * z_slice_width  # Start from z_max
#         z_end = z_max - i * z_slice_width
#         
#         # Calculate the center of the current slice
#         z_center = (z_start + z_end) / 2
#         
#         # Filter points in current slice
#         mask = (xyz[:, 2] > z_start) & (xyz[:, 2] <= z_end)
#         slice_points = xyz[mask]
#         slice_labels = labels[mask] if labels is not None else None
#         
#         # Create XY grid for this slice
#         # Use a sentinel value to distinguish from valid 0 depth
#         grid = torch.full((grid_size, grid_size), fill_value=-99999.0)
#         
#         # Create label grid for this slice
#         # Use 19 as default label for unlabeled cells
#         label_grid = torch.full((grid_size, grid_size), fill_value=300, dtype=torch.long)
#         
#         if len(slice_points) > 0:
#             x, y = slice_points[:, 0], slice_points[:, 1]
#             z = slice_points[:, 2]
#             
#             # Normalize x and y coordinates to grid indices using overall bounds
#             x_idx = ((x - x_min) / (x_max - x_min + 1e-8) * (grid_size - 1)).long()
#             y_idx = ((y - y_min) / (y_max - y_min + 1e-8) * (grid_size - 1)).long()
#             
#             # Calculate the signed depth (distance to the slice center)
#             signed_depth = z - z_start + 0.01
#             
#             # Store the signed depth value and labels, handling multiple points in one cell
#             for j in range(len(x_idx)):
#                 current_signed_depth = signed_depth[j]
#                 current_x = x_idx[j]
#                 current_y = y_idx[j]
#                 
#                 # Check if this new point is closer to the z_center than the existing one
#                 if abs(current_signed_depth) < abs(grid[current_y, current_x]):
#                     grid[current_y, current_x] = current_signed_depth
#                     
#                     # Store the label for this point
#                     if slice_labels is not None:
#                         label_grid[current_y, current_x] = slice_labels[j]
#         
#         # Replace sentinel values with 0 for empty cells
#         grid[grid == -99999.0] = 0.0
#         
#         planes.append(grid)
#         label_planes.append(label_grid)
#     
#     if labels is not None:
#         return planes, label_planes, (z_min, z_max), (x_min, x_max, y_min, y_max)
#     else:
#         return planes, None, (z_min, z_max), (x_min, x_max, y_min, y_max)


# =============================================================================
# GPU-ACCELERATED VERSION (with CPU fallback for DataLoader workers)
# =============================================================================
# def encode_to_multi_xy_planes(bin_file_path, label_file_path=None, bounds_zyx=[-3, 1, -70.4, 70.4, -40, 40], 
#                                num_planes=100, grid_size=GRID_SIZE, device=None):
#     """
#     GPU-accelerated encoding of point cloud into multiple XY planes (bird's-eye view slices).
#     Each plane stores the signed depth value of points relative to the slice start.
#     
#     This version uses vectorized operations instead of Python loops for significant speedup.
#     Even on CPU, vectorized operations are ~10-50x faster than the original Python loop.
#     
#     The logic is EXACTLY the same as the original CPU version:
#     - Planes ordered from z_max (plane 0) to z_min (plane num_planes-1)
#     - For plane i: z_start = z_max - (i + 1) * z_slice_width
#     - Points in slice: z > z_start AND z <= z_end
#     - signed_depth = z - z_start + 0.01
#     - Keep point with smallest |signed_depth| in each cell
#     - Empty cells = 0.0
#     
#     Args:
#         bin_file_path: path to .bin point cloud file (NCLT/KITTI-360 format)
#         label_file_path: path to .label file (optional) - NOT supported in GPU version yet
#         bounds_zyx: [z_min, z_max, y_min, y_max, x_min, x_max] for filtering points
#         num_planes: number of XY plane slices
#         grid_size: resolution of each XY plane grid
#         device: 'cuda', 'cpu', or None (auto-detect; falls back to CPU if CUDA unavailable or fails)
#     
#     Returns:
#         planes: list of tensors, each representing an XY plane
#         label_planes: None (labels not supported in GPU version)
#         z_bounds: (z_min, z_max) for reconstruction
#         xy_bounds: (x_min, x_max, y_min, y_max) for reconstruction
#     """
#     # Auto-detect device if not specified
#     # Note: In DataLoader workers, CUDA may not work properly, so we catch errors and fall back to CPU
#     if device is None:
#         try:
#             if torch.cuda.is_available():
#                 # Try to use CUDA - this may fail in worker processes
#                 device = 'cuda'
#             else:
#                 device = 'cpu'
#         except:
#             device = 'cpu'
#     
#     try:
#         return _encode_to_multi_xy_planes_vectorized(bin_file_path, label_file_path, bounds_zyx, 
#                                                       num_planes, grid_size, device)
#     except RuntimeError as e:
#         # If CUDA fails (e.g., in DataLoader worker), fall back to CPU
#         if 'cuda' in str(e).lower() or 'CUDA' in str(e):
#             return _encode_to_multi_xy_planes_vectorized(bin_file_path, label_file_path, bounds_zyx, 
#                                                           num_planes, grid_size, 'cpu')
#         raise


# def _encode_to_multi_xy_planes_vectorized(bin_file_path, label_file_path, bounds_zyx, 
#                                            num_planes, grid_size, device):
#     """
#     Internal vectorized implementation of plane encoding.
#     Works on both CPU and GPU with identical logic.
#     """
#     # Step 1: Load point cloud (file I/O must be on CPU)
#     points = torch.from_numpy(np.fromfile(bin_file_path, dtype=np.float32).reshape(-1, 4))
#     xyz = points[:, :3].to(device)  # Move to target device
#     
#     # Step 2: Apply bounds filtering (vectorized)
#     if bounds_zyx is not None:
#         z_min_bound, z_max_bound, y_min_bound, y_max_bound, x_min_bound, x_max_bound = bounds_zyx
#         mask = ((xyz[:, 0] >= x_min_bound) & (xyz[:, 0] <= x_max_bound) &
#                 (xyz[:, 1] >= y_min_bound) & (xyz[:, 1] <= y_max_bound) &
#                 (xyz[:, 2] >= z_min_bound) & (xyz[:, 2] <= z_max_bound))
#         xyz = xyz[mask]
#     
#     # Handle empty point cloud
#     if xyz.shape[0] == 0:
#         empty_planes = [torch.zeros(grid_size, grid_size) for _ in range(num_planes)]
#         return empty_planes, None, (0.0, 0.0), (0.0, 0.0, 0.0, 0.0)
#     
#     # Step 3: Compute bounds (same as original)
#     x_min, x_max = xyz[:, 0].min(), xyz[:, 0].max()
#     y_min, y_max = xyz[:, 1].min(), xyz[:, 1].max()
#     z_min, z_max = xyz[:, 2].min(), xyz[:, 2].max()
#     
#     z_range = z_max - z_min
#     z_slice_width = z_range / num_planes
#     
#     # Step 4: Compute which plane each point belongs to (vectorized)
#     # Original logic: for plane i, z_start = z_max - (i+1)*z_slice_width, z_end = z_max - i*z_slice_width
#     # Points in slice: z > z_start AND z <= z_end
#     # Plane index formula: i = floor((z_max - z) / z_slice_width)
#     plane_indices = ((z_max - xyz[:, 2]) / (z_slice_width + 1e-8)).long()
#     plane_indices = plane_indices.clamp(0, num_planes - 1)
#     
#     # Step 5: Compute grid indices for all points (vectorized, same formula as original)
#     x_idx = ((xyz[:, 0] - x_min) / (x_max - x_min + 1e-8) * (grid_size - 1)).long()
#     y_idx = ((xyz[:, 1] - y_min) / (y_max - y_min + 1e-8) * (grid_size - 1)).long()
#     x_idx = x_idx.clamp(0, grid_size - 1)
#     y_idx = y_idx.clamp(0, grid_size - 1)
#     
#     # Step 6: Compute signed depth for each point (same formula as original)
#     # z_start = z_max - (plane_index + 1) * z_slice_width
#     z_starts = z_max - (plane_indices.float() + 1) * z_slice_width
#     signed_depth = xyz[:, 2] - z_starts + 0.01
#     
#     # Step 7: Create flat indices for 3D tensor [plane, y, x]
#     flat_indices = plane_indices * (grid_size * grid_size) + y_idx * grid_size + x_idx
#     
#     # Step 8: Handle "keep smallest |signed_depth|" logic
#     # Strategy: Sort by |signed_depth| descending, then scatter (last write wins = smallest abs)
#     abs_depth = signed_depth.abs()
#     sorted_order = abs_depth.argsort(descending=True)  # Largest abs first, smallest last
#     
#     flat_indices_sorted = flat_indices[sorted_order]
#     signed_depth_sorted = signed_depth[sorted_order]
#     
#     # Step 9: Create output tensor and scatter (last write wins)
#     planes_flat = torch.zeros(num_planes * grid_size * grid_size, device=device)
#     planes_flat.scatter_(0, flat_indices_sorted, signed_depth_sorted)
#     
#     # Step 10: Reshape to [num_planes, grid_size, grid_size] and convert to list
#     planes_tensor = planes_flat.view(num_planes, grid_size, grid_size)
#     
#     # Move to CPU and convert to list of tensors (for compatibility with original interface)
#     planes_cpu = planes_tensor.cpu()
#     planes = [planes_cpu[i] for i in range(num_planes)]
#     
#     # Return bounds as Python floats
#     z_bounds = (z_min.cpu().item(), z_max.cpu().item())
#     xy_bounds = (x_min.cpu().item(), x_max.cpu().item(), y_min.cpu().item(), y_max.cpu().item())
#     
#     return planes, None, z_bounds, xy_bounds


# def encode_to_multi_xy_planes_with_custom_sizes(bin_file_path, label_file_path=None, bounds_zyx=[-3, 1, -70.4, 70.4, -40, 40], 
#                                                num_planes_full=100, grid_size_full=GRID_SIZE,
#                                                num_planes_small=None, grid_size_small=None):
#     """
#     Encode point cloud from .bin file into multiple XY planes with both full-size and custom-sized versions.
#     
#     Args:
#         bin_file_path: path to .bin point cloud file (NCLT/KITTI-360 format)
#         label_file_path: path to .label file (optional)
#         bounds_zyx: [z_min, z_max, y_min, y_max, x_min, x_max] for filtering points
#         num_planes_full: number of XY plane slices for full-size version
#         grid_size_full: resolution of each XY plane grid for full-size version
#         num_planes_small: number of XY plane slices for small version (if None, uses num_planes_full)
#         grid_size_small: resolution of each XY plane grid for small version (if None, uses grid_size_full//2)
#     
#     Returns:
#         planes_full: list of tensors, each representing a full-size XY plane
#         planes_small: list of tensors, each representing a small XY plane
#         label_planes_full: list of tensors, each representing a full-size label plane
#         label_planes_small: list of tensors, each representing a small label plane
#         z_bounds: (z_min, z_max) for reconstruction
#         xy_bounds: (x_min, x_max, y_min, y_max) for reconstruction
#     """
#     # Set default values for small version
#     if num_planes_small is None:
#         num_planes_small = num_planes_full
#     if grid_size_small is None:
#         grid_size_small = grid_size_full // 2
#     
#     # Get full-size planes
#     planes_full, label_planes_full, z_bounds, xy_bounds = encode_to_multi_xy_planes(
#         bin_file_path, label_file_path, bounds_zyx, num_planes_full, grid_size_full
#     )
#     
#     # Get small planes with custom dimensions
#     planes_small, label_planes_small, _, _ = encode_to_multi_xy_planes(
#         bin_file_path, label_file_path, bounds_zyx, num_planes_small, grid_size_small
#     )
#     
#     return planes_full, planes_small, label_planes_full, label_planes_small, z_bounds, xy_bounds


# =============================================================================
# PLANE ENCODING AND DELTA COORDINATE FUNCTIONS
# =============================================================================




# def decode_multi_xy_planes_to_3d(planes, z_bounds, xy_bounds, grid_size=GRID_SIZE):
#     """
#     Re-project multi-XY plane representation back to 3D point cloud.
#     
#     Args:
#         planes: list of XY plane tensors, where each cell stores the signed depth from the slice center.
#         z_bounds: (z_min, z_max) from encoding
#         xy_bounds: (x_min, x_max, y_min, y_max) from encoding
#         grid_size: resolution of XY plane grids
#     
#     Returns:
#         points_3d: tensor of reconstructed 3D points
#     """
#     z_min, z_max = z_bounds
#     x_min, x_max, y_min, y_max = xy_bounds
#     num_planes = len(planes)
#     z_slice_width = (z_max - z_min) / num_planes
#     
#     all_points = []
#     
#     for i, plane in enumerate(planes):
#         # Calculate Z-coordinate of the slice center
#         z_start = z_max - (i + 1) * z_slice_width
#         z_end = z_max - i * z_slice_width
#         z_center = (z_start + z_end) / 2
#         
#         # Find occupied cells (where the value is not 0)
#         occupied = torch.nonzero(plane, as_tuple=True)
#         y_idx, x_idx = occupied
#         
#         if len(y_idx) > 0:
#             # Retrieve the signed depth value from the plane
#             signed_depth_values = plane[y_idx, x_idx]
#             
#             # Calculate the final Z-coordinate by adding the signed depth to the center
#             z_reconstructed = z_start + signed_depth_values - 0.01
#             
#             # Convert grid indices back to their original world coordinates using the bounds
#             x_reconstructed = x_min + x_idx.float() / (grid_size - 1) * (x_max - x_min)
#             y_reconstructed = y_min + y_idx.float() / (grid_size - 1) * (y_max - y_min)
#             
#             # Stack the coordinates
#             plane_points = torch.stack([x_reconstructed, y_reconstructed, z_reconstructed], dim=1)
#             all_points.append(plane_points)
#     
#     return torch.cat(all_points, dim=0) if all_points else torch.empty(0, 3)


# def plot_two_point_clouds(pcd1, pcd2):
#     """
#     Plots two Open3D point clouds in a single interactive visualization window.
#
#     This function sets different colors for each point cloud to make them
#     distinguishable and then uses the Open3D visualization utility to display
#     them together.
#
#     Args:
#         pcd1 (o3d.geometry.PointCloud): The first point cloud to plot.
#         pcd2 (o3d.geometry.PointCloud): The second point cloud to plot.
#     """
#     # Check if both point clouds have points before proceeding
#     if not pcd1.has_points() and not pcd2.has_points():
#         print("[planeProjection.py] Both point clouds are empty. Nothing to visualize.")
#         return
#     elif not pcd1.has_points():
#         print("[planeProjection.py] First point cloud is empty. Visualizing only the second one.")
#         o3d.visualization.draw_geometries([pcd2], window_name="Single Point Cloud")
#         return
#     elif not pcd2.has_points():
#         print("[planeProjection.py] Second point cloud is empty. Visualizing only the first one.")
#         o3d.visualization.draw_geometries([pcd1], window_name="Single Point Cloud")
#         return
#
#     # Assign different colors to make them distinguishable
#     # Set the first point cloud to blue
#     pcd1.paint_uniform_color([0, 0, 1])  # RGB color for blue
#
#     # Set the second point cloud to red
#     pcd2.paint_uniform_color([1, 0, 0])  # RGB color for red
#
#     # Create a list containing both point cloud objects
#     geometries_to_plot = [pcd1, pcd2]
#
#     # Visualize the list of geometries. Open3D will handle displaying them
#     # in the same window.
#     o3d.visualization.draw_geometries(geometries_to_plot, window_name="Two Point Clouds")
#
#     print("[planeProjection.py] Visualization window closed.")


# def plot_point_cloud_3d(points_tensor, title="3D Point Cloud", point_size=0.1, save_path="./point_cloud_3d.png"):
#     """
#     Plot 3D point cloud using matplotlib from PyTorch tensor.
#     
#     Args:
#         points_tensor: torch tensor of shape (N, 3) with [x, y, z] coordinates
#         title: plot title
#         point_size: size of plotted points
#     """
#     points = points_tensor.cpu().numpy()  # Convert to numpy for plotting
#     # pcd = o3d.geometry.PointCloud()
#     # pcd.points = o3d.utility.Vector3dVector(points)
#     # o3d.visualization.draw_geometries([pcd])
#     fig = plt.figure(figsize=(10, 8))
#     ax = fig.add_subplot(111, projection='3d')
#     
#     ax.scatter(points[:, 0], points[:, 1], points[:, 2], 
#                s=point_size, alpha=0.6, c='blue')
#     ax.set_xlabel('X'); ax.set_ylabel('Y'); ax.set_zlabel('Z')
#     ax.set_title(title)
#     plt.savefig(save_path, dpi=1000, bbox_inches='tight')
#     return fig, ax

# def save_point_cloud(points_tensor: torch.Tensor, out_path: str, color_rgb=(0.5, 0.5, 0.5)):
#     """
#     Save a point cloud (Nx3 torch tensor) to a .ply using Open3D.
#     If directory doesn't exist, it is created. Colors are optional (uniform).
#     """
#     points_np = points_tensor.detach().cpu().numpy().astype(np.float64)
#     pcd = o3d.geometry.PointCloud()
#     pcd.points = o3d.utility.Vector3dVector(points_np)
#
#     # Optional uniform color (0..1)
#     if color_rgb is not None:
#         colors = np.tile(np.array(color_rgb, dtype=np.float64), (points_np.shape[0], 1))
#         pcd.colors = o3d.utility.Vector3dVector(colors)
#
#     os.makedirs(os.path.dirname(out_path), exist_ok=True)
#     ok = o3d.io.write_point_cloud(out_path, pcd)
#     if not ok:
#         print(f"[planeProjection.py] [WARN] Failed to save point cloud: {out_path}")
#     else:
#         print(f"[planeProjection.py] [OK] Saved point cloud → {out_path}")

# def visualize_label_planes(label_planes, out_dir="./exports", max_planes_to_show=5):
#     """
#     Visualize each label plane as a separate image and save them.
#
#     Args:
#         label_planes (list[torch.Tensor or np.ndarray]): List of 2D label plane tensors or arrays.
#         out_dir (str): Output directory for saving images.
#         max_planes_to_show (int): Maximum number of planes to visualize and save.
#     """
#     os.makedirs(out_dir, exist_ok=True)
#
#     # Collect all unique labels across all planes
#     all_labels = torch.unique(torch.cat([plane.flatten() for plane in label_planes]))
#     n_labels = len(all_labels)
#
#     # Use a categorical colormap
#     cmap_base = get_cmap('tab20', n_labels+1)  # 20 distinct colors repeated if needed
#     cmap_custom = ListedColormap([cmap_base(i % cmap_base.N) for i in range(n_labels + 1)])
#
#     norm = BoundaryNorm(np.arange(-0.5, n_labels + 0.5), n_labels + 1)
#
#     # Number of planes to visualize
#     num_planes = min(len(label_planes), max_planes_to_show)
#     
#     # Loop through each plane and save as a separate image
#     for i in range(num_planes):
#         plane = label_planes[i]
#         if isinstance(plane, torch.Tensor):
#             plane = plane.cpu().numpy()
#
#         plt.figure(figsize=(6, 6))
#         im = plt.imshow(plane, cmap=cmap_custom, norm=norm)
#         plt.title(f'Label Plane {i}')
#         plt.xlabel('X Index')
#         plt.ylabel('Y Index')
#
#         # Discrete colorbar for labels
#         cbar = plt.colorbar(im, ticks=range(n_labels))
#         cbar.ax.set_yticklabels([str(int(l)) for l in all_labels])
#         cbar.set_label("Label ID")
#
#         # Save each plane individually
#         save_path = os.path.join(out_dir, f'label_plane_{i:02d}.png')
#         plt.savefig(save_path, dpi=150, bbox_inches='tight')
#         plt.close()
#
#         print(f"[planeProjection.py] Saved label plane {i} to {save_path}")

# if __name__ == "__main__":
#     # Note: Replace with a valid path to your .bin file
#     # bin_file = "/Users/shuhulhandoo/Material/velodyne/000000.bin"
#     #bin_file = '/scratch/p24cs0005/NCLT/2012-02-18/velodyne_left/1329600087811531.bin'
#     bin_file = '000000.bin'
#     label_file = '000000.label'  # Path to label file
#     
#     # Define bounds for filtering points: [z_min, z_max, y_min, y_max, x_min, x_max]
#     # These bounds will filter out points outside the specified range
#     bounds_zyx = [-4, 2, -40, 40, -70.4, 70.4]  # Adjust these values as needed
#     #bounds_zyx = None
#     # --- Step 1: Encode Point Cloud into all three plane types ---
#     
#     # 1. Encode into XY planes (bird's-eye view) with labels
#     xy_planes, xy_label_planes, z_bounds, xy_bounds = encode_to_multi_xy_planes(
#         bin_file, label_file_path=label_file, bounds_zyx=bounds_zyx, num_planes=30, grid_size=GRID_SIZE
#     )
#      
#     
#     # --- Step 2: Analyze Label Planes ---
#
#     if xy_label_planes is not None:
#         '''
#         print(f"\n[planeProjection.py] === Label Plane Analysis ===")
#         print(f"[planeProjection.py] Number of label planes: {len(xy_label_planes)}")
#         print(f"[planeProjection.py] Label plane shape: {xy_label_planes[0].shape}")
#         '''
#         # Analyze label distribution across all planes
#         all_labels = torch.cat([plane.flatten() for plane in xy_label_planes])
#         unique_labels, counts = torch.unique(all_labels, return_counts=True)
#
#         #print(f"\n[planeProjection.py] Label distribution:")
#         for label, count in zip(unique_labels, counts):
#             percentage = (count.float() / len(all_labels)) * 100
#             #print(f"[planeProjection.py] Label {label.item()}: {count.item()} pixels ({percentage:.2f}%)")
#
#         # Count labeled vs unlabeled cells
#         labeled_cells = (all_labels != 300).sum().item()
#         unlabeled_cells = (all_labels == 300).sum().item()
#         total_cells = len(all_labels)
#
#         #print(f"\n[planeProjection.py] Labeled cells: {labeled_cells} ({labeled_cells/total_cells*100:.2f}%)")
#         #print(f"[planeProjection.py] Unlabeled cells (label=300): {unlabeled_cells} ({unlabeled_cells/total_cells*100:.2f}%)")
#
#         # Save **all label planes in one .npy file**
#         out_dir = "./exports"
#         os.makedirs(out_dir, exist_ok=True)
#
#         # Stack planes into a single array of shape (num_planes, H, W)
#         stacked_label_planes = torch.stack(xy_label_planes).cpu().numpy()
#         np.save(os.path.join(out_dir, "all_label_planes_int16.npy"), stacked_label_planes.astype(np.int16))
#
#         #print(f"\n[planeProjection.py] Saved all {len(xy_label_planes)} label planes in one file → {out_dir}/all_label_planes.npy")
#
#         # Visualize label planes individually
#         #visualize_label_planes(xy_label_planes, out_dir=out_dir, max_planes_to_show=30)
#    
#     # --- Step 3: Decode XY planes into 3D Point Cloud ---
#     
#     reconstructed_xy = decode_multi_xy_planes_to_3d(xy_planes, z_bounds, xy_bounds, grid_size=GRID_SIZE)
#     xy_planes_np = [plane.cpu().numpy() if isinstance(plane, torch.Tensor) else plane for plane in xy_planes]
#
#     # Stack planes into a single 3D array: shape (num_planes, grid_size, grid_size)
#     xy_planes_stacked = np.stack(xy_planes_np, axis=0)
#     os.makedirs(out_dir, exist_ok=True)
#     np.save(os.path.join(out_dir, "all_xy_planes_flt16.npy"), xy_planes_stacked.astype(np.float16))
#
#     #print(f"[planeProjection.py] Saved {len(xy_planes_stacked)} XY planes to {out_dir}/all_xy_planes.npy")
#     
#     # --- Step 4: Plot the reconstructed point cloud and the original for comparison ---
#     
#     # Load and plot the original ground truth point cloud for comparison
#     original_points_tensor = torch.from_numpy(np.fromfile(bin_file, dtype=np.float32).reshape(-1, 4))[:, :3]
#     #print(f"\n[planeProjection.py] Reconstructed from XY planes: {reconstructed_xy.shape[0]} points.")
#     #print(f"[planeProjection.py] Original point cloud size: {original_points_tensor.shape[0]} points.")
#     
#     plot_two_point_clouds(
#         o3d.geometry.PointCloud(o3d.utility.Vector3dVector(reconstructed_xy.numpy())),
#         o3d.geometry.PointCloud(o3d.utility.Vector3dVector(original_points_tensor.numpy()))
#     )
#                         
#     # --- Step 5: Save clouds to disk (no GUI needed on server) ---
#     out_dir = "./exports"  # change if you want another folder
#     save_point_cloud(reconstructed_xy, os.path.join(out_dir, "reconstructed_xy.ply"), color_rgb=(0.0, 0.0, 1.0))  # blue
#     save_point_cloud(original_points_tensor, os.path.join(out_dir, "original.ply"), color_rgb=(1.0, 0.0, 0.0))  # red
