#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

L1 and KL loss functions for MB-Loc. Usage: python src/loss.py
"""


import torch
import torch.nn as nn


class SceneCoordinateLoss(nn.Module):
    """
    L1 loss for per-pixel delta coordinates.
    Computes mean L1 error over valid pixels only.

    Per-pixel L1 coordinate loss:
    - Sum |pred - gt| over 3 coordinates per point
    - Average over valid points
    """
    def __init__(self):
        super(SceneCoordinateLoss, self).__init__()

    def forward(self, pred_delta, gt_delta, valid_mask):
        """
        Args:
            pred_delta: [B, num_planes*3, H, W] predicted delta coordinates
            gt_delta: [B, num_planes*3, H, W] ground truth delta coordinates
            valid_mask: [B, num_planes, H, W] mask for valid pixels (1 where point exists)
        Returns:
            loss: scalar L1 loss averaged over valid points
        """
        B, C, H, W = pred_delta.shape
        num_planes = C // 3

        pred_reshaped = pred_delta.view(B, num_planes, 3, H, W)
        gt_reshaped = gt_delta.view(B, num_planes, 3, H, W)

        diff_sum = torch.sum(torch.abs(pred_reshaped - gt_reshaped), dim=2)
        loss_map = valid_mask * diff_sum

        valid_count = valid_mask.sum() + 1e-9
        loss = loss_map.sum() / valid_count

        return loss


class KLDivergenceLoss(nn.Module):
    """
    KL Divergence Loss for spatial VAE latent space.
    Computes divergence between predicted N(mu, sigma^2) and standard normal N(0, I).
    """
    def __init__(self):
        super(KLDivergenceLoss, self).__init__()

    def forward(self, mu, sigma):
        """
        Args:
            mu: [B, C, H, W] mean tensor
            sigma: [B, C, H, W] standard deviation tensor (must be > 0)
        Returns:
            kl_loss: scalar loss normalized by tensor size
        """
        sigma_sq = sigma.pow(2)
        log_sigma_sq = torch.log(sigma_sq + 1e-8)

        kl_loss = -0.5 * torch.sum(1 + log_sigma_sq - mu.pow(2) - sigma_sq)
        return kl_loss / mu.numel()


class MBLocLoss(nn.Module):
    """
    Combined loss for MBLoc: L1 coordinate loss + optional KL divergence.
    """
    def __init__(self, use_kl_loss=True, kl_weight=0.01):
        super(MBLocLoss, self).__init__()
        self.node_loss = SceneCoordinateLoss()

        self.use_kl_loss = use_kl_loss
        self.kl_weight = kl_weight
        if use_kl_loss:
            self.kl_loss = KLDivergenceLoss()

    def forward(self, pred_delta, gt_delta, valid_mask, latents=None):
        node_loss = self.node_loss(pred_delta, gt_delta, valid_mask)
        loss_dict = {'l1_loss': node_loss.item()}
        total_loss = node_loss

        if self.use_kl_loss and latents is not None:
            kl = self.kl_loss(latents['mu'], latents['sigma'])
            loss_dict['kl_loss'] = kl.item()
            total_loss = total_loss + (self.kl_weight * kl)

        loss_dict['total_loss'] = total_loss.item()
        return total_loss, loss_dict


if __name__ == "__main__":
    B, num_planes, H, W = 2, 10, 64, 64

    pred_delta = torch.randn(B, num_planes * 3, H, W)
    gt_delta = torch.randn(B, num_planes * 3, H, W)
    valid_mask = (torch.rand(B, num_planes, H, W) > 0.5).float()
    latents = {
        'mu': torch.randn(B, 512, H // 32, W // 32),
        'sigma': torch.rand(B, 512, H // 32, W // 32) + 0.1,
    }

    criterion = SceneCoordinateLoss()
    loss = criterion(pred_delta, gt_delta, valid_mask)
    print(f"L1 Loss: {loss.item():.6f}")

    combined = MBLocLoss(use_kl_loss=True, kl_weight=0.01)
    loss2, loss_dict = combined(pred_delta, gt_delta, valid_mask, latents=latents)
    print(f"Combined Loss: {loss2.item():.6f}")
    print(f"  Loss dict: {loss_dict}")

    print("\nLoss functions test passed!")
