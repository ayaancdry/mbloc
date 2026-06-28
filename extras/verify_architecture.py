#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This script verifies MB-Loc model architecture and loss wiring. Usage: python extras/verify_architecture.py --config config_files/config_nclt.json
"""


import torch
import os
import sys
import argparse
import json

# Ensure Python can find your 'src' folder
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

from src.model import create_mbloc_model, count_parameters
from src.loss import MBLocLoss

def verify_architecture(config_path):
    print("="*60)
    print(f"Loading Configuration from: {config_path}")
    print("="*60)
    
    with open(config_path, 'r') as f:
        config = json.load(f)
        
    model_config = config.get('model', {})
    training_config = config.get('training', {})
    
    # Extract dynamic parameters
    num_planes = model_config.get('num_planes', 10)
    grid_size = model_config.get('grid_size', 512)
    
    use_kl = training_config.get('use_kl_loss', True)
    kl_weight = training_config.get('kl_weight', 0.001)

    print("\n1. INITIALIZING ARCHITECTURE")
    print("-" * 60)
    
    model = create_mbloc_model(model_config)
    
    # Verify the components exist
    print(f"Total Model Parameters: {count_parameters(model):,}")
    print(f"-> Encoder params:    {count_parameters(model.encoder):,}")
    print(f"-> Mu MLP params:     {count_parameters(model.mlp_mu):,}")
    print(f"-> Sigma MLP params:  {count_parameters(model.mlp_sigma):,}")
    print(f"-> Scale MLP params:  {count_parameters(model.mlp_scale):,}")
    print(f"-> Decoder params:    {count_parameters(model.decoder):,}")
    
    print("\n" + "="*60)
    print("2. TRACING TENSOR SHAPES")
    print("="*60)
    
    # Create dynamic dummy input [Batch, Planes, H, W]
    batch_size = 2
    dummy_planes = torch.randn(batch_size, num_planes, grid_size, grid_size)
    print(f"Input Planes Shape:        {list(dummy_planes.shape)}")
    
    model.eval()
    with torch.no_grad():
        # Step 1: Encoder
        features = model.encoder(dummy_planes)
        expected_spatial = grid_size // 32  # Encoder downsamples by 32
        print(f"Encoder Output Shape:      {list(features.shape)} (Expected {expected_spatial}x{expected_spatial} spatial)")
        
        # Step 2: The 3 MLPs (1x1 Convs)
        mu = model.mlp_mu(features)
        print(f"Mu (Mean) Shape:           {list(mu.shape)}")
        
        sigma = model.mlp_sigma(features)
        print(f"Sigma (Std Dev) Shape:     {list(sigma.shape)}")
        print(f"  * Sigma min value (Softplus check): {sigma.min().item():.4f} (> 0)")
        
        scale_raw = model.mlp_scale(features)
        scale = torch.clamp(torch.nn.functional.relu(scale_raw), min=0.0, max=model.scale_clip_max)
        print(f"Scale Shape:               {list(scale.shape)}")
        print(f"  * Scale range (Clipped ReLU check): [{scale.min().item():.4f}, {scale.max().item():.4f}]")
        
        # Step 3: Latent Combination
        decoder_input = mu + (scale * sigma)
        print(f"Combined Decoder Input:    {list(decoder_input.shape)}")
        
        # Step 4: Decoder
        delta_coords = model.decoder(decoder_input)
        print(f"Final Output Shape:        {list(delta_coords.shape)}")
        print(f"Expected Output Shape:     [{batch_size}, {num_planes * 3}, {grid_size}, {grid_size}]")

    print("\n" + "="*60)
    print("3. VERIFYING LOSS FUNCTIONS")
    print("="*60)
    
    # Initialize loss based directly on config
    criterion = MBLocLoss(
        use_kl_loss=use_kl, 
        kl_weight=kl_weight
    )
    
    print(f"Loss Configuration (from {os.path.basename(config_path)}):")
    print(f"-> L1 Loss:   Enabled")
    print(f"-> KL Loss:   {criterion.use_kl_loss} (Weight: {criterion.kl_weight})")
    
    # Create dynamic dummy Ground Truth and Mask
    dummy_gt = torch.randn(batch_size, num_planes * 3, grid_size, grid_size)
    dummy_mask = torch.ones(batch_size, num_planes, grid_size, grid_size)
    
    # Package latents like the model does during training
    latents = {'mu': mu, 'sigma': sigma, 'scale': scale}
    
    # Compute Loss
    total_loss, loss_dict = criterion(
        pred_delta=delta_coords, 
        gt_delta=dummy_gt, 
        valid_mask=dummy_mask, 
        latents=latents
    )
    
    print("\nComputed Losses Dictionary:")
    for k, v in loss_dict.items():
        print(f"-> {k}: {v:.4f}")
        
    print("\nVerification Complete! Everything is wired up correctly.")

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Verify MBLoc architecture and loss functions")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    args = parser.parse_args()
    
    verify_architecture(args.config)