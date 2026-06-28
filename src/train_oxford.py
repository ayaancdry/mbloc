#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

This is the training script for MB-Loc on the Oxford RobotCar dataset. Usage: python src/train_oxford.py --config config_files/config_oxford.json
"""


import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.tensorboard import SummaryWriter
import numpy as np
import argparse
import json
import os
import sys
import math
from pathlib import Path
from tqdm import tqdm
from typing import Dict, Tuple

# Add parent directory to path for imports
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
if parent_dir not in sys.path:
    sys.path.insert(0, parent_dir)

# Import MBLoc model
from src.model import create_mbloc_model, count_parameters

# Import MBLoc loss
from src.loss import SceneCoordinateLoss, MBLocLoss

# Import Oxford dataloader
from data_loaders.dataloader_oxford import create_oxford_dataloaders


def save_checkpoint(path, model, optimizer, scheduler, epoch, val_loss, config, 
                    best_val_loss, train_losses, val_losses):
    """Save training checkpoint."""
    torch.save({
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'scheduler_state_dict': scheduler.state_dict(),
        'epoch': epoch,
        'val_loss': val_loss,
        'config': config,
        'best_val_loss': best_val_loss,
        'train_losses': train_losses,
        'val_losses': val_losses,
    }, path)


def load_checkpoint(path):
    """Load training checkpoint."""
    return torch.load(path, map_location='cpu')


class MBLocTrainerOxford:
    """
    Trainer class for MBLoc on Oxford RobotCar dataset.
    """
    
    def __init__(self, config: Dict):
        """
        Initialize trainer with configuration.
        """
        self.config = config
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        print(f"Using device: {self.device}")
        
        # Create MB-Loc model
        self.model = create_mbloc_model(config['model']).to(self.device)
        print(f"MBLoc Model parameters: {count_parameters(self.model):,}")
        
        # Create MBLoc loss function (L1 + KL)
        self.use_kl = config['training'].get('use_kl_loss', True)
        kl_weight = config['training'].get('kl_weight', 0.001)

        self.criterion = MBLocLoss(
            use_kl_loss=self.use_kl,
            kl_weight=kl_weight
        ).to(self.device)

        print(f"Using Combined Loss: L1 + KL (use={self.use_kl}, weight={kl_weight})")
        
        # Create optimizer
        self.optimizer = optim.Adam(
            self.model.parameters(),
            lr=config['training']['learning_rate'],
            weight_decay=config['training']['weight_decay']
        )
        
        # Create scheduler
        self.scheduler = optim.lr_scheduler.StepLR(
            self.optimizer,
            step_size=config['training']['lr_step_size'],
            gamma=config['training']['lr_decay_factor']
        )
        
        # Create dataloaders for Oxford dataset
        oxford_root = config['data'].get('oxford_root', '/scratch/pydah/Radar_RobotCar')
        train_sequences = config['data'].get('train_sequences', None)
        val_sequences = config['data'].get('val_sequences', None)
        
        self.train_loader, self.val_loader = create_oxford_dataloaders(
            oxford_root=oxford_root,
            train_sequences=train_sequences,
            val_sequences=val_sequences,
            batch_size=config['training']['batch_size'],
            num_workers=config['training']['num_workers'],
            use_augmentation=config['training']['use_augmentation'],
            num_planes=config['data']['num_planes'],
            grid_size=config['data']['grid_size'],
            mode='scr',
        )
        
        # Create output directory
        output_dir = config['training']['output_dir']
        if not os.path.isabs(output_dir):
            output_dir = os.path.join(parent_dir, output_dir)
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        
        # Create tensorboard writer
        self.writer = SummaryWriter(self.output_dir / 'logs')
        
        # Training state
        self.epoch = 0
        self.best_val_loss = float('inf')
        self.train_losses = []
        self.val_losses = []
        
        # Load checkpoint if specified
        if config['training'].get('resume_from'):
            self.load_checkpoint(config['training']['resume_from'])
    
    def train_epoch(self) -> float:
        """
        Train for one epoch.
        
        Returns:
            Average training loss for the epoch
        """
        self.model.train()
        total_loss = 0.0
        total_coord_error = 0.0
        num_batches = len(self.train_loader)
        
        pbar = tqdm(self.train_loader, desc=f"Epoch {self.epoch}")
        
        for batch_idx, batch in enumerate(pbar):
            # Move data to device
            planes = batch['planes'].to(self.device)           # [B, num_planes, H, W]
            delta_coords_gt = batch['delta_coords'].to(self.device)  # [B, num_planes*3, H, W]
            valid_mask = batch['valid_mask'].to(self.device)   # [B, num_planes, H, W]
            
            self.optimizer.zero_grad()
            
            # Forward pass (requesting latents for logging and KL loss)
            pred_delta_coords, latents = self.model(planes, return_latents=True)
            
            # Compute loss (L1 + KL)
            loss, loss_dict = self.criterion(
                pred_delta_coords, 
                delta_coords_gt, 
                valid_mask, 
                latents=latents
            )
            
            # Backward pass
            loss.backward()
            
            # Gradient clipping
            if self.config['training'].get('grad_clip', 0) > 0:
                torch.nn.utils.clip_grad_norm_(
                    self.model.parameters(), 
                    self.config['training']['grad_clip']
                )
            
            self.optimizer.step()
            
            # Compute coordinate error for logging
            with torch.no_grad():
                B, C, H, W = pred_delta_coords.shape
                num_planes = C // 3
                pred_r = pred_delta_coords.view(B, num_planes, 3, H, W)
                gt_r = delta_coords_gt.view(B, num_planes, 3, H, W)
                mask_expanded = valid_mask.unsqueeze(2)
                diff = torch.abs(pred_r - gt_r)
                coord_error = (diff * mask_expanded).sum() / (mask_expanded.sum() * 3 + 1e-9)
            
            # Update statistics
            total_loss += loss.item()
            total_coord_error += coord_error.item()
            avg_loss = total_loss / (batch_idx + 1)
            avg_coord_error = total_coord_error / (batch_idx + 1)
            
            # Update progress bar
            postfix_dict = {
                'total': f'{avg_loss:.6f}',
                'coord_err': f'{avg_coord_error:.4f}'
            }
            if 'l1_loss' in loss_dict:
                postfix_dict['L1'] = f"{loss_dict['l1_loss']:.4f}"
            if 'kl_loss' in loss_dict:
                postfix_dict['KL'] = f"{loss_dict['kl_loss']:.4f}"
            pbar.set_postfix(postfix_dict)
            
            # TensorBoard logging
            if batch_idx % self.config['training'].get('log_interval', 100) == 0:
                global_step = self.epoch * num_batches + batch_idx
                
                # Standard Loss/Metric Logging
                self.writer.add_scalar('Train/Total_Loss', loss.item(), global_step)
                self.writer.add_scalar('Train/L1_Loss', loss_dict['l1_loss'], global_step)
                if 'kl_loss' in loss_dict:
                    self.writer.add_scalar('Train/KL_Loss', loss_dict['kl_loss'], global_step)
                self.writer.add_scalar('Train/Coord_Error_m', coord_error.item(), global_step)
                self.writer.add_scalar('Train/LR', self.optimizer.param_groups[0]['lr'], global_step)
                
                # Latent Variable Logging
                self.writer.add_scalar('Latents/Mu_Mean', latents['mu'].mean().item(), global_step)
                self.writer.add_scalar('Latents/Sigma_Mean', latents['sigma'].mean().item(), global_step)
                self.writer.add_scalar('Latents/Scale_Mean', latents['scale'].mean().item(), global_step)
        
        avg_loss = total_loss / num_batches
        self.train_losses.append(avg_loss)
        
        return avg_loss
    
    def validate_epoch(self) -> Tuple[float, Dict]:
        """
        Validate for one epoch.
        
        Returns:
            Average validation loss and metrics dictionary
        """
        self.model.eval()
        total_loss = 0.0
        total_coord_error = 0.0
        
        with torch.no_grad():
            pbar = tqdm(self.val_loader, desc="Validation")
            
            for batch_idx, batch in enumerate(pbar):
                # Move data to device
                planes = batch['planes'].to(self.device)
                delta_coords_gt = batch['delta_coords'].to(self.device)
                valid_mask = batch['valid_mask'].to(self.device)
                
                # Forward pass (grabbing latents to properly calculate val loss)
                pred_delta_coords, latents = self.model(planes, return_latents=True)
                
                # Compute loss
                loss, loss_dict = self.criterion(
                    pred_delta_coords, 
                    delta_coords_gt, 
                    valid_mask, 
                    latents=latents
                )
                
                # Compute coordinate error
                B, C, H, W = pred_delta_coords.shape
                num_planes = C // 3
                pred_r = pred_delta_coords.view(B, num_planes, 3, H, W)
                gt_r = delta_coords_gt.view(B, num_planes, 3, H, W)
                mask_expanded = valid_mask.unsqueeze(2)
                diff = torch.abs(pred_r - gt_r)
                coord_error = (diff * mask_expanded).sum() / (mask_expanded.sum() * 3 + 1e-9)
                
                total_loss += loss.item()
                total_coord_error += coord_error.item()
                
                # Update progress bar
                postfix_dict = {
                    'total': f'{loss.item():.6f}',
                    'coord_err': f'{coord_error.item():.4f}'
                }
                if 'l1_loss' in loss_dict:
                    postfix_dict['L1'] = f"{loss_dict['l1_loss']:.4f}"
                if 'kl_loss' in loss_dict:
                    postfix_dict['KL'] = f"{loss_dict['kl_loss']:.4f}"
                pbar.set_postfix(postfix_dict)
        
        avg_loss = total_loss / len(self.val_loader)
        avg_coord_error = total_coord_error / len(self.val_loader)
        self.val_losses.append(avg_loss)
        
        metrics = {
            'coord_error': avg_coord_error,
        }
        
        return avg_loss, metrics
    
    def train(self):
        """
        Main training loop.
        """
        print("="*60)
        print("Starting MBLoc Training on Oxford RobotCar")
        print("="*60)
        print(f"Training samples: {len(self.train_loader.dataset)}")
        print(f"Validation samples: {len(self.val_loader.dataset)}")
        print(f"Output directory: {self.output_dir}")
        
        for epoch in range(self.epoch, self.config['training']['num_epochs']):
            self.epoch = epoch
            
            # Train
            train_loss = self.train_epoch()
            
            # Validate every 5 epochs
            run_validation = (epoch % 5 == 0) or (epoch == self.config['training']['num_epochs'] - 1)
            
            if run_validation:
                val_loss, val_metrics = self.validate_epoch()
                is_best = val_loss < self.best_val_loss
                if is_best:
                    self.best_val_loss = val_loss
            else:
                val_loss = self.val_losses[-1] if self.val_losses else float('inf')
                val_metrics = {'coord_error': 0.0}
                is_best = False
            
            # Update learning rate
            self.scheduler.step()
            
            # Log epoch results
            current_lr = self.optimizer.param_groups[0]['lr']
            print(f"\nEpoch {epoch}:")
            print(f"  Train Loss: {train_loss:.6f}")
            if run_validation:
                print(f"  Val Loss: {val_loss:.6f}")
                print(f"  Val Coord Error: {val_metrics['coord_error']:.4f} m")
            print(f"  Learning Rate: {current_lr:.8f}")
            
            # TensorBoard logging
            self.writer.add_scalar('Epoch/TrainLoss', train_loss, epoch)
            if run_validation:
                self.writer.add_scalar('Epoch/ValLoss', val_loss, epoch)
                self.writer.add_scalar('Epoch/ValCoordError', val_metrics['coord_error'], epoch)
            self.writer.add_scalar('Learning_Rate', current_lr, epoch)
            
            # Save last checkpoint only (single file; overwritten each epoch)
            last_path = self.output_dir / 'mbloc_last_checkpoint.pth'
            save_checkpoint(
                last_path,
                self.model,
                self.optimizer,
                self.scheduler,
                epoch,
                val_loss,
                self.config,
                self.best_val_loss,
                self.train_losses,
                self.val_losses
            )

            if is_best:
                best_path = self.output_dir / 'mbloc_best_model.pth'
                save_checkpoint(
                    best_path,
                    self.model,
                    self.optimizer,
                    self.scheduler,
                    epoch,
                    val_loss,
                    self.config,
                    self.best_val_loss,
                    self.train_losses,
                    self.val_losses
                )
                print(f"  New best model saved!")
        
        print("\n" + "="*60)
        print("MBLoc Training on Oxford completed!")
        print(f"Best validation loss: {self.best_val_loss:.6f}")
        print("="*60)
        self.writer.close()
    
    def load_checkpoint(self, checkpoint_path: str):
        """
        Load checkpoint and resume training.
        """
        checkpoint = load_checkpoint(checkpoint_path)
        
        self.model.load_state_dict(checkpoint['model_state_dict'], strict=True)
        self.optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        self.scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        
        self.epoch = checkpoint['epoch'] + 1
        self.best_val_loss = checkpoint.get('best_val_loss', float('inf'))
        self.train_losses = checkpoint.get('train_losses', [])
        self.val_losses = checkpoint.get('val_losses', [])
        
        # adding overrride
        # if self.epoch == 36:
        #     new_lr = 0.005  # Set your desired LR here
        #     print(f"Overriding LR at epoch 36 to: {new_lr}")
        #     for param_group in self.optimizer.param_groups:
        #         param_group['lr'] = new_lr
                
        print(f"Resumed from epoch {self.epoch}, best val loss: {self.best_val_loss:.6f}")


def main():
    parser = argparse.ArgumentParser(description="Train MB-Loc model on Oxford RobotCar dataset")
    parser.add_argument("--config", required=True, help="Path to configuration file")
    parser.add_argument("--resume", help="Path to checkpoint to resume from")
    
    args = parser.parse_args()
    
    # Load configuration
    config_path = args.config
    if not os.path.isabs(config_path):
        config_files_path = os.path.join(parent_dir, "config_files", config_path)
        if os.path.exists(config_files_path):
            config_path = config_files_path
        elif os.path.exists(os.path.join(parent_dir, config_path)):
            config_path = os.path.join(parent_dir, config_path)
    
    with open(config_path, 'r') as f:
        config = json.load(f)
    
    # Override resume path if provided
    if args.resume:
        config['training']['resume_from'] = args.resume
    
    # Create trainer and start training
    trainer = MBLocTrainerOxford(config)
    trainer.train()


if __name__ == "__main__":
    main()
