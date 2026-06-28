#!/usr/bin/env python3
"""MB-Loc: Multi-planar Bird's-eye-view Localization in outdoor LiDAR scenes.

Copyright (c) 2026 Ayaan Choudhury (Choudhury et al.)

MB-Loc neural network (encoder, decoder, and model factory). Imported by training and testing scripts.
"""


import torch
import torch.nn as nn
import torch.nn.functional as F
import math
from typing import Tuple, Optional
from src.model_CBAM import CBAM


class BasicBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, 
                 stride: int = 1, downsample: Optional[nn.Module] = None):
        super(BasicBlock, self).__init__()
        
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)  # Add this
        
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, 
                               stride=1, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)  # Add this
        
        self.downsample = downsample
        self.relu = nn.LeakyReLU(inplace=True, negative_slope=0.01)
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        out = self.bn1(out)  # Add this
        out = self.relu(out)
        
        out = self.conv2(out)
        out = self.bn2(out)  # Add this
        
        if self.downsample is not None:
            identity = self.downsample(x)
        
        out += identity
        out = self.relu(out)
        
        return out


class BottleneckBlock(nn.Module):
    """
    Bottleneck ResNet block with residual connection.
    """
    
    def __init__(self, in_channels: int, out_channels: int, 
                 stride: int = 1, downsample: Optional[nn.Module] = None):
        """
        Initialize bottleneck ResNet block.
        
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            stride: Stride for middle convolution
            downsample: Downsample layer for residual connection
        """
        super(BottleneckBlock, self).__init__()
        
        # 1x1 convolution to reduce channels
        self.conv1 = nn.Conv2d(in_channels, out_channels // 4, kernel_size=1, bias=False)
        # self.ln1 = nn.LayerNorm(out_channels // 4)
        
        # 3x3 convolution
        self.conv2 = nn.Conv2d(out_channels // 4, out_channels // 4, kernel_size=3, 
                               stride=stride, padding=1, bias=False)
        # self.ln2 = nn.LayerNorm(out_channels // 4)
        
        # 1x1 convolution to expand channels
        self.conv3 = nn.Conv2d(out_channels // 4, out_channels, kernel_size=1, bias=False)
        # self.ln3 = nn.LayerNorm(out_channels)
        
        self.downsample = downsample
        self.relu = nn.LeakyReLU(inplace=True, negative_slope=0.01)
    
    def forward(self, x):
        identity = x
        
        out = self.conv1(x)
        # Apply LayerNorm
        B, C, H, W = out.shape
        out = out.permute(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]
        # out = self.ln1(out)
        out = out.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
        out = self.relu(out)
        
        out = self.conv2(out)
        # Apply LayerNorm
        B, C, H, W = out.shape
        out = out.permute(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]
        # out = self.ln2(out)
        out = out.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
        out = self.relu(out)
        
        out = self.conv3(out)
        # Apply LayerNorm
        B, C, H, W = out.shape
        out = out.permute(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]
        # out = self.ln3(out)
        out = out.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
        
        if self.downsample is not None:
            # Apply downsample (conv), then LayerNorm
            identity = self.downsample[0](x)  # Conv2d
            # B, C, H, W = identity.shape
            # identity = identity.permute(0, 2, 3, 1)  # [B, C, H, W] -> [B, H, W, C]
            # identity = self.downsample[1](identity)  # LayerNorm
            # identity = identity.permute(0, 3, 1, 2)  # [B, H, W, C] -> [B, C, H, W]
        
        out += identity
        out = self.relu(out)
        
        return out



class MBLocDecoder(nn.Module):
    """
    MB-Loc decoder for per-pixel delta coordinates.
    Outputs per-pixel delta coordinates (deltax, deltay, deltaz) for each input plane.
    
    Uses transposed convolutions to upsample features back to original resolution.
    Dynamically adapts to different output sizes (256, 512, etc.)
    
    Input: [B, 512, H', W'] from encoder
    Output: [B, num_planes*3, output_size, output_size]
    """
    
    def __init__(self, 
                 in_channels: int = 512,
                 num_planes: int = 10,
                 output_size: int = 256):
        super(MBLocDecoder, self).__init__()
        
        self.num_planes = num_planes
        self.output_size = output_size
        self.out_channels = num_planes * 3  # 3 for deltax, deltay, deltaz per plane
        
        # Encoder downsamples by 32x (conv1 stride 2 + maxpool stride 2 + 3 stride-2 layers)
        # So encoder output size = output_size / 32
        encoder_output_size = output_size // 32
        
        # Build upsampling layers dynamically
        # Each ConvTranspose2d with stride=2 doubles spatial dimensions
        # We need log2(output_size / encoder_output_size) = log2(32) = 5 layers
        
        # Channel progression: 512 -> 256 -> 128 -> 64 -> 32 -> 32
        channels = [in_channels, 256, 128, 64, 32, 32]
        
        self.up_layers = nn.ModuleList()
        for i in range(5):
            self.up_layers.append(nn.Sequential(
                nn.ConvTranspose2d(channels[i], channels[i+1], kernel_size=4, stride=2, padding=1),
                nn.BatchNorm2d(channels[i+1]),
                nn.LeakyReLU(0.01, inplace=True)
            ))
        
        # Final 1x1 conv to get per-pixel delta coordinates
        self.final_conv = nn.Conv2d(32, self.out_channels, kernel_size=1)
        
        # Initialize weights
        self._init_weights()
    
    def _init_weights(self):
        """Initialize network weights."""
        for m in self.modules():
            if isinstance(m, (nn.Conv2d, nn.ConvTranspose2d)):
                nn.init.kaiming_normal_(m.weight, mode='fan_out', nonlinearity='leaky_relu')
                if m.bias is not None:
                    nn.init.zeros_(m.bias)
            elif isinstance(m, nn.BatchNorm2d):
                nn.init.ones_(m.weight)
                nn.init.zeros_(m.bias)
        
    def forward(self, x):
        """
        Args:
            x: Encoder features [B, 512, H', W']
        Returns:
            delta_coords: [B, num_planes*3, output_size, output_size]
        """
        for up_layer in self.up_layers:
            x = up_layer(x)
        
        # Final prediction
        delta_coords = self.final_conv(x)
        
        return delta_coords


class MBLocEncoder(nn.Module):
    """
    MB-Loc encoder for multi-plane inputs.
    Returns spatial features instead of flattened vectors (no SPP, no global pooling).
    
    Input: [B, num_planes, grid_size, grid_size]
    Output: [B, 512, H', W'] spatial features for decoder
    """
    
    def __init__(self, 
                 num_planes: int = 10,
                 grid_size: int = 512,
                 block_type: str = 'basic',
                 use_cbam: bool = False):
        super(MBLocEncoder, self).__init__()
        
        self.num_planes = num_planes
        self.grid_size = grid_size
        self.block_type = block_type
        self.use_cbam = use_cbam
        
        # Initial convolution layer
        self.conv1 = nn.Conv2d(num_planes, 32, kernel_size=3, stride=2, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(32)
        self.relu = nn.LeakyReLU(inplace=True, negative_slope=0.01)
        self.maxpool = nn.MaxPool2d(kernel_size=3, stride=2, padding=1)
        
        # ResNet layers - channel progression: 32 -> 64 -> 128 -> 256 -> 512
        self.layer1 = self._make_layer(32, 64, 2, stride=1)
        self.layer2 = self._make_layer(64, 128, 2, stride=2)
        self.layer3 = self._make_layer(128, 256, 2, stride=2)
        self.layer4 = self._make_layer(256, 512, 2, stride=2)
        
        # CBAM modules (optional)
        if self.use_cbam:
            self.cbam1 = CBAM(64)
            self.cbam2 = CBAM(128)
            self.cbam3 = CBAM(256)
            self.cbam4 = CBAM(512)
    
    def _make_layer(self, in_channels: int, out_channels: int, blocks: int, stride: int = 1):
        """Create a layer with multiple residual blocks."""
        downsample = None
        if stride != 1 or in_channels != out_channels:
            downsample = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels)
            )
        
        layers = []
        if self.block_type == 'basic':
            layers.append(BasicBlock(in_channels, out_channels, stride, downsample))
            for _ in range(1, blocks):
                layers.append(BasicBlock(out_channels, out_channels))
        else:  # bottleneck
            layers.append(BottleneckBlock(in_channels, out_channels, stride, downsample))
            for _ in range(1, blocks):
                layers.append(BottleneckBlock(out_channels, out_channels))
        
        return nn.Sequential(*layers)
    
    def forward(self, planes):
        """
        Forward pass keeping spatial dimensions.
        
        Args:
            planes: [B, num_planes, grid_size, grid_size]
        Returns:
            features: [B, 512, H', W'] spatial features for decoder
        """
        # Initial convolution and pooling
        # Input: [B, num_planes, 512, 512]
        x = self.conv1(planes)   # [B, 32, 256, 256]
        x = self.bn1(x)
        x = self.relu(x)
        x = self.maxpool(x)      # [B, 32, 128, 128]
        
        # Layer 1
        x = self.layer1(x)       # [B, 64, 128, 128]
        if self.use_cbam:
            x = self.cbam1(x)
        
        # Layer 2
        x = self.layer2(x)       # [B, 128, 64, 64]
        if self.use_cbam:
            x = self.cbam2(x)
        
        # Layer 3
        x = self.layer3(x)       # [B, 256, 32, 32]
        if self.use_cbam:
            x = self.cbam3(x)
        
        # Layer 4
        x = self.layer4(x)       # [B, 512, 16, 16]
        if self.use_cbam:
            x = self.cbam4(x)
        
        return x


class MBLocNet(nn.Module):
    """
    MBLoc Regression Network.
    Predicts per-pixel delta coordinates for each input plane.
    """
    
    def __init__(self,
                 num_planes: int = 10,
                 grid_size: int = 512,
                 block_type: str = 'basic',
                 use_cbam: bool = False,
                 scale_clip_max: float = 1.0): # Added clip max for the scale ReLU
        super(MBLocNet, self).__init__()
        
        self.num_planes = num_planes
        self.grid_size = grid_size
        self.scale_clip_max = scale_clip_max
        
        # Encoder
        self.encoder = MBLocEncoder(
            num_planes=num_planes,
            grid_size=grid_size,
            block_type=block_type,
            use_cbam=use_cbam
        )
        
        # --- NEW: 3 Separate MLPs (1x1 Convs) ---
        in_channels = 512
        hidden_dim = 512
        
        # 1. Mean (mu) MLP
        self.mlp_mu = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1)
            # No final activation (Identity) - see reasoning below
        )
        
        # 2. Std Dev (sigma) MLP
        self.mlp_sigma = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1),
            nn.Softplus() # Ensures strictly > 0
        )
        
        # 3. Scale MLP
        self.mlp_scale = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.BatchNorm2d(hidden_dim),
            nn.LeakyReLU(0.01, inplace=True),
            nn.Conv2d(hidden_dim, in_channels, kernel_size=1)
            # Clipped ReLU is applied in the forward pass
        )
        
        # Decoder 
        self.decoder = MBLocDecoder(
            in_channels=in_channels,
            num_planes=num_planes,
            output_size=grid_size
        )
    
    def forward(self, planes, return_latents=False):
        """
        Forward pass through the MB-Loc network.
        """
        features = self.encoder(planes)
        
        mu = self.mlp_mu(features)
        sigma = self.mlp_sigma(features)
        
        scale_raw = self.mlp_scale(features)
        scale = torch.clamp(torch.nn.functional.relu(scale_raw), min=0.0, max=self.scale_clip_max)
        
        decoder_input = mu + (scale * sigma)
        delta_coords = self.decoder(decoder_input)
        
        # Return a dictionary of the latents if requested
        if return_latents:
            return delta_coords, {'mu': mu, 'sigma': sigma, 'scale': scale}
            
        return delta_coords


def create_mbloc_model(config):
    """
    Create MBLoc model from configuration.
    
    Args:
        config: Configuration dictionary with model parameters
        
    Returns:
        model: Initialized MBLocNet model
    """
    model = MBLocNet(
        num_planes=config.get('num_planes', 10),
        grid_size=config.get('grid_size', 512),
        block_type=config.get('block_type', 'basic'),
        use_cbam=config.get('use_cbam', False)
    )
    
    return model


def count_parameters(model):
    """Count the number of trainable parameters in the model."""
    return sum(p.numel() for p in model.parameters() if p.requires_grad)
