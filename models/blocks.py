"""
Reusable building blocks for GAN architectures.
"""

import torch
import torch.nn as nn


class ConvBlock(nn.Module):
    """
    Basic convolutional block with Conv -> BatchNorm -> Activation.
    """
    
    def __init__(self, in_channels, out_channels, kernel_size=4, stride=2,
                 padding=1, use_batchnorm=True, activation='leaky'):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            kernel_size: Convolution kernel size
            stride: Convolution stride
            padding: Convolution padding
            use_batchnorm: Whether to use batch normalization
            activation: 'leaky', 'relu', or 'none'
        """
        super(ConvBlock, self).__init__()
        
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, bias=not use_batchnorm)
        ]
        
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        
        if activation == 'leaky':
            layers.append(nn.LeakyReLU(0.2, inplace=True))
        elif activation == 'relu':
            layers.append(nn.ReLU(inplace=True))
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)


class DownBlock(nn.Module):
    """
    Downsampling block for U-Net encoder.
    Conv -> BatchNorm -> LeakyReLU
    """
    
    def __init__(self, in_channels, out_channels, use_batchnorm=True, use_dropout=False):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            use_batchnorm: Whether to use batch normalization
            use_dropout: Whether to add dropout
        """
        super(DownBlock, self).__init__()
        
        layers = [
            nn.Conv2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, 
                     bias=not use_batchnorm)
        ]
        
        if use_batchnorm:
            layers.append(nn.BatchNorm2d(out_channels))
        
        layers.append(nn.LeakyReLU(0.2, inplace=True))
        
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x):
        return self.block(x)


class UpBlock(nn.Module):
    """
    Upsampling block for U-Net decoder with skip connections.
    ConvTranspose -> BatchNorm -> ReLU -> Dropout (optional)
    """
    
    def __init__(self, in_channels, out_channels, use_dropout=False):
        """
        Args:
            in_channels: Number of input channels
            out_channels: Number of output channels
            use_dropout: Whether to add dropout
        """
        super(UpBlock, self).__init__()
        
        layers = [
            nn.ConvTranspose2d(in_channels, out_channels, kernel_size=4, stride=2, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True)
        ]
        
        if use_dropout:
            layers.append(nn.Dropout(0.5))
        
        self.block = nn.Sequential(*layers)
    
    def forward(self, x, skip_connection=None):
        """
        Forward pass with optional skip connection.
        
        Args:
            x: Input tensor
            skip_connection: Tensor from encoder to concatenate
            
        Returns:
            Output tensor
        """
        x = self.block(x)
        
        if skip_connection is not None:
            # Concatenate along channel dimension
            x = torch.cat([x, skip_connection], dim=1)
        
        return x