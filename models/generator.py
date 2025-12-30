"""
U-Net Generator for image colorization.
Takes L channel as input, outputs AB channels.
"""

import torch
import torch.nn as nn
from .blocks import DownBlock, UpBlock


class UNetGenerator(nn.Module):
    """
    U-Net architecture with skip connections for colorization.
    Encoder-decoder structure with skip connections between corresponding layers.
    """
    
    def __init__(self, input_channels=1, output_channels=2, base_filters=64, num_down=8, use_dropout=True):
        """
        Args:
            input_channels: Number of input channels (1 for L channel)
            output_channels: Number of output channels (2 for AB channels)
            base_filters: Number of filters in first layer
            num_down: Number of downsampling layers
            use_dropout: Whether to use dropout in innermost layers
        """
        super(UNetGenerator, self).__init__()
        
        self.num_down = num_down
        
        # Encoder (downsampling path)
        # First layer: no batchnorm
        self.down1 = nn.Sequential(
            nn.Conv2d(input_channels, base_filters, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        )
        
        # Subsequent downsampling layers
        self.down2 = DownBlock(base_filters, base_filters * 2)
        self.down3 = DownBlock(base_filters * 2, base_filters * 4)
        self.down4 = DownBlock(base_filters * 4, base_filters * 8)
        self.down5 = DownBlock(base_filters * 8, base_filters * 8)
        self.down6 = DownBlock(base_filters * 8, base_filters * 8)
        self.down7 = DownBlock(base_filters * 8, base_filters * 8)
        
        # Bottleneck
        self.down8 = nn.Sequential(
            nn.Conv2d(base_filters * 8, base_filters * 8, kernel_size=4, stride=2, padding=1),
            nn.ReLU(inplace=True)
        )
        
        # Decoder (upsampling path)
        # Innermost layers use dropout
        self.up1 = UpBlock(base_filters * 8, base_filters * 8, use_dropout=use_dropout)
        self.up2 = UpBlock(base_filters * 8 * 2, base_filters * 8, use_dropout=use_dropout)
        self.up3 = UpBlock(base_filters * 8 * 2, base_filters * 8, use_dropout=use_dropout)
        self.up4 = UpBlock(base_filters * 8 * 2, base_filters * 8, use_dropout=False)
        self.up5 = UpBlock(base_filters * 8 * 2, base_filters * 4, use_dropout=False)
        self.up6 = UpBlock(base_filters * 4 * 2, base_filters * 2, use_dropout=False)
        self.up7 = UpBlock(base_filters * 2 * 2, base_filters, use_dropout=False)
        
        # Final layer
        self.final = nn.Sequential(
            nn.ConvTranspose2d(base_filters * 2, output_channels, kernel_size=4, stride=2, padding=1),
            nn.Tanh()  # Output in range [-1, 1]
        )
    
    def forward(self, x):
        """
        Forward pass through U-Net.
        
        Args:
            x: Input tensor (B, 1, H, W) - L channel
            
        Returns:
            Output tensor (B, 2, H, W) - AB channels
        """
        # Encoder with skip connections
        d1 = self.down1(x)      # (B, 64, H/2, W/2)
        d2 = self.down2(d1)     # (B, 128, H/4, W/4)
        d3 = self.down3(d2)     # (B, 256, H/8, W/8)
        d4 = self.down4(d3)     # (B, 512, H/16, W/16)
        d5 = self.down5(d4)     # (B, 512, H/32, W/32)
        d6 = self.down6(d5)     # (B, 512, H/64, W/64)
        d7 = self.down7(d6)     # (B, 512, H/128, W/128)
        
        # Bottleneck
        bottleneck = self.down8(d7)  # (B, 512, H/256, W/256)
        
        # Decoder with skip connections
        u1 = self.up1(bottleneck, d7)  # (B, 512, H/128, W/128)
        u2 = self.up2(u1, d6)           # (B, 512, H/64, W/64)
        u3 = self.up3(u2, d5)           # (B, 512, H/32, W/32)
        u4 = self.up4(u3, d4)           # (B, 512, H/16, W/16)
        u5 = self.up5(u4, d3)           # (B, 256, H/8, W/8)
        u6 = self.up6(u5, d2)           # (B, 128, H/4, W/4)
        u7 = self.up7(u6, d1)           # (B, 64, H/2, W/2)
        
        # Final output
        output = self.final(u7)         # (B, 2, H, W)
        
        return output


def test_generator():
    """Test function to verify generator architecture."""
    model = UNetGenerator(input_channels=1, output_channels=2, base_filters=64)
    
    # Test with 256x256 input
    x = torch.randn(4, 1, 256, 256)
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    assert output.shape == (4, 2, 256, 256), "Output shape mismatch!"
    print("Generator test passed!")


if __name__ == "__main__":
    test_generator()