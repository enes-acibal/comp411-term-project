"""
PatchGAN Discriminator for colorization.
Classifies whether image patches are real or fake.
"""

import torch
import torch.nn as nn
from .blocks import ConvBlock


class PatchGANDiscriminator(nn.Module):
    """
    PatchGAN discriminator that outputs a patch-wise classification.
    Each output element corresponds to a receptive field patch in the input.
    """
    
    def __init__(self, input_channels=3, base_filters=64, num_layers=3):
        """
        Args:
            input_channels: Number of input channels (3 for L+AB)
            base_filters: Number of filters in first layer
            num_layers: Number of conv layers (controls receptive field)
        """
        super(PatchGANDiscriminator, self).__init__()
        
        # First layer: no batchnorm
        layers = [
            nn.Conv2d(input_channels, base_filters, kernel_size=4, stride=2, padding=1),
            nn.LeakyReLU(0.2, inplace=True)
        ]
        
        # Middle layers: progressively increase channels
        nf_mult = 1
        for n in range(1, num_layers):
            nf_mult_prev = nf_mult
            nf_mult = min(2 ** n, 8)
            layers.append(ConvBlock(
                base_filters * nf_mult_prev,
                base_filters * nf_mult,
                kernel_size=4,
                stride=2,
                padding=1,
                use_batchnorm=True,
                activation='leaky'
            ))
        
        # Penultimate layer: stride 1
        nf_mult_prev = nf_mult
        nf_mult = min(2 ** num_layers, 8)
        layers.append(ConvBlock(
            base_filters * nf_mult_prev,
            base_filters * nf_mult,
            kernel_size=4,
            stride=1,
            padding=1,
            use_batchnorm=True,
            activation='leaky'
        ))
        
        # Final layer: output single channel without normalization or activation
        layers.append(
            nn.Conv2d(base_filters * nf_mult, 1, kernel_size=4, stride=1, padding=1)
        )
        
        self.model = nn.Sequential(*layers)
    
    def forward(self, x):
        """
        Forward pass.
        
        Args:
            x: Input tensor (B, 3, H, W) - concatenated L+AB channels
            
        Returns:
            Output tensor (B, 1, H', W') - patch-wise predictions
        """
        return self.model(x)


def test_discriminator():
    """Test function to verify discriminator architecture."""
    model = PatchGANDiscriminator(input_channels=3, base_filters=64, num_layers=3)
    
    # Test with 256x256 input
    x = torch.randn(4, 3, 256, 256)
    output = model(x)
    
    print(f"Input shape: {x.shape}")
    print(f"Output shape: {output.shape}")
    print(f"Number of parameters: {sum(p.numel() for p in model.parameters()):,}")
    
    # PatchGAN outputs spatial map, not single value
    assert output.shape[0] == 4, "Batch size mismatch!"
    assert output.shape[1] == 1, "Should output single channel!"
    print("Discriminator test passed!")


if __name__ == "__main__":
    test_discriminator()