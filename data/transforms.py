"""
Color space transformation utilities for LAB color space.
Handles conversion between RGB and LAB, and normalization.
"""

import torch
import numpy as np
from skimage import color
import cv2


def rgb_to_lab(image):
    """
    Convert RGB image to LAB color space.
    
    Args:
        image: RGB image as numpy array or torch tensor (H, W, 3) or (3, H, W)
        
    Returns:
        LAB image in same format as input
    """
    if isinstance(image, torch.Tensor):
        # Convert tensor to numpy for processing
        is_tensor = True
        device = image.device
        if image.dim() == 3 and image.shape[0] == 3:
            # (C, H, W) -> (H, W, C)
            image = image.permute(1, 2, 0).cpu().numpy()
        else:
            image = image.cpu().numpy()
    else:
        is_tensor = False
        
    # Ensure image is in [0, 1] range
    if image.max() > 1.0:
        image = image / 255.0
    
    # Convert RGB to LAB
    # skimage expects (H, W, C) format
    lab_image = color.rgb2lab(image)
    
    if is_tensor:
        # Convert back to tensor
        lab_image = torch.from_numpy(lab_image).float()
        if image.ndim == 3:
            # (H, W, C) -> (C, H, W)
            lab_image = lab_image.permute(2, 0, 1)
        lab_image = lab_image.to(device)
    
    return lab_image


def lab_to_rgb(lab_image):
    """
    Convert LAB image to RGB color space.
    
    Args:
        lab_image: LAB image as numpy array or torch tensor
        
    Returns:
        RGB image in same format as input, range [0, 1]
    """
    if isinstance(lab_image, torch.Tensor):
        is_tensor = True
        device = lab_image.device
        if lab_image.dim() == 3 and lab_image.shape[0] == 3:
            # (C, H, W) -> (H, W, C)
            if lab_image.requires_grad:
                lab_image = lab_image.detach()

            lab_image = lab_image.permute(1, 2, 0).cpu().numpy()

        else:
            if lab_image.requires_grad:
                lab_image = lab_image.detach()
                
            lab_image = lab_image.cpu().numpy()
    else:
        is_tensor = False
    
    # Convert LAB to RGB
    rgb_image = color.lab2rgb(lab_image)
    
    # Clip to valid range
    rgb_image = np.clip(rgb_image, 0, 1)
    
    if is_tensor:
        rgb_image = torch.from_numpy(rgb_image).float()
        if lab_image.ndim == 3:
            # (H, W, C) -> (C, H, W)
            rgb_image = rgb_image.permute(2, 0, 1)
        rgb_image = rgb_image.to(device)
    
    return rgb_image


def normalize_lab(lab_image):
    """
    Normalize LAB channels to appropriate ranges for neural networks.
    L: [0, 100] -> [-1, 1]
    A: [-128, 127] -> [-1, 1]
    B: [-128, 127] -> [-1, 1]
    
    Args:
        lab_image: LAB image tensor (C, H, W) or (B, C, H, W)
        
    Returns:
        Normalized LAB image
    """
    lab_normalized = lab_image.clone()
    
    if lab_normalized.dim() == 3:
        # Single image (C, H, W)
        lab_normalized[0] = (lab_image[0] / 50.0) - 1.0  # L channel
        lab_normalized[1] = lab_image[1] / 128.0  # A channel
        lab_normalized[2] = lab_image[2] / 128.0  # B channel
    else:
        # Batch (B, C, H, W)
        lab_normalized[:, 0] = (lab_image[:, 0] / 50.0) - 1.0  # L channel
        lab_normalized[:, 1] = lab_image[:, 1] / 128.0  # A channel
        lab_normalized[:, 2] = lab_image[:, 2] / 128.0  # B channel
    
    return lab_normalized


def denormalize_lab(lab_normalized):
    """
    Denormalize LAB channels back to original ranges.
    
    Args:
        lab_normalized: Normalized LAB image tensor
        
    Returns:
        LAB image in original ranges
    """
    lab_image = lab_normalized.clone()
    
    if lab_image.dim() == 3:
        # Single image (C, H, W)
        lab_image[0] = (lab_normalized[0] + 1.0) * 50.0  # L channel
        lab_image[1] = lab_normalized[1] * 128.0  # A channel
        lab_image[2] = lab_normalized[2] * 128.0  # B channel
    else:
        # Batch (B, C, H, W)
        lab_image[:, 0] = (lab_normalized[:, 0] + 1.0) * 50.0  # L channel
        lab_image[:, 1] = lab_normalized[:, 1] * 128.0  # A channel
        lab_image[:, 2] = lab_normalized[:, 2] * 128.0  # B channel
    
    return lab_image


class ColorAugmentation:
    """
    Augmentation transformations for colorization training.
    Only applies to L channel to maintain color ground truth integrity.
    """
    
    def __init__(self, brightness_range=0.1, contrast_range=0.1):
        """
        Args:
            brightness_range: Range for random brightness adjustment
            contrast_range: Range for random contrast adjustment
        """
        self.brightness_range = brightness_range
        self.contrast_range = contrast_range
    
    def __call__(self, lab_image):
        """
        Apply random augmentation to L channel only.
        
        Args:
            lab_image: LAB image tensor (C, H, W)
            
        Returns:
            Augmented LAB image
        """
        lab_aug = lab_image.clone()
        
        # Random brightness adjustment on L channel
        if self.brightness_range > 0:
            brightness_factor = 1.0 + np.random.uniform(
                -self.brightness_range, self.brightness_range
            )
            lab_aug[0] = torch.clamp(lab_image[0] * brightness_factor, 0, 100)
        
        # Random contrast adjustment on L channel
        if self.contrast_range > 0:
            contrast_factor = 1.0 + np.random.uniform(
                -self.contrast_range, self.contrast_range
            )
            mean_l = lab_image[0].mean()
            lab_aug[0] = torch.clamp(
                mean_l + (lab_image[0] - mean_l) * contrast_factor,
                0, 100
            )
        
        return lab_aug