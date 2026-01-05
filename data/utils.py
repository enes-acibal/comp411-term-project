"""
Utility functions for data handling and visualization.
"""

import torch
import matplotlib.pyplot as plt
import numpy as np
from torchvision.utils import make_grid

from .transforms import denormalize_lab, lab_to_rgb


def visualize_batch(L_batch, AB_batch, AB_pred=None, num_images=4):
    """
    Visualize a batch of images: input grayscale, ground truth, and prediction.
    
    Args:
        L_batch: L channel tensor (B, 1, H, W)
        AB_batch: Ground truth AB channels (B, 2, H, W)
        AB_pred: Predicted AB channels (B, 2, H, W), optional
        num_images: Number of images to display
    """
    num_images = min(num_images, L_batch.size(0))
    
    # Determine number of columns
    n_cols = 3 if AB_pred is not None else 2
    
    fig, axes = plt.subplots(num_images, n_cols, figsize=(4*n_cols, 4*num_images))
    if num_images == 1:
        axes = axes.reshape(1, -1)
    
    for i in range(num_images):
        # Get single image
        L = L_batch[i:i+1]  # (1, 1, H, W)
        AB_true = AB_batch[i:i+1]  # (1, 2, H, W)
        
        # Denormalize
        L_denorm = denormalize_lab(torch.cat([L, torch.zeros_like(AB_true)], dim=1))[:, 0:1]
        
        # Create LAB images
        lab_true = torch.cat([L, AB_true], dim=1)  # (1, 3, H, W)
        lab_true = denormalize_lab(lab_true)
        
        # Convert to RGB
        rgb_true = lab_to_rgb(lab_true[0])  # (3, H, W)
        
        # Display grayscale (L channel)
        L_display = L_denorm[0, 0].cpu().numpy()
        axes[i, 0].imshow(L_display, cmap='gray')
        axes[i, 0].set_title('Input (Grayscale)')
        axes[i, 0].axis('off')
        
        # Display ground truth
        rgb_true_display = rgb_true.permute(1, 2, 0).cpu().numpy()
        axes[i, 1].imshow(rgb_true_display)
        axes[i, 1].set_title('Ground Truth')
        axes[i, 1].axis('off')
        
        # Display prediction if available
        if AB_pred is not None:
            AB_p = AB_pred[i:i+1]
            lab_pred = torch.cat([L, AB_p], dim=1)
            lab_pred = denormalize_lab(lab_pred)
            rgb_pred = lab_to_rgb(lab_pred[0])
            
            rgb_pred_display = rgb_pred.permute(1, 2, 0).cpu().numpy()
            axes[i, 2].imshow(rgb_pred_display)
            axes[i, 2].set_title('Prediction')
            axes[i, 2].axis('off')
    
    plt.tight_layout()
    return fig


def save_comparison_grid(L_batch, AB_batch, AB_pred, save_path, num_images=8):
    """
    Save a grid comparing inputs, predictions, and ground truth.
    
    Args:
        L_batch: L channel tensor (B, 1, H, W)
        AB_batch: Ground truth AB channels (B, 2, H, W)
        AB_pred: Predicted AB channels (B, 2, H, W)
        save_path: Path to save the image
        num_images: Number of images to include
    """
    L_batch = L_batch.detach()
    AB_batch = AB_batch.detach()
    AB_pred = AB_pred.detach()

    num_images = min(num_images, L_batch.size(0))
    rgb_images = []
    
    for i in range(num_images):
        L = L_batch[i:i+1]
        AB_true = AB_batch[i:i+1]
        AB_p = AB_pred[i:i+1]
        
        # Convert to RGB
        lab_true = torch.cat([L, AB_true], dim=1)
        lab_pred = torch.cat([L, AB_p], dim=1)
        
        lab_true = denormalize_lab(lab_true)
        lab_pred = denormalize_lab(lab_pred)
        
        rgb_true = lab_to_rgb(lab_true[0])
        lab_pred = lab_pred.detach()
        rgb_pred = lab_to_rgb(lab_pred[0])

        
        # Grayscale version (replicate L channel to RGB)
        L_gray = denormalize_lab(torch.cat([L, torch.zeros_like(AB_true)], dim=1))[:, 0:1]
        L_gray = L_gray.repeat(1, 3, 1, 1) / 100.0  # Convert to [0, 1]
        
        rgb_images.append(L_gray[0])
        rgb_images.append(rgb_pred)
        rgb_images.append(rgb_true)
    
    # Create grid: each row is [grayscale, prediction, ground truth]
    grid = make_grid(rgb_images, nrow=3, padding=2, normalize=False)
    
    # Save
    grid_np = grid.permute(1, 2, 0).cpu().numpy()
    plt.figure(figsize=(12, 4 * num_images))
    plt.imshow(grid_np)
    plt.axis('off')
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()