"""
Visualization utilities for training and evaluation.
"""

import matplotlib.pyplot as plt
import numpy as np
import torch
from data.transforms import denormalize_lab, lab_to_rgb


def plot_training_curves(log_file, save_path='training_curves.png'):
    """
    Plot training curves from log file.
    
    Args:
        log_file: Path to training log
        save_path: Path to save plot
    """
    # This would parse tensorboard logs or custom logs
    # Placeholder implementation
    pass


def visualize_colorization_results(generator, dataloader, device, num_samples=8, save_path='results.png'):
    """
    Visualize colorization results in a grid.
    
    Args:
        generator: Trained generator
        dataloader: Data loader
        device: Device to run on
        num_samples: Number of samples to visualize
        save_path: Path to save visualization
    """
    generator.eval()
    
    # Get a batch
    L_batch, AB_batch = next(iter(dataloader))
    L_batch = L_batch[:num_samples].to(device)
    AB_batch = AB_batch[:num_samples].to(device)
    
    # Generate predictions
    with torch.no_grad():
        AB_pred = generator(L_batch)
    
    # Create figure
    fig, axes = plt.subplots(num_samples, 3, figsize=(12, 4 * num_samples))
    
    for i in range(num_samples):
        # Get images
        L = L_batch[i:i+1]
        AB_true = AB_batch[i:i+1]
        AB_p = AB_pred[i:i+1]
        
        # Convert to RGB
        lab_true = torch.cat([L, AB_true], dim=1)
        lab_pred = torch.cat([L, AB_p], dim=1)
        
        lab_true = denormalize_lab(lab_true)
        lab_pred = denormalize_lab(lab_pred)
        
        rgb_true = lab_to_rgb(lab_true[0])
        rgb_pred = lab_to_rgb(lab_pred[0])
        
        # Grayscale
        L_gray = denormalize_lab(torch.cat([L, torch.zeros_like(AB_true)], dim=1))[:, 0:1]
        
        # Display
        axes[i, 0].imshow(L_gray[0, 0].cpu().numpy(), cmap='gray')
        axes[i, 0].set_title('Grayscale Input')
        axes[i, 0].axis('off')
        
        axes[i, 1].imshow(rgb_pred.permute(1, 2, 0).cpu().numpy())
        axes[i, 1].set_title('Predicted Colorization')
        axes[i, 1].axis('off')
        
        axes[i, 2].imshow(rgb_true.permute(1, 2, 0).cpu().numpy())
        axes[i, 2].set_title('Ground Truth')
        axes[i, 2].axis('off')
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150, bbox_inches='tight')
    plt.close()
    
    print(f"Visualization saved to: {save_path}")