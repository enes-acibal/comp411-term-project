"""
Evaluation metrics: SSIM, PSNR, FID.
"""

import torch
import numpy as np
from skimage.metrics import structural_similarity as ssim
from skimage.metrics import peak_signal_noise_ratio as psnr
from pytorch_fid import fid_score
import os
from tqdm import tqdm
from PIL import Image

from data.transforms import denormalize_lab, lab_to_rgb


def calculate_ssim(pred_batch, target_batch):
    """
    Calculate SSIM (Structural Similarity Index) for a batch.
    
    Args:
        pred_batch: Predicted images (B, C, H, W) in [0, 1]
        target_batch: Ground truth images (B, C, H, W) in [0, 1]
        
    Returns:
        Average SSIM score
    """
    pred_np = pred_batch.cpu().numpy()
    target_np = target_batch.cpu().numpy()
    
    ssim_scores = []
    
    for i in range(pred_np.shape[0]):
        # Convert to (H, W, C) format
        pred_img = np.transpose(pred_np[i], (1, 2, 0))
        target_img = np.transpose(target_np[i], (1, 2, 0))
        
        # Calculate SSIM (channel_axis for multi-channel images)
        score = ssim(target_img, pred_img, multichannel=True, channel_axis=2,
                     data_range=1.0)
        ssim_scores.append(score)
    
    return np.mean(ssim_scores)


def calculate_psnr(pred_batch, target_batch):
    """
    Calculate PSNR (Peak Signal-to-Noise Ratio) for a batch.
    
    Args:
        pred_batch: Predicted images (B, C, H, W) in [0, 1]
        target_batch: Ground truth images (B, C, H, W) in [0, 1]
        
    Returns:
        Average PSNR score
    """
    pred_np = pred_batch.cpu().numpy()
    target_np = target_batch.cpu().numpy()
    
    psnr_scores = []
    
    for i in range(pred_np.shape[0]):
        # Convert to (H, W, C) format
        pred_img = np.transpose(pred_np[i], (1, 2, 0))
        target_img = np.transpose(target_np[i], (1, 2, 0))
        
        # Calculate PSNR
        score = psnr(target_img, pred_img, data_range=1.0)
        psnr_scores.append(score)
    
    return np.mean(psnr_scores)


def save_images_for_fid(images, save_dir, prefix='img'):
    """
    Save images to directory for FID calculation.
    
    Args:
        images: Tensor of images (B, C, H, W) in [0, 1]
        save_dir: Directory to save images
        prefix: Filename prefix
    """
    os.makedirs(save_dir, exist_ok=True)
    
    images_np = images.cpu().numpy()
    
    for i in range(images_np.shape[0]):
        # Convert to (H, W, C) and [0, 255]
        img = np.transpose(images_np[i], (1, 2, 0))
        img = (img * 255).astype(np.uint8)
        
        # Save as PNG
        img_pil = Image.fromarray(img)
        save_path = os.path.join(save_dir, f'{prefix}_{i:05d}.png')
        img_pil.save(save_path)


def calculate_fid(real_images_dir, fake_images_dir, device='cuda', batch_size=50):
    """
    Calculate FID (Fréchet Inception Distance) between two image directories.
    
    Args:
        real_images_dir: Directory with real images
        fake_images_dir: Directory with generated images
        device: Device to run on
        batch_size: Batch size for FID calculation
        
    Returns:
        FID score (lower is better)
    """
    fid_value = fid_score.calculate_fid_given_paths(
        [real_images_dir, fake_images_dir],
        batch_size=batch_size,
        device=device,
        dims=2048  # InceptionV3 features dimension
    )
    
    return fid_value


def lab_to_rgb_batch(L_batch, AB_batch):
    """
    Convert LAB batches to RGB.
    
    Args:
        L_batch: L channel (B, 1, H, W) normalized
        AB_batch: AB channels (B, 2, H, W) normalized
        
    Returns:
        RGB batch (B, 3, H, W) in [0, 1]
    """
    batch_size = L_batch.size(0)
    rgb_images = []
    
    for i in range(batch_size):
        L = L_batch[i:i+1]
        AB = AB_batch[i:i+1]
        
        # Concatenate and denormalize
        lab = torch.cat([L, AB], dim=1)
        lab = denormalize_lab(lab)
        
        # Convert to RGB
        rgb = lab_to_rgb(lab[0])
        rgb_images.append(rgb)
    
    return torch.stack(rgb_images)