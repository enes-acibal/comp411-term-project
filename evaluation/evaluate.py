"""
Evaluation script to assess model performance on test set.
"""

import torch
import os
import argparse
import yaml
from tqdm import tqdm
import json

from models.generator import UNetGenerator
from data.dataset import create_dataloaders
from evaluation.metrics import (
    calculate_ssim, calculate_psnr, calculate_fid,
    save_images_for_fid, lab_to_rgb_batch
)


def evaluate_model(generator, test_loader, device, config):
    """
    Evaluate model on test set.
    
    Args:
        generator: Trained generator model
        test_loader: Test data loader
        device: Device to run on
        config: Configuration dictionary
        
    Returns:
        Dictionary of metrics
    """
    generator.eval()
    
    ssim_scores = []
    psnr_scores = []
    
    # Directories for FID calculation
    real_dir = 'temp_real_images'
    fake_dir = 'temp_fake_images'
    os.makedirs(real_dir, exist_ok=True)
    os.makedirs(fake_dir, exist_ok=True)
    
    print("Evaluating model...")
    
    with torch.no_grad():
        for batch_idx, (L_batch, AB_batch) in enumerate(tqdm(test_loader)):
            L_batch = L_batch.to(device)
            AB_batch = AB_batch.to(device)
            
            # Generate predictions
            AB_pred = generator(L_batch)
            
            # Convert to RGB for metrics
            rgb_real = lab_to_rgb_batch(L_batch, AB_batch)
            rgb_pred = lab_to_rgb_batch(L_batch, AB_pred)
            
            # Calculate SSIM and PSNR
            ssim_score = calculate_ssim(rgb_pred, rgb_real)
            psnr_score = calculate_psnr(rgb_pred, rgb_real)
            
            ssim_scores.append(ssim_score)
            psnr_scores.append(psnr_score)
            
            # Save images for FID calculation
            save_images_for_fid(rgb_real, real_dir, prefix=f'real_batch{batch_idx}')
            save_images_for_fid(rgb_pred, fake_dir, prefix=f'fake_batch{batch_idx}')
    
    # Calculate average metrics
    avg_ssim = sum(ssim_scores) / len(ssim_scores)
    avg_psnr = sum(psnr_scores) / len(psnr_scores)
    
    # Calculate FID
    print("Calculating FID score...")
    fid_score = calculate_fid(real_dir, fake_dir, device=device)
    
    # Clean up temporary directories
    import shutil
    shutil.rmtree(real_dir)
    shutil.rmtree(fake_dir)
    
    metrics = {
        'ssim': avg_ssim,
        'psnr': avg_psnr,
        'fid': fid_score
    }
    
    return metrics


def main(args):
    """Main evaluation function."""
    # Load configuration
    with open(args.config, 'r') as f:
        config = yaml.safe_load(f)
    
    device = torch.device(config['hardware']['device'])
    
    # Create data loaders
    _, _, test_loader = create_dataloaders(config)
    
    # Create generator
    generator = UNetGenerator(
        input_channels=config['model']['generator']['input_channels'],
        output_channels=config['model']['generator']['output_channels'],
        base_filters=config['model']['generator']['base_filters'],
        num_down=config['model']['generator']['num_down'],
        use_dropout=config['model']['generator']['use_dropout']
    )
    
    # Load checkpoint
    print(f"Loading checkpoint: {args.checkpoint}")
    checkpoint = torch.load(args.checkpoint, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.to(device)
    
    # Evaluate
    metrics = evaluate_model(generator, test_loader, device, config)
    
    # Print results
    print("\n" + "="*50)
    print("Evaluation Results")
    print("="*50)
    print(f"SSIM: {metrics['ssim']:.4f}")
    print(f"PSNR: {metrics['psnr']:.2f} dB")
    print(f"FID:  {metrics['fid']:.2f}")
    print("="*50)
    
    # Save results
    results_dir = config['evaluation']['results_dir']
    os.makedirs(results_dir, exist_ok=True)
    
    results_path = os.path.join(results_dir, 'metrics.json')
    with open(results_path, 'w') as f:
        json.dump(metrics, f, indent=4)
    
    print(f"\nResults saved to: {results_path}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Evaluate colorization model')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    
    args = parser.parse_args()
    main(args)