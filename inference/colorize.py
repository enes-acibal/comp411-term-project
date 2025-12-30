"""
Inference script for colorizing new images.
"""

import torch
import argparse
import os
from PIL import Image
import torchvision.transforms as transforms
import matplotlib.pyplot as plt

from models.generator import UNetGenerator
from data.transforms import rgb_to_lab, normalize_lab, denormalize_lab, lab_to_rgb


def load_model(checkpoint_path, device='cuda'):
    """
    Load trained generator model.
    
    Args:
        checkpoint_path: Path to model checkpoint
        device: Device to load model on
        
    Returns:
        Loaded generator model
    """
    # Create model
    generator = UNetGenerator(
        input_channels=1,
        output_channels=2,
        base_filters=64,
        num_down=8,
        use_dropout=True
    )
    
    # Load weights
    checkpoint = torch.load(checkpoint_path, map_location=device)
    generator.load_state_dict(checkpoint['generator_state_dict'])
    generator.to(device)
    generator.eval()
    
    print(f"Model loaded from: {checkpoint_path}")
    
    return generator


def colorize_image(image_path, generator, device='cuda', image_size=256):
    """
    Colorize a single grayscale image.
    
    Args:
        image_path: Path to input grayscale image
        generator: Trained generator model
        device: Device to run on
        image_size: Size to resize image to
        
    Returns:
        Colorized RGB image as numpy array
    """
    # Load and preprocess image
    image = Image.open(image_path).convert('RGB')
    
    # Transform
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
        transforms.ToTensor()
    ])
    
    rgb_tensor = transform(image).unsqueeze(0)  # (1, 3, H, W)
    
    # Convert to LAB
    lab_tensor = rgb_to_lab(rgb_tensor[0])  # (3, H, W)
    lab_normalized = normalize_lab(lab_tensor)
    
    # Extract L channel
    L_channel = lab_normalized[0:1].unsqueeze(0).to(device)  # (1, 1, H, W)
    
    # Generate colorization
    with torch.no_grad():
        AB_pred = generator(L_channel)  # (1, 2, H, W)
    
    # Combine L and predicted AB
    lab_pred = torch.cat([L_channel.cpu(), AB_pred.cpu()], dim=1)
    lab_pred = denormalize_lab(lab_pred[0])  # (3, H, W)
    
    # Convert to RGB
    rgb_pred = lab_to_rgb(lab_pred)  # (3, H, W)
    
    # Convert to numpy
    rgb_np = rgb_pred.permute(1, 2, 0).numpy()
    
    return rgb_np


def main(args):
    """Main inference function."""
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    
    # Load model
    generator = load_model(args.checkpoint, device)
    
    # Process single image or directory
    if os.path.isfile(args.input):
        # Single image
        print(f"Colorizing: {args.input}")
        
        # Colorize
        colorized = colorize_image(args.input, generator, device, args.size)
        
        # Save result
        output_path = args.output if args.output else args.input.replace('.', '_colorized.')
        plt.imsave(output_path, colorized)
        print(f"Saved to: {output_path}")
        
        # Display if requested
        if args.display:
            fig, axes = plt.subplots(1, 2, figsize=(12, 6))
            
            # Original (grayscale)
            orig = Image.open(args.input).convert('L')
            axes[0].imshow(orig, cmap='gray')
            axes[0].set_title('Input (Grayscale)')
            axes[0].axis('off')
            
            # Colorized
            axes[1].imshow(colorized)
            axes[1].set_title('Colorized')
            axes[1].axis('off')
            
            plt.tight_layout()
            plt.show()
    
    elif os.path.isdir(args.input):
        # Directory of images
        os.makedirs(args.output, exist_ok=True)
        
        image_files = [f for f in os.listdir(args.input) 
                      if f.endswith(('.png', '.jpg', '.jpeg'))]
        
        print(f"Found {len(image_files)} images to colorize")
        
        for filename in image_files:
            input_path = os.path.join(args.input, filename)
            output_path = os.path.join(args.output, filename)
            
            print(f"Processing: {filename}")
            colorized = colorize_image(input_path, generator, device, args.size)
            plt.imsave(output_path, colorized)
        
        print(f"All images saved to: {args.output}")
    
    else:
        print(f"Error: {args.input} is neither a file nor a directory")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Colorize grayscale portraits')
    parser.add_argument('--input', type=str, required=True,
                        help='Input image or directory')
    parser.add_argument('--output', type=str, default=None,
                        help='Output path or directory')
    parser.add_argument('--checkpoint', type=str, required=True,
                        help='Path to model checkpoint')
    parser.add_argument('--size', type=int, default=256,
                        help='Image size for processing')
    parser.add_argument('--display', action='store_true',
                        help='Display results')
    
    args = parser.parse_args()
    main(args)