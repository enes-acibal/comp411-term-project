"""
Dataset class for portrait colorization.
Handles loading FFHQ images and converting them to LAB color space.
"""

import os
import torch
from torch.utils.data import Dataset, DataLoader, random_split
from PIL import Image
import torchvision.transforms as transforms
import numpy as np
from tqdm import tqdm

from .transforms import rgb_to_lab, normalize_lab, ColorAugmentation


class ColorizationDataset(Dataset):
    """
    Dataset for image colorization using FFHQ portraits.
    Converts RGB images to LAB and splits into L (input) and AB (target).
    """
    
    def __init__(self, image_dir, image_size=256, augment=False, split='train'):
        """
        Args:
            image_dir: Directory containing FFHQ images
            image_size: Target image size (will resize to image_size x image_size)
            augment: Whether to apply data augmentation
            split: 'train', 'val', or 'test'
        """
        self.image_dir = image_dir
        self.image_size = image_size
        self.augment = augment
        self.split = split
        
        # Get all image paths
        self.image_paths = []
        for filename in sorted(os.listdir(image_dir)):
            if filename.endswith(('.png', '.jpg', '.jpeg')):
                self.image_paths.append(os.path.join(image_dir, filename))
        
        print(f"Found {len(self.image_paths)} images in {image_dir}")
        
        # RGB transformation pipeline
        self.rgb_transform = transforms.Compose([
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),  # Converts to [0, 1] range
        ])
        
        # Optional augmentation (only horizontal flip for faces)
        if augment and split == 'train':
            self.aug_transform = transforms.Compose([
                transforms.RandomHorizontalFlip(p=0.5),
            ])
            self.color_aug = ColorAugmentation(
                brightness_range=0.1,
                contrast_range=0.1
            )
        else:
            self.aug_transform = None
            self.color_aug = None
    
    def __len__(self):
        return len(self.image_paths)
    
    def __getitem__(self, idx):
        """
        Returns:
            L_channel: Grayscale input (1, H, W) normalized to [-1, 1]
            AB_channels: Color target (2, H, W) normalized to [-1, 1]
        """
        # Load RGB image
        img_path = self.image_paths[idx]
        image = Image.open(img_path).convert('RGB')
        
        # Apply geometric augmentation before color conversion
        if self.aug_transform is not None:
            image = self.aug_transform(image)
        
        # Convert to tensor
        rgb_tensor = self.rgb_transform(image)  # (3, H, W) in [0, 1]
        
        # Convert RGB to LAB
        lab_tensor = rgb_to_lab(rgb_tensor)  # (3, H, W)
        
        # Apply color augmentation to L channel if training
        if self.color_aug is not None:
            lab_tensor = self.color_aug(lab_tensor)
        
        # Normalize LAB channels
        lab_normalized = normalize_lab(lab_tensor)
        
        # Split into L and AB
        L_channel = lab_normalized[0:1]  # (1, H, W)
        AB_channels = lab_normalized[1:3]  # (2, H, W)
        
        return L_channel, AB_channels


def create_dataloaders(config):
    """
    Create train, validation, and test dataloaders.
    
    Args:
        config: Configuration dictionary
        
    Returns:
        train_loader, val_loader, test_loader
    """
    dataset_path = config['data']['dataset_path']
    image_size = config['data']['image_size']
    batch_size = config['training']['batch_size']
    num_workers = config['data']['num_workers']
    
    # Create full dataset
    print("Loading dataset...")
    full_dataset = ColorizationDataset(
        image_dir=dataset_path,
        image_size=image_size,
        augment=False,  # We'll set this per split
        split='full'
    )
    
    # Calculate split sizes
    total_size = len(full_dataset)
    train_size = int(config['data']['train_split'] * total_size)
    val_size = int(config['data']['val_split'] * total_size)
    test_size = total_size - train_size - val_size
    
    print(f"Splitting dataset: train={train_size}, val={val_size}, test={test_size}")
    
    # Split dataset
    train_dataset, val_dataset, test_dataset = random_split(
        full_dataset,
        [train_size, val_size, test_size],
        generator=torch.Generator().manual_seed(42)
    )
    
    # Enable augmentation for training set
    train_dataset.dataset.augment = True
    train_dataset.dataset.split = 'train'
    train_dataset.dataset.aug_transform = transforms.RandomHorizontalFlip(p=0.5)
    train_dataset.dataset.color_aug = ColorAugmentation(
        brightness_range=0.1,
        contrast_range=0.1
    )
    
    # Create dataloaders
    train_loader = DataLoader(
        train_dataset,
        batch_size=batch_size,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=config['hardware']['pin_memory'],
        drop_last=True
    )
    
    val_loader = DataLoader(
        val_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config['hardware']['pin_memory']
    )
    
    test_loader = DataLoader(
        test_dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=config['hardware']['pin_memory']
    )
    
    print(f"Created dataloaders: {len(train_loader)} train batches, "
          f"{len(val_loader)} val batches, {len(test_loader)} test batches")
    
    return train_loader, val_loader, test_loader


def preprocess_dataset(source_dir, target_dir, image_size=256):
    """
    Optional: Preprocess and save resized images to speed up training.
    
    Args:
        source_dir: Directory with original FFHQ images
        target_dir: Directory to save resized images
        image_size: Target size
    """
    os.makedirs(target_dir, exist_ok=True)
    
    transform = transforms.Compose([
        transforms.Resize((image_size, image_size)),
    ])
    
    image_files = [f for f in os.listdir(source_dir) 
                   if f.endswith(('.png', '.jpg', '.jpeg'))]
    
    print(f"Preprocessing {len(image_files)} images...")
    for filename in tqdm(image_files):
        img_path = os.path.join(source_dir, filename)
        image = Image.open(img_path).convert('RGB')
        image = transform(image)
        
        save_path = os.path.join(target_dir, filename)
        image.save(save_path)
    
    print(f"Saved preprocessed images to {target_dir}")