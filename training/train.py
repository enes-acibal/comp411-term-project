"""
Main training script.
Run this to start training the colorization model.
"""

import torch
import yaml
import argparse

from models.generator import UNetGenerator
from models.discriminator import PatchGANDiscriminator
from data.dataset import create_dataloaders
from training.trainer import ColorizationTrainer


def load_config(config_path='configs/config.yaml'):
    """Load configuration from YAML file."""
    with open(config_path, 'r') as f:
        config = yaml.safe_load(f)
    return config


def main(args):
    """Main training function."""
    # Load configuration
    config = load_config(args.config)
    
    # Override config with command line arguments
    if args.batch_size:
        config['training']['batch_size'] = args.batch_size
    if args.epochs:
        config['training']['num_epochs'] = args.epochs
    if args.lr:
        config['training']['learning_rate'] = args.lr
    
    print("Configuration:")
    print(yaml.dump(config, default_flow_style=False))
    
    # Create data loaders
    train_loader, val_loader, test_loader = create_dataloaders(config)
    
    # Create models
    generator = UNetGenerator(
        input_channels=config['model']['generator']['input_channels'],
        output_channels=config['model']['generator']['output_channels'],
        base_filters=config['model']['generator']['base_filters'],
        num_down=config['model']['generator']['num_down'],
        use_dropout=config['model']['generator']['use_dropout']
    )
    
    discriminator = PatchGANDiscriminator(
        input_channels=config['model']['discriminator']['input_channels'],
        base_filters=config['model']['discriminator']['base_filters'],
        num_layers=config['model']['discriminator']['num_layers']
    )
    
    # Print model info
    print(f"\nGenerator parameters: {sum(p.numel() for p in generator.parameters()):,}")
    print(f"Discriminator parameters: {sum(p.numel() for p in discriminator.parameters()):,}")
    
    # Create trainer
    trainer = ColorizationTrainer(
        generator=generator,
        discriminator=discriminator,
        train_loader=train_loader,
        val_loader=val_loader,
        config=config
    )
    
    # Load checkpoint if resuming
    if args.resume:
        trainer.load_checkpoint(args.resume)
        print(f"Resumed from checkpoint: {args.resume}")
    
    # Start training
    print("\nStarting training...")
    trainer.train()


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train GAN for portrait colorization')
    parser.add_argument('--config', type=str, default='configs/config.yaml',
                        help='Path to config file')
    parser.add_argument('--batch-size', type=int, default=None,
                        help='Batch size (overrides config)')
    parser.add_argument('--epochs', type=int, default=None,
                        help='Number of epochs (overrides config)')
    parser.add_argument('--lr', type=float, default=None,
                        help='Learning rate (overrides config)')
    parser.add_argument('--resume', type=str, default=None,
                        help='Path to checkpoint to resume from')
    
    args = parser.parse_args()
    main(args)