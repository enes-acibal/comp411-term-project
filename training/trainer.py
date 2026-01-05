"""
Main training loop for GAN-based colorization.
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torch.cuda.amp import autocast, GradScaler
import os
from tqdm import tqdm
from torch.utils.tensorboard import SummaryWriter

from .losses import GANLoss, L1Loss
from data.utils import save_comparison_grid
from data.transforms import denormalize_lab, lab_to_rgb


class ColorizationTrainer:
    """
    Trainer class for GAN-based colorization.
    Handles training loop, optimization, logging, and checkpointing.
    """
    
    def __init__(self, generator, discriminator, train_loader, val_loader, config):
        """
        Args:
            generator: Generator model
            discriminator: Discriminator model
            train_loader: Training data loader
            val_loader: Validation data loader
            config: Configuration dictionary
        """
        self.config = config
        self.device = torch.device(config['hardware']['device'])
        
        # Models
        self.generator = generator.to(self.device)
        self.discriminator = discriminator.to(self.device)
        
        # Data loaders
        self.train_loader = train_loader
        self.val_loader = val_loader
        
        # Loss functions
        self.gan_loss = GANLoss(gan_mode='lsgan').to(self.device)
        self.l1_loss = L1Loss().to(self.device)
        self.lambda_l1 = config['training']['lambda_l1']
        
        # Optimizers
        lr = config['training']['learning_rate']
        beta1 = config['training']['beta1']
        beta2 = config['training']['beta2']
        
        self.optimizer_g = optim.Adam(
            self.generator.parameters(),
            lr=lr,
            betas=(beta1, beta2)
        )
        
        self.optimizer_d = optim.Adam(
            self.discriminator.parameters(),
            lr=lr,
            betas=(beta1, beta2)
        )
        
        # Learning rate schedulers
        self.scheduler_g = optim.lr_scheduler.StepLR(
            self.optimizer_g,
            step_size=config['training']['lr_decay_start'],
            gamma=config['training']['lr_decay_rate']
        )
        
        self.scheduler_d = optim.lr_scheduler.StepLR(
            self.optimizer_d,
            step_size=config['training']['lr_decay_start'],
            gamma=config['training']['lr_decay_rate']
        )
        
        # Mixed precision training
        self.use_amp = config['hardware']['mixed_precision']
        self.scaler_g = GradScaler() if self.use_amp else None
        self.scaler_d = GradScaler() if self.use_amp else None
        
        # Logging
        self.writer = SummaryWriter(config['training']['log_dir'])
        self.global_step = 0
        self.epoch = 0
        
        # Checkpointing
        os.makedirs(config['training']['checkpoint_dir'], exist_ok=True)
        os.makedirs('samples', exist_ok=True)
    
    def train_epoch(self):
        """Train for one epoch."""
        self.generator.train()
        self.discriminator.train()
        
        epoch_g_loss = 0.0
        epoch_d_loss = 0.0
        
        pbar = tqdm(self.train_loader, desc=f'Epoch {self.epoch}')
        
        for batch_idx, (L_batch, AB_batch) in enumerate(pbar):
            L_batch = L_batch.to(self.device)
            AB_batch = AB_batch.to(self.device)
            
            # ==================== Train Discriminator ====================
            self.optimizer_d.zero_grad()
            
            with autocast(enabled=self.use_amp):
                # Generate fake images
                AB_fake = self.generator(L_batch)
                
                # Real images: concatenate L + AB
                real_images = torch.cat([L_batch, AB_batch], dim=1)
                fake_images = torch.cat([L_batch, AB_fake.detach()], dim=1)
                
                # Discriminator predictions
                pred_real = self.discriminator(real_images)
                pred_fake = self.discriminator(fake_images)
                
                # Discriminator losses
                loss_d_real = self.gan_loss(pred_real, True)
                loss_d_fake = self.gan_loss(pred_fake, False)
                loss_d = (loss_d_real + loss_d_fake) * 0.5
            
            # Backward pass for discriminator
            if self.use_amp:
                self.scaler_d.scale(loss_d).backward()
                self.scaler_d.step(self.optimizer_d)
                self.scaler_d.update()
            else:
                loss_d.backward()
                self.optimizer_d.step()
            
            # ==================== Train Generator ====================
            self.optimizer_g.zero_grad()
            
            with autocast(enabled=self.use_amp):
                # Generate fake images
                AB_fake = self.generator(L_batch)
                fake_images = torch.cat([L_batch, AB_fake], dim=1)
                
                # Discriminator prediction on fake images
                pred_fake = self.discriminator(fake_images)
                
                # Generator losses
                loss_g_gan = self.gan_loss(pred_fake, True)  # Fool discriminator
                loss_g_l1 = self.l1_loss(AB_fake, AB_batch) * self.lambda_l1
                loss_g = loss_g_gan + loss_g_l1
            
            # Backward pass for generator
            if self.use_amp:
                self.scaler_g.scale(loss_g).backward()
                self.scaler_g.step(self.optimizer_g)
                self.scaler_g.update()
            else:
                loss_g.backward()
                self.optimizer_g.step()
            
            # Accumulate losses
            epoch_g_loss += loss_g.item()
            epoch_d_loss += loss_d.item()
            
            # Update progress bar
            pbar.set_postfix({
                'G_loss': loss_g.item(),
                'D_loss': loss_d.item(),
                'G_GAN': loss_g_gan.item(),
                'G_L1': loss_g_l1.item()
            })
            
            # Logging
            if self.global_step % self.config['training']['log_frequency'] == 0:
                self.writer.add_scalar('train/loss_g', loss_g.item(), self.global_step)
                self.writer.add_scalar('train/loss_d', loss_d.item(), self.global_step)
                self.writer.add_scalar('train/loss_g_gan', loss_g_gan.item(), self.global_step)
                self.writer.add_scalar('train/loss_g_l1', loss_g_l1.item(), self.global_step)
            
            # Generate samples
            if self.global_step % self.config['training']['sample_frequency'] == 0:
                with torch.no_grad():
                    self.generate_samples(L_batch, AB_batch, AB_fake)
            
            self.global_step += 1
        
        # Average losses
        avg_g_loss = epoch_g_loss / len(self.train_loader)
        avg_d_loss = epoch_d_loss / len(self.train_loader)
        
        return avg_g_loss, avg_d_loss
    
    @torch.no_grad()
    def validate(self):
        """Validate on validation set."""
        self.generator.eval()
        
        val_g_loss = 0.0
        val_l1_loss = 0.0
        
        for L_batch, AB_batch in self.val_loader:
            L_batch = L_batch.to(self.device)
            AB_batch = AB_batch.to(self.device)
            
            # Generate predictions
            AB_fake = self.generator(L_batch)
            
            # Calculate losses
            loss_l1 = self.l1_loss(AB_fake, AB_batch)
            val_l1_loss += loss_l1.item()
        
        avg_l1_loss = val_l1_loss / len(self.val_loader)
        
        # Log validation metrics
        self.writer.add_scalar('val/loss_l1', avg_l1_loss, self.epoch)
        
        print(f'Validation L1 Loss: {avg_l1_loss:.4f}')
        
        return avg_l1_loss
    
    @torch.no_grad()
    def generate_samples(self, L_batch, AB_batch, AB_fake):
        """Generate and save sample images."""
        save_path = f'samples/epoch_{self.epoch}_step_{self.global_step}.png'
        save_comparison_grid(L_batch, AB_batch, AB_fake, save_path, num_images=4)
    
    def save_checkpoint(self, filename=None):
        """Save model checkpoint."""
        if filename is None:
            filename = f'checkpoint_epoch_{self.epoch}.pth'
        
        checkpoint_path = os.path.join(
            self.config['training']['checkpoint_dir'],
            filename
        )
        
        torch.save({
            'epoch': self.epoch,
            'global_step': self.global_step,
            'generator_state_dict': self.generator.state_dict(),
            'discriminator_state_dict': self.discriminator.state_dict(),
            'optimizer_g_state_dict': self.optimizer_g.state_dict(),
            'optimizer_d_state_dict': self.optimizer_d.state_dict(),
            'scheduler_g_state_dict': self.scheduler_g.state_dict(),
            'scheduler_d_state_dict': self.scheduler_d.state_dict(),
        }, checkpoint_path)
        
        print(f'Checkpoint saved: {checkpoint_path}')
    
    def load_checkpoint(self, checkpoint_path):
        """Load model checkpoint."""
        checkpoint = torch.load(checkpoint_path, map_location=self.device)
        
        self.generator.load_state_dict(checkpoint['generator_state_dict'])
        self.discriminator.load_state_dict(checkpoint['discriminator_state_dict'])
        self.optimizer_g.load_state_dict(checkpoint['optimizer_g_state_dict'])
        self.optimizer_d.load_state_dict(checkpoint['optimizer_d_state_dict'])
        self.scheduler_g.load_state_dict(checkpoint['scheduler_g_state_dict'])
        self.scheduler_d.load_state_dict(checkpoint['scheduler_d_state_dict'])
        
        self.epoch = checkpoint['epoch']
        self.global_step = checkpoint['global_step']
        
        print(f'Checkpoint loaded: {checkpoint_path}')
    
    def train(self, num_epochs=None):
        """
        Main training loop.
        
        Args:
            num_epochs: Number of epochs to train (uses config if None)
        """
        if num_epochs is None:
            num_epochs = self.config['training']['num_epochs']
        
        start_epoch = self.epoch
        
        for epoch in range(start_epoch, num_epochs):
            self.epoch = epoch
            
            # Train for one epoch
            avg_g_loss, avg_d_loss = self.train_epoch()
            
            print(f'\nEpoch {epoch}: G_loss={avg_g_loss:.4f}, D_loss={avg_d_loss:.4f}')
            
            # Validate
            val_loss = self.validate()
            
            # Update learning rates
            self.scheduler_g.step()
            self.scheduler_d.step()
            
            # Save checkpoint
            if (epoch + 1) % self.config['training']['save_frequency'] == 0:
                self.save_checkpoint()
            
            # Save best model based on validation loss
            if epoch == start_epoch or val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                self.save_checkpoint('best_model.pth')
        
        print('Training completed!')
        self.writer.close()