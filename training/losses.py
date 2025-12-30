"""
Loss functions for GAN training.
"""

import torch
import torch.nn as nn
import torchvision.models as models


class GANLoss(nn.Module):
    """
    GAN loss function supporting different GAN objectives.
    """
    
    def __init__(self, gan_mode='vanilla', target_real_label=1.0, target_fake_label=0.0):
        """
        Args:
            gan_mode: Type of GAN loss ('vanilla' for BCE, 'lsgan' for MSE)
            target_real_label: Label for real images
            target_fake_label: Label for fake images
        """
        super(GANLoss, self).__init__()
        
        self.register_buffer('real_label', torch.tensor(target_real_label))
        self.register_buffer('fake_label', torch.tensor(target_fake_label))
        
        self.gan_mode = gan_mode
        
        if gan_mode == 'vanilla':
            self.loss = nn.BCEWithLogitsLoss()
        elif gan_mode == 'lsgan':
            self.loss = nn.MSELoss()
        else:
            raise NotImplementedError(f'GAN mode {gan_mode} not implemented')
    
    def get_target_tensor(self, prediction, target_is_real):
        """
        Create target tensor with same size as prediction.
        
        Args:
            prediction: Discriminator output
            target_is_real: Whether target is real or fake
            
        Returns:
            Target tensor
        """
        if target_is_real:
            target_tensor = self.real_label
        else:
            target_tensor = self.fake_label
        
        return target_tensor.expand_as(prediction)
    
    def __call__(self, prediction, target_is_real):
        """
        Calculate loss.
        
        Args:
            prediction: Discriminator output
            target_is_real: Whether calculating loss for real or fake images
            
        Returns:
            Loss value
        """
        target_tensor = self.get_target_tensor(prediction, target_is_real)
        loss = self.loss(prediction, target_tensor)
        return loss


class L1Loss(nn.Module):
    """L1 loss for pixel-wise comparison."""
    
    def __init__(self):
        super(L1Loss, self).__init__()
        self.loss = nn.L1Loss()
    
    def forward(self, prediction, target):
        """
        Calculate L1 loss.
        
        Args:
            prediction: Predicted AB channels
            target: Ground truth AB channels
            
        Returns:
            L1 loss value
        """
        return self.loss(prediction, target)


class PerceptualLoss(nn.Module):
    """
    Perceptual loss using VGG features (optional, for enhanced quality).
    """
    
    def __init__(self, device='cuda'):
        super(PerceptualLoss, self).__init__()
        
        # Use VGG16 pretrained on ImageNet
        vgg = models.vgg16(pretrained=True).features
        
        # Use relu2_2 layer (layer 8)
        self.feature_extractor = nn.Sequential(*list(vgg.children())[:9]).to(device)
        
        # Freeze parameters
        for param in self.feature_extractor.parameters():
            param.requires_grad = False
        
        self.feature_extractor.eval()
        self.criterion = nn.L1Loss()
    
    def forward(self, prediction, target):
        """
        Calculate perceptual loss.
        
        Args:
            prediction: Predicted RGB images
            target: Ground truth RGB images
            
        Returns:
            Perceptual loss value
        """
        # Extract features
        pred_features = self.feature_extractor(prediction)
        target_features = self.feature_extractor(target)
        
        # Calculate L1 loss on features
        loss = self.criterion(pred_features, target_features)
        return loss