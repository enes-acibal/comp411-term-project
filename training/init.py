"""
Training components including loss functions and training loops.
"""

from .losses import GANLoss, L1Loss, PerceptualLoss
from .trainer import ColorizationTrainer

__all__ = [
    'GANLoss',
    'L1Loss',
    'PerceptualLoss',
    'ColorizationTrainer'
]