"""Optimizer and scheduler utilities for MindAI training.

This module provides functions to create optimizers and learning rate schedulers
for training MindAI models.
"""

import torch
from torch.optim import AdamW, SGD, Adam
from torch.optim.lr_scheduler import (
    CosineAnnealingLR, 
    LinearLR, 
    StepLR, 
    ExponentialLR,
    CosineAnnealingWarmRestarts
)
from typing import Optional

from mindal.core.config import TrainingConfig


def get_optimizer(model: torch.nn.Module, config: TrainingConfig) -> torch.optim.Optimizer:
    """Get optimizer based on configuration.
    
    Args:
        model: The model to optimize
        config: Training configuration
        
    Returns:
        Configured optimizer
    """
    optimizer_name = config.optimizer.lower()
    
    if optimizer_name == "adamw":
        return AdamW(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
    elif optimizer_name == "adam":
        return Adam(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            betas=(0.9, 0.999),
            eps=1e-8
        )
    elif optimizer_name == "sgd":
        return SGD(
            model.parameters(),
            lr=config.learning_rate,
            weight_decay=config.weight_decay,
            momentum=0.9
        )
    else:
        raise ValueError(f"Unsupported optimizer: {optimizer_name}")


def get_scheduler(
    optimizer: torch.optim.Optimizer, 
    config: TrainingConfig
) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
    """Get learning rate scheduler based on configuration.
    
    Args:
        optimizer: The optimizer to schedule
        config: Training configuration
        
    Returns:
        Configured scheduler or None
    """
    if not hasattr(config, 'lr_scheduler') or config.lr_scheduler is None:
        return None
        
    scheduler_name = config.lr_scheduler.lower()
    
    if scheduler_name == "cosine":
        return CosineAnnealingLR(
            optimizer,
            T_max=config.num_epochs,
            eta_min=config.learning_rate * 0.01
        )
    elif scheduler_name == "linear":
        return LinearLR(
            optimizer,
            start_factor=1.0,
            end_factor=0.0,
            total_iters=config.num_epochs
        )
    elif scheduler_name == "step":
        return StepLR(
            optimizer,
            step_size=config.num_epochs // 3,
            gamma=0.1
        )
    elif scheduler_name == "exponential":
        return ExponentialLR(
            optimizer,
            gamma=0.95
        )
    elif scheduler_name == "cosine_restarts":
        return CosineAnnealingWarmRestarts(
            optimizer,
            T_0=config.num_epochs // 4,
            T_mult=2
        )
    else:
        return None