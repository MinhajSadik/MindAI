"""Learning rate schedulers for MindAI training.

This module provides various learning rate scheduling strategies:
- Linear warmup and decay
- Cosine annealing
- Polynomial decay
- Exponential decay
- Custom scheduling functions
"""

import math
import logging
from typing import Dict, Any, Optional, Union, Callable
from abc import ABC, abstractmethod

import torch
from torch.optim.lr_scheduler import (
    LambdaLR, 
    CosineAnnealingLR, 
    ExponentialLR,
    StepLR,
    MultiStepLR,
    ReduceLROnPlateau
)

logger = logging.getLogger(__name__)

class BaseScheduler(ABC):
    """Base class for learning rate schedulers."""
    
    def __init__(self, optimizer: torch.optim.Optimizer, **kwargs):
        self.optimizer = optimizer
        self.kwargs = kwargs
    
    @abstractmethod
    def get_scheduler(self):
        """Return the PyTorch scheduler instance."""
        pass

class LinearWarmupScheduler(BaseScheduler):
    """Linear warmup followed by linear decay."""
    
    def __init__(self, optimizer: torch.optim.Optimizer, 
                 warmup_steps: int, 
                 total_steps: int,
                 min_lr_ratio: float = 0.0,
                 **kwargs):
        super().__init__(optimizer, **kwargs)
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
    
    def get_scheduler(self):
        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, self.warmup_steps))
            else:
                # Linear decay
                progress = float(current_step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
                return max(self.min_lr_ratio, 1.0 - progress)
        
        return LambdaLR(self.optimizer, lr_lambda)

class CosineWarmupScheduler(BaseScheduler):
    """Cosine annealing with linear warmup."""
    
    def __init__(self, optimizer: torch.optim.Optimizer,
                 warmup_steps: int,
                 total_steps: int,
                 min_lr_ratio: float = 0.0,
                 **kwargs):
        super().__init__(optimizer, **kwargs)
        self.warmup_steps = warmup_steps
        self.total_steps = total_steps
        self.min_lr_ratio = min_lr_ratio
    
    def get_scheduler(self):
        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, self.warmup_steps))
            else:
                # Cosine annealing
                progress = float(current_step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
                cosine_decay = 0.5 * (1.0 + math.cos(math.pi * progress))
                return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * cosine_decay
        
        return LambdaLR(self.optimizer, lr_lambda)

class PolynomialScheduler(BaseScheduler):
    """Polynomial decay with optional warmup."""
    
    def __init__(self, optimizer: torch.optim.Optimizer,
                 total_steps: int,
                 power: float = 1.0,
                 warmup_steps: int = 0,
                 min_lr_ratio: float = 0.0,
                 **kwargs):
        super().__init__(optimizer, **kwargs)
        self.total_steps = total_steps
        self.power = power
        self.warmup_steps = warmup_steps
        self.min_lr_ratio = min_lr_ratio
    
    def get_scheduler(self):
        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, self.warmup_steps))
            else:
                # Polynomial decay
                progress = float(current_step - self.warmup_steps) / float(max(1, self.total_steps - self.warmup_steps))
                decay_factor = (1.0 - progress) ** self.power
                return self.min_lr_ratio + (1.0 - self.min_lr_ratio) * decay_factor
        
        return LambdaLR(self.optimizer, lr_lambda)

class InverseSquareRootScheduler(BaseScheduler):
    """Inverse square root decay with warmup (Transformer style)."""
    
    def __init__(self, optimizer: torch.optim.Optimizer,
                 warmup_steps: int,
                 **kwargs):
        super().__init__(optimizer, **kwargs)
        self.warmup_steps = warmup_steps
    
    def get_scheduler(self):
        def lr_lambda(current_step):
            if current_step < self.warmup_steps:
                # Linear warmup
                return float(current_step) / float(max(1, self.warmup_steps))
            else:
                # Inverse square root decay
                return float(self.warmup_steps) ** 0.5 / float(max(1, current_step)) ** 0.5
        
        return LambdaLR(self.optimizer, lr_lambda)

class NoamScheduler(BaseScheduler):
    """Noam scheduler from 'Attention is All You Need'."""
    
    def __init__(self, optimizer: torch.optim.Optimizer,
                 d_model: int,
                 warmup_steps: int = 4000,
                 **kwargs):
        super().__init__(optimizer, **kwargs)
        self.d_model = d_model
        self.warmup_steps = warmup_steps
    
    def get_scheduler(self):
        def lr_lambda(current_step):
            current_step = max(1, current_step)  # Avoid division by zero
            scale = self.d_model ** (-0.5)
            step_scale = min(current_step ** (-0.5), current_step * (self.warmup_steps ** (-1.5)))
            return scale * step_scale
        
        return LambdaLR(self.optimizer, lr_lambda)

def get_scheduler(optimizer: torch.optim.Optimizer, 
                 scheduler_config: Dict[str, Any]) -> torch.optim.lr_scheduler._LRScheduler:
    """Factory function to create learning rate schedulers.
    
    Args:
        optimizer: PyTorch optimizer
        scheduler_config: Configuration dictionary with scheduler parameters
        
    Returns:
        PyTorch learning rate scheduler
        
    Example:
        scheduler_config = {
            'type': 'cosine_warmup',
            'warmup_steps': 1000,
            'total_steps': 10000,
            'min_lr_ratio': 0.1
        }
    """
    scheduler_type = scheduler_config.get('type', 'linear_warmup')
    
    logger.info(f"Creating {scheduler_type} scheduler")
    
    if scheduler_type == 'linear_warmup':
        scheduler_cls = LinearWarmupScheduler
    elif scheduler_type == 'cosine_warmup':
        scheduler_cls = CosineWarmupScheduler
    elif scheduler_type == 'polynomial':
        scheduler_cls = PolynomialScheduler
    elif scheduler_type == 'inverse_sqrt':
        scheduler_cls = InverseSquareRootScheduler
    elif scheduler_type == 'noam':
        scheduler_cls = NoamScheduler
    elif scheduler_type == 'cosine':
        return CosineAnnealingLR(
            optimizer,
            T_max=scheduler_config.get('T_max', 1000),
            eta_min=scheduler_config.get('eta_min', 0)
        )
    elif scheduler_type == 'exponential':
        return ExponentialLR(
            optimizer,
            gamma=scheduler_config.get('gamma', 0.95)
        )
    elif scheduler_type == 'step':
        return StepLR(
            optimizer,
            step_size=scheduler_config.get('step_size', 1000),
            gamma=scheduler_config.get('gamma', 0.1)
        )
    elif scheduler_type == 'multistep':
        return MultiStepLR(
            optimizer,
            milestones=scheduler_config.get('milestones', [1000, 2000]),
            gamma=scheduler_config.get('gamma', 0.1)
        )
    elif scheduler_type == 'plateau':
        return ReduceLROnPlateau(
            optimizer,
            mode=scheduler_config.get('mode', 'min'),
            factor=scheduler_config.get('factor', 0.1),
            patience=scheduler_config.get('patience', 10),
            threshold=scheduler_config.get('threshold', 1e-4)
        )
    elif scheduler_type == 'constant':
        # Constant learning rate (no scheduling)
        return LambdaLR(optimizer, lambda step: 1.0)
    else:
        raise ValueError(f"Unknown scheduler type: {scheduler_type}")
    
    # Create custom scheduler
    config_copy = scheduler_config.copy()
    config_copy.pop('type', None)
    
    scheduler_instance = scheduler_cls(optimizer, **config_copy)
    return scheduler_instance.get_scheduler()

def get_scheduler_info() -> Dict[str, Dict[str, Any]]:
    """Get information about available schedulers.
    
    Returns:
        Dictionary with scheduler information
    """
    return {
        'linear_warmup': {
            'description': 'Linear warmup followed by linear decay',
            'params': ['warmup_steps', 'total_steps', 'min_lr_ratio']
        },
        'cosine_warmup': {
            'description': 'Linear warmup followed by cosine annealing',
            'params': ['warmup_steps', 'total_steps', 'min_lr_ratio']
        },
        'polynomial': {
            'description': 'Polynomial decay with optional warmup',
            'params': ['total_steps', 'power', 'warmup_steps', 'min_lr_ratio']
        },
        'inverse_sqrt': {
            'description': 'Inverse square root decay (Transformer style)',
            'params': ['warmup_steps']
        },
        'noam': {
            'description': 'Noam scheduler from Attention is All You Need',
            'params': ['d_model', 'warmup_steps']
        },
        'cosine': {
            'description': 'Cosine annealing without warmup',
            'params': ['T_max', 'eta_min']
        },
        'exponential': {
            'description': 'Exponential decay',
            'params': ['gamma']
        },
        'step': {
            'description': 'Step decay',
            'params': ['step_size', 'gamma']
        },
        'multistep': {
            'description': 'Multi-step decay',
            'params': ['milestones', 'gamma']
        },
        'plateau': {
            'description': 'Reduce on plateau',
            'params': ['mode', 'factor', 'patience', 'threshold']
        },
        'constant': {
            'description': 'Constant learning rate',
            'params': []
        }
    }

# Convenience functions for common scheduler configurations
def create_warmup_cosine_scheduler(optimizer: torch.optim.Optimizer,
                                 warmup_steps: int,
                                 total_steps: int,
                                 min_lr_ratio: float = 0.0):
    """Create a cosine scheduler with linear warmup."""
    config = {
        'type': 'cosine_warmup',
        'warmup_steps': warmup_steps,
        'total_steps': total_steps,
        'min_lr_ratio': min_lr_ratio
    }
    return get_scheduler(optimizer, config)

def create_transformer_scheduler(optimizer: torch.optim.Optimizer,
                               d_model: int,
                               warmup_steps: int = 4000):
    """Create a Transformer-style (Noam) scheduler."""
    config = {
        'type': 'noam',
        'd_model': d_model,
        'warmup_steps': warmup_steps
    }
    return get_scheduler(optimizer, config)

def create_linear_scheduler(optimizer: torch.optim.Optimizer,
                          warmup_steps: int,
                          total_steps: int,
                          min_lr_ratio: float = 0.0):
    """Create a linear scheduler with warmup."""
    config = {
        'type': 'linear_warmup',
        'warmup_steps': warmup_steps,
        'total_steps': total_steps,
        'min_lr_ratio': min_lr_ratio
    }
    return get_scheduler(optimizer, config)