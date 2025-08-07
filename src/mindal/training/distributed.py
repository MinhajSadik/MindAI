"""Distributed training utilities for MindAI models.

This module provides support for distributed training across multiple GPUs
and nodes using PyTorch's distributed training capabilities.
"""

import os
import logging
from typing import Optional, Dict, Any

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler

from mindal.training.trainer import MindAITrainer
from mindal.core.config import TrainingConfig
from mindal.core.base import BaseModel

logger = logging.getLogger(__name__)


class DistributedTrainer(MindAITrainer):
    """Distributed trainer for MindAI models.
    
    Extends the base MindAITrainer to support distributed training
    across multiple GPUs and nodes.
    """
    
    def __init__(self,
                 model: BaseModel,
                 config: TrainingConfig,
                 train_dataloader: DataLoader,
                 eval_dataloader: Optional[DataLoader] = None,
                 **kwargs):
        
        # Initialize distributed training
        self.world_size = int(os.environ.get('WORLD_SIZE', 1))
        self.rank = int(os.environ.get('RANK', 0))
        self.local_rank = int(os.environ.get('LOCAL_RANK', 0))
        
        if self.world_size > 1:
            self._setup_distributed()
        
        # Set device for this process
        if torch.cuda.is_available():
            torch.cuda.set_device(self.local_rank)
            self.device = torch.device(f'cuda:{self.local_rank}')
        else:
            self.device = torch.device('cpu')
        
        # Move model to device before wrapping with DDP
        model = model.to(self.device)
        
        # Wrap model with DDP if distributed
        if self.world_size > 1:
            model = DDP(model, device_ids=[self.local_rank])
        
        # Initialize parent class
        super().__init__(model, config, train_dataloader, eval_dataloader, **kwargs)
        
        logger.info(f"Distributed trainer initialized: rank {self.rank}/{self.world_size}")
    
    def _setup_distributed(self):
        """Initialize distributed training."""
        backend = 'nccl' if torch.cuda.is_available() else 'gloo'
        
        if not dist.is_initialized():
            dist.init_process_group(
                backend=backend,
                init_method='env://',
                world_size=self.world_size,
                rank=self.rank
            )
        
        logger.info(f"Distributed training initialized with backend: {backend}")
    
    def train(self) -> Dict[str, Any]:
        """Run distributed training."""
        # Ensure all processes start training at the same time
        if self.world_size > 1:
            dist.barrier()
        
        # Run training
        results = super().train()
        
        # Synchronize at the end
        if self.world_size > 1:
            dist.barrier()
        
        return results
    
    def evaluate(self) -> Dict[str, float]:
        """Run distributed evaluation."""
        if self.world_size > 1:
            dist.barrier()
        
        eval_metrics = super().evaluate()
        
        # Aggregate metrics across all processes
        if self.world_size > 1:
            eval_metrics = self._aggregate_metrics(eval_metrics)
        
        return eval_metrics
    
    def _aggregate_metrics(self, metrics: Dict[str, float]) -> Dict[str, float]:
        """Aggregate metrics across all distributed processes."""
        aggregated_metrics = {}
        
        for key, value in metrics.items():
            # Convert to tensor for all_reduce
            tensor = torch.tensor(value, device=self.device)
            
            # Sum across all processes
            dist.all_reduce(tensor, op=dist.ReduceOp.SUM)
            
            # Average by world size
            aggregated_metrics[key] = (tensor / self.world_size).item()
        
        return aggregated_metrics
    
    def save_checkpoint(self, checkpoint_path: str, **kwargs):
        """Save checkpoint (only on rank 0)."""
        if self.rank == 0:
            # Get the underlying model if wrapped with DDP
            model_to_save = self.model.module if hasattr(self.model, 'module') else self.model
            
            # Temporarily replace self.model for saving
            original_model = self.model
            self.model = model_to_save
            
            super().save_checkpoint(checkpoint_path, **kwargs)
            
            # Restore original model
            self.model = original_model
    
    def cleanup(self):
        """Clean up distributed training."""
        if self.world_size > 1 and dist.is_initialized():
            dist.destroy_process_group()
            logger.info("Distributed training cleaned up")


def setup_distributed_sampler(dataset, world_size: int, rank: int, shuffle: bool = True):
    """Setup distributed sampler for dataset.
    
    Args:
        dataset: Dataset to sample from
        world_size: Total number of processes
        rank: Rank of current process
        shuffle: Whether to shuffle the dataset
        
    Returns:
        DistributedSampler instance
    """
    return DistributedSampler(
        dataset,
        num_replicas=world_size,
        rank=rank,
        shuffle=shuffle
    )


def is_distributed() -> bool:
    """Check if distributed training is enabled."""
    return dist.is_available() and dist.is_initialized()


def get_world_size() -> int:
    """Get the world size for distributed training."""
    if is_distributed():
        return dist.get_world_size()
    return 1


def get_rank() -> int:
    """Get the rank of current process."""
    if is_distributed():
        return dist.get_rank()
    return 0


def barrier():
    """Synchronize all processes."""
    if is_distributed():
        dist.barrier()