"""Training callbacks for MindAI models.

This module provides callback classes for monitoring and controlling
the training process of MindAI models.
"""

import os
import logging
from abc import ABC, abstractmethod
from typing import Dict, Any, Optional
from pathlib import Path

import torch

logger = logging.getLogger(__name__)


class TrainingCallback(ABC):
    """Base class for training callbacks."""
    
    def on_init_end(self, trainer):
        """Called at the end of trainer initialization."""
        pass
    
    def on_train_begin(self, trainer):
        """Called at the beginning of training."""
        pass
    
    def on_train_end(self, trainer):
        """Called at the end of training."""
        pass
    
    def on_epoch_begin(self, trainer, epoch: int):
        """Called at the beginning of each epoch."""
        pass
    
    def on_epoch_end(self, trainer, epoch: int, logs: Dict[str, Any]):
        """Called at the end of each epoch."""
        pass
    
    def on_step_begin(self, trainer, step: int):
        """Called at the beginning of each training step."""
        pass
    
    def on_step_end(self, trainer, logs: Dict[str, Any]):
        """Called at the end of each training step."""
        pass
    
    def on_evaluate_begin(self, trainer):
        """Called at the beginning of evaluation."""
        pass
    
    def on_evaluate_end(self, trainer, logs: Dict[str, Any]):
        """Called at the end of evaluation."""
        pass


class EarlyStoppingCallback(TrainingCallback):
    """Callback for early stopping based on evaluation metrics."""
    
    def __init__(self, 
                 patience: int = 3,
                 metric: str = "eval_loss",
                 mode: str = "min",
                 min_delta: float = 0.0):
        self.patience = patience
        self.metric = metric
        self.mode = mode
        self.min_delta = min_delta
        self.best_score = None
        self.counter = 0
        self.should_stop = False
    
    def on_evaluate_end(self, trainer, logs: Dict[str, Any]):
        if self.metric not in logs:
            return
        
        current_score = logs[self.metric]
        
        if self.best_score is None:
            self.best_score = current_score
        elif self._is_improvement(current_score):
            self.best_score = current_score
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
                logger.info(f"Early stopping triggered after {self.counter} epochs without improvement")
    
    def _is_improvement(self, current_score: float) -> bool:
        if self.mode == "min":
            return current_score < self.best_score - self.min_delta
        else:
            return current_score > self.best_score + self.min_delta


class ModelCheckpointCallback(TrainingCallback):
    """Callback for saving model checkpoints."""
    
    def __init__(self,
                 checkpoint_dir: str,
                 save_best_only: bool = True,
                 metric: str = "eval_loss",
                 mode: str = "min",
                 save_frequency: int = 1):
        self.checkpoint_dir = Path(checkpoint_dir)
        self.checkpoint_dir.mkdir(parents=True, exist_ok=True)
        self.save_best_only = save_best_only
        self.metric = metric
        self.mode = mode
        self.save_frequency = save_frequency
        self.best_score = None
    
    def on_epoch_end(self, trainer, epoch: int, logs: Dict[str, Any]):
        if not self.save_best_only or epoch % self.save_frequency == 0:
            self._save_checkpoint(trainer, epoch, logs, "latest")
        
        if self.save_best_only and self.metric in logs:
            current_score = logs[self.metric]
            
            if self.best_score is None or self._is_improvement(current_score):
                self.best_score = current_score
                self._save_checkpoint(trainer, epoch, logs, "best")
    
    def _save_checkpoint(self, trainer, epoch: int, logs: Dict[str, Any], suffix: str):
        checkpoint_path = self.checkpoint_dir / f"checkpoint_{suffix}.pt"
        
        checkpoint = {
            'model_state_dict': trainer.model.state_dict(),
            'optimizer_state_dict': trainer.optimizer.state_dict(),
            'epoch': epoch,
            'global_step': trainer.global_step,
            'logs': logs
        }
        
        if trainer.scheduler is not None:
            checkpoint['scheduler_state_dict'] = trainer.scheduler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved: {checkpoint_path}")
    
    def _is_improvement(self, current_score: float) -> bool:
        if self.mode == "min":
            return current_score < self.best_score
        else:
            return current_score > self.best_score


class LearningRateSchedulerCallback(TrainingCallback):
    """Callback for learning rate scheduling."""
    
    def __init__(self, scheduler):
        self.scheduler = scheduler
    
    def on_step_end(self, trainer, logs: Dict[str, Any]):
        if self.scheduler is not None:
            self.scheduler.step()
            logs['learning_rate'] = self.scheduler.get_last_lr()[0]


class WandbCallback(TrainingCallback):
    """Callback for Weights & Biases logging."""
    
    def __init__(self, project: str, name: Optional[str] = None, config: Optional[Dict] = None):
        self.project = project
        self.name = name
        self.config = config
        self.wandb = None
    
    def on_train_begin(self, trainer):
        try:
            import wandb
            self.wandb = wandb
            wandb.init(
                project=self.project,
                name=self.name,
                config=self.config
            )
            logger.info("Weights & Biases logging initialized")
        except ImportError:
            logger.warning("wandb not installed, skipping W&B logging")
    
    def on_step_end(self, trainer, logs: Dict[str, Any]):
        if self.wandb is not None:
            self.wandb.log(logs, step=trainer.global_step)
    
    def on_epoch_end(self, trainer, epoch: int, logs: Dict[str, Any]):
        if self.wandb is not None:
            epoch_logs = {f"epoch_{k}": v for k, v in logs.items()}
            epoch_logs['epoch'] = epoch
            self.wandb.log(epoch_logs, step=trainer.global_step)
    
    def on_train_end(self, trainer):
        if self.wandb is not None:
            self.wandb.finish()


class AutoCallbacks:
    """Automatic callback management for training.
    
    This class provides automatic setup and management of training callbacks
    based on configuration parameters.
    """
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.callbacks = []
    
    def setup_callbacks(self, output_dir: str) -> list:
        """Setup callbacks based on configuration.
        
        Args:
            output_dir: Directory for saving outputs
            
        Returns:
            List of configured callbacks
        """
        callbacks = []
        
        # Early stopping callback
        if self.config.get('early_stopping', {}).get('enabled', False):
            early_stopping_config = self.config['early_stopping']
            callbacks.append(EarlyStoppingCallback(
                patience=early_stopping_config.get('patience', 3),
                metric=early_stopping_config.get('metric', 'eval_loss'),
                mode=early_stopping_config.get('mode', 'min'),
                min_delta=early_stopping_config.get('min_delta', 0.0)
            ))
            logger.info("Added early stopping callback")
        
        # Model checkpoint callback
        if self.config.get('checkpointing', {}).get('enabled', True):
            checkpoint_config = self.config.get('checkpointing', {})
            checkpoint_dir = os.path.join(output_dir, 'checkpoints')
            callbacks.append(ModelCheckpointCallback(
                checkpoint_dir=checkpoint_dir,
                save_best_only=checkpoint_config.get('save_best_only', True),
                metric=checkpoint_config.get('metric', 'eval_loss'),
                mode=checkpoint_config.get('mode', 'min'),
                save_frequency=checkpoint_config.get('save_frequency', 1)
            ))
            logger.info(f"Added model checkpoint callback (dir: {checkpoint_dir})")
        
        # Weights & Biases callback
        if self.config.get('wandb', {}).get('enabled', False):
            wandb_config = self.config['wandb']
            callbacks.append(WandbCallback(
                project=wandb_config.get('project', 'mindai-training'),
                name=wandb_config.get('name'),
                config=wandb_config.get('config')
            ))
            logger.info("Added Weights & Biases callback")
        
        self.callbacks = callbacks
        return callbacks
    
    def get_callbacks(self) -> list:
        """Get the list of configured callbacks."""
        return self.callbacks
    
    @staticmethod
    def create_default_callbacks(output_dir: str, 
                               enable_early_stopping: bool = True,
                               enable_checkpointing: bool = True,
                               enable_wandb: bool = False,
                               wandb_project: str = "mindai-training") -> list:
        """Create a default set of callbacks.
        
        Args:
            output_dir: Directory for saving outputs
            enable_early_stopping: Whether to enable early stopping
            enable_checkpointing: Whether to enable model checkpointing
            enable_wandb: Whether to enable Weights & Biases logging
            wandb_project: W&B project name
            
        Returns:
            List of default callbacks
        """
        callbacks = []
        
        if enable_early_stopping:
            callbacks.append(EarlyStoppingCallback(
                patience=3,
                metric="eval_loss",
                mode="min"
            ))
        
        if enable_checkpointing:
            checkpoint_dir = os.path.join(output_dir, 'checkpoints')
            callbacks.append(ModelCheckpointCallback(
                checkpoint_dir=checkpoint_dir,
                save_best_only=True,
                metric="eval_loss",
                mode="min"
            ))
        
        if enable_wandb:
            callbacks.append(WandbCallback(
                project=wandb_project
            ))
        
        return callbacks