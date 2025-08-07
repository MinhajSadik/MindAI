"""Main trainer implementation for MindAI models.

This module provides a comprehensive trainer class that supports:
- Training and evaluation loops
- Gradient accumulation and mixed precision
- Learning rate scheduling
- Checkpoint management
- Logging and monitoring
- Distributed training support
"""

import os
import time
import logging
from typing import Dict, List, Optional, Union, Any, Callable
from pathlib import Path

import torch
import torch.nn as nn
from torch.utils.data import DataLoader
from torch.cuda.amp import GradScaler, autocast
from torch.nn.parallel import DistributedDataParallel as DDP

from mindal.core.base import BaseTrainer, BaseModel
from mindal.core.config import TrainingConfig
from mindal.core.utils import (
    get_device, save_checkpoint, load_checkpoint,
    count_parameters, get_model_size, format_number,
    setup_logging, clear_gpu_cache
)
from mindal.training.optimizers import get_optimizer, get_scheduler
from mindal.training.metrics import compute_metrics
from mindal.training.callbacks import TrainingCallback

logger = logging.getLogger(__name__)


class MindAITrainer(BaseTrainer):
    """Comprehensive trainer for MindAI models.
    
    This trainer provides advanced training capabilities including:
    - Mixed precision training with automatic loss scaling
    - Gradient accumulation for large batch sizes
    - Learning rate scheduling with warmup
    - Comprehensive logging and monitoring
    - Automatic checkpoint management
    - Evaluation during training
    - Early stopping support
    """
    
    def __init__(
        self,
        model: BaseModel,
        config: TrainingConfig,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        callbacks: Optional[List[TrainingCallback]] = None,
        **kwargs
    ):
        super().__init__(model, config, train_dataloader, eval_dataloader)
        
        self.config = config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.callbacks = callbacks or []
        
        # Setup device and model
        self.device = get_device()
        self.model = model.to(self.device)
        
        # Setup mixed precision training
        self.use_amp = config.use_mixed_precision and torch.cuda.is_available()
        self.scaler = GradScaler() if self.use_amp else None
        
        # Setup optimizer and scheduler
        self.optimizer = get_optimizer(self.model, config)
        self.scheduler = get_scheduler(self.optimizer, config)
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_metric = float('inf') if config.metric_for_best_model_lower_is_better else float('-inf')
        self.early_stopping_counter = 0
        
        # Setup logging
        setup_logging(config.logging_level)
        
        # Create output directory
        os.makedirs(config.output_dir, exist_ok=True)
        
        # Log model information
        num_params = count_parameters(self.model)
        model_size = get_model_size(self.model)
        logger.info(f"Model loaded with {format_number(num_params)} parameters ({model_size:.2f}MB)")
        
        # Initialize callbacks
        for callback in self.callbacks:
            callback.on_init_end(self)
    
    def train(self) -> Dict[str, Any]:
        """Main training loop.
        
        Returns:
            Dictionary containing training statistics and metrics.
        """
        logger.info("Starting training...")
        start_time = time.time()
        
        # Call training start callbacks
        for callback in self.callbacks:
            callback.on_train_begin(self)
        
        try:
            for epoch in range(self.config.num_epochs):
                self.epoch = epoch
                
                # Call epoch start callbacks
                for callback in self.callbacks:
                    callback.on_epoch_begin(self)
                
                # Training epoch
                train_metrics = self._train_epoch()
                
                # Evaluation epoch
                eval_metrics = {}
                if self.eval_dataloader is not None and (epoch + 1) % self.config.eval_steps == 0:
                    eval_metrics = self._eval_epoch()
                
                # Combine metrics
                epoch_metrics = {**train_metrics, **eval_metrics}
                
                # Call epoch end callbacks
                for callback in self.callbacks:
                    callback.on_epoch_end(self, epoch_metrics)
                
                # Check for early stopping
                if self._should_stop_early(eval_metrics):
                    logger.info(f"Early stopping triggered at epoch {epoch + 1}")
                    break
                
                # Save checkpoint
                if (epoch + 1) % self.config.save_steps == 0:
                    self._save_checkpoint(epoch_metrics)
                
                # Clear GPU cache
                if torch.cuda.is_available():
                    clear_gpu_cache()
        
        except KeyboardInterrupt:
            logger.info("Training interrupted by user")
        
        except Exception as e:
            logger.error(f"Training failed with error: {e}")
            raise
        
        finally:
            # Call training end callbacks
            for callback in self.callbacks:
                callback.on_train_end(self)
        
        total_time = time.time() - start_time
        logger.info(f"Training completed in {total_time:.2f} seconds")
        
        return {
            "total_time": total_time,
            "epochs_completed": self.epoch + 1,
            "global_steps": self.global_step,
            "best_metric": self.best_metric,
        }
    
    def _train_epoch(self) -> Dict[str, float]:
        """Train for one epoch.
        
        Returns:
            Dictionary containing training metrics for the epoch.
        """
        self.model.train()
        total_loss = 0.0
        total_steps = 0
        
        for step, batch in enumerate(self.train_dataloader):
            # Call step start callbacks
            for callback in self.callbacks:
                callback.on_step_begin(self, batch)
            
            # Move batch to device
            batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
            
            # Forward pass with mixed precision
            with autocast(enabled=self.use_amp):
                outputs = self.model(**batch)
                loss = outputs["loss"]
                
                # Scale loss for gradient accumulation
                if self.config.gradient_accumulation_steps > 1:
                    loss = loss / self.config.gradient_accumulation_steps
            
            # Backward pass
            if self.use_amp:
                self.scaler.scale(loss).backward()
            else:
                loss.backward()
            
            # Gradient accumulation
            if (step + 1) % self.config.gradient_accumulation_steps == 0:
                # Gradient clipping
                if self.config.max_grad_norm > 0:
                    if self.use_amp:
                        self.scaler.unscale_(self.optimizer)
                    torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.config.max_grad_norm)
                
                # Optimizer step
                if self.use_amp:
                    self.scaler.step(self.optimizer)
                    self.scaler.update()
                else:
                    self.optimizer.step()
                
                # Scheduler step
                if self.scheduler is not None:
                    self.scheduler.step()
                
                # Zero gradients
                self.optimizer.zero_grad()
                
                self.global_step += 1
            
            # Accumulate metrics
            total_loss += loss.item() * self.config.gradient_accumulation_steps
            total_steps += 1
            
            # Call step end callbacks
            step_metrics = {
                "train_loss": loss.item() * self.config.gradient_accumulation_steps,
                "learning_rate": self.optimizer.param_groups[0]["lr"],
                "global_step": self.global_step,
            }
            
            for callback in self.callbacks:
                callback.on_step_end(self, step_metrics)
            
            # Logging
            if self.global_step % self.config.logging_steps == 0:
                avg_loss = total_loss / total_steps
                logger.info(
                    f"Epoch {self.epoch + 1}, Step {self.global_step}, "
                    f"Loss: {avg_loss:.4f}, LR: {self.optimizer.param_groups[0]['lr']:.2e}"
                )
        
        # Calculate epoch metrics
        avg_loss = total_loss / total_steps if total_steps > 0 else 0.0
        
        return {
            "train_loss": avg_loss,
            "train_steps": total_steps,
        }
    
    def _eval_epoch(self) -> Dict[str, float]:
        """Evaluate for one epoch.
        
        Returns:
            Dictionary containing evaluation metrics.
        """
        self.model.eval()
        total_loss = 0.0
        total_steps = 0
        all_predictions = []
        all_labels = []
        
        with torch.no_grad():
            for batch in self.eval_dataloader:
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # Forward pass
                with autocast(enabled=self.use_amp):
                    outputs = self.model(**batch)
                    loss = outputs["loss"]
                
                # Accumulate metrics
                total_loss += loss.item()
                total_steps += 1
                
                # Collect predictions and labels for metrics
                if "labels" in batch:
                    logits = outputs["logits"]
                    predictions = torch.argmax(logits, dim=-1)
                    all_predictions.extend(predictions.cpu().numpy().flatten())
                    all_labels.extend(batch["labels"].cpu().numpy().flatten())
        
        # Calculate metrics
        avg_loss = total_loss / total_steps if total_steps > 0 else 0.0
        eval_metrics = {"eval_loss": avg_loss}
        
        # Compute additional metrics if available
        if all_predictions and all_labels:
            additional_metrics = compute_metrics(all_predictions, all_labels)
            eval_metrics.update({f"eval_{k}": v for k, v in additional_metrics.items()})
        
        logger.info(f"Evaluation - Loss: {avg_loss:.4f}")
        
        return eval_metrics
    
    def _should_stop_early(self, eval_metrics: Dict[str, float]) -> bool:
        """Check if training should stop early based on evaluation metrics.
        
        Args:
            eval_metrics: Dictionary containing evaluation metrics.
            
        Returns:
            True if training should stop early, False otherwise.
        """
        if not eval_metrics or self.config.early_stopping_patience <= 0:
            return False
        
        metric_name = f"eval_{self.config.metric_for_best_model}"
        if metric_name not in eval_metrics:
            return False
        
        current_metric = eval_metrics[metric_name]
        
        # Check if current metric is better than best metric
        is_better = (
            current_metric < self.best_metric
            if self.config.metric_for_best_model_lower_is_better
            else current_metric > self.best_metric
        )
        
        if is_better:
            self.best_metric = current_metric
            self.early_stopping_counter = 0
        else:
            self.early_stopping_counter += 1
        
        return self.early_stopping_counter >= self.config.early_stopping_patience
    
    def _save_checkpoint(self, metrics: Dict[str, float]):
        """Save model checkpoint.
        
        Args:
            metrics: Dictionary containing current metrics.
        """
        checkpoint_dir = Path(self.config.output_dir) / f"checkpoint-{self.global_step}"
        checkpoint_dir.mkdir(exist_ok=True)
        
        # Prepare checkpoint data
        checkpoint_data = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "scheduler_state_dict": self.scheduler.state_dict() if self.scheduler else None,
            "scaler_state_dict": self.scaler.state_dict() if self.scaler else None,
            "epoch": self.epoch,
            "global_step": self.global_step,
            "best_metric": self.best_metric,
            "config": self.config,
            "metrics": metrics,
        }
        
        # Save checkpoint
        checkpoint_path = checkpoint_dir / "pytorch_model.bin"
        save_checkpoint(checkpoint_data, checkpoint_path)
        
        # Save model configuration
        config_path = checkpoint_dir / "config.json"
        self.model.config.save(config_path)
        
        logger.info(f"Checkpoint saved to {checkpoint_dir}")
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]):
        """Load model checkpoint.
        
        Args:
            checkpoint_path: Path to the checkpoint file or directory.
        """
        checkpoint_path = Path(checkpoint_path)
        
        if checkpoint_path.is_dir():
            checkpoint_path = checkpoint_path / "pytorch_model.bin"
        
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Checkpoint not found: {checkpoint_path}")
        
        # Load checkpoint
        checkpoint_data = load_checkpoint(checkpoint_path, self.device)
        
        # Restore model state
        self.model.load_state_dict(checkpoint_data["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint_data["optimizer_state_dict"])
        
        if checkpoint_data["scheduler_state_dict"] and self.scheduler:
            self.scheduler.load_state_dict(checkpoint_data["scheduler_state_dict"])
        
        if checkpoint_data["scaler_state_dict"] and self.scaler:
            self.scaler.load_state_dict(checkpoint_data["scaler_state_dict"])
        
        # Restore training state
        self.epoch = checkpoint_data["epoch"]
        self.global_step = checkpoint_data["global_step"]
        self.best_metric = checkpoint_data["best_metric"]
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")
    
    def evaluate(self, dataloader: Optional[DataLoader] = None) -> Dict[str, float]:
        """Evaluate the model on a dataset.
        
        Args:
            dataloader: DataLoader for evaluation. If None, uses self.eval_dataloader.
            
        Returns:
            Dictionary containing evaluation metrics.
        """
        if dataloader is None:
            dataloader = self.eval_dataloader
        
        if dataloader is None:
            raise ValueError("No evaluation dataloader provided")
        
        # Temporarily replace eval dataloader
        original_eval_dataloader = self.eval_dataloader
        self.eval_dataloader = dataloader
        
        try:
            eval_metrics = self._eval_epoch()
        finally:
            self.eval_dataloader = original_eval_dataloader
        
        return eval_metrics
    
    def predict(self, dataloader: DataLoader) -> List[torch.Tensor]:
        """Generate predictions on a dataset.
        
        Args:
            dataloader: DataLoader for prediction.
            
        Returns:
            List of prediction tensors.
        """
        self.model.eval()
        predictions = []
        
        with torch.no_grad():
            for batch in dataloader:
                # Move batch to device
                batch = {k: v.to(self.device) if isinstance(v, torch.Tensor) else v for k, v in batch.items()}
                
                # Forward pass
                with autocast(enabled=self.use_amp):
                    outputs = self.model(**batch)
                    logits = outputs["logits"]
                
                predictions.append(logits.cpu())
        
        return predictions
    
    def get_model(self) -> BaseModel:
        """Get the underlying model.
        
        Returns:
            The model being trained.
        """
        if isinstance(self.model, DDP):
            return self.model.module
        return self.model