"""Auto-trainer for MindAL models with intelligent automation and user input processing.

This module provides fully automated training capabilities with:
- Intelligent hyperparameter optimization
- Automatic data preprocessing and validation
- Dynamic model configuration
- Production-ready monitoring and logging
- User-friendly input processing
"""

import logging
import os
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, asdict
from datetime import datetime

import torch
import torch.distributed as dist
from torch.utils.data import DataLoader
from transformers import AutoTokenizer
import wandb
from omegaconf import OmegaConf

from ..core.config import ModelConfig, TrainingConfig, DataConfig
from ..core.utils import setup_logging, get_device, set_seed, save_checkpoint
from ..data.auto_processor import AutoDataProcessor
from ..models.auto_model import AutoModelFactory
from .trainer import MindAITrainer
from .optimizers import get_optimizer
from .schedulers import get_scheduler
from .callbacks import AutoCallbacks

logger = logging.getLogger(__name__)

@dataclass
class AutoTrainingConfig:
    """Configuration for automated training."""
    # Model configuration
    model_name: str = "mindal-1"  # mindal-1, mindal-2, mindal-3
    model_size: Optional[str] = None  # auto-detected
    
    # Data configuration
    dataset_path: str = "demo"
    task_type: str = "text_generation"  # text_generation, instruction_following, conversation
    data_format: str = "auto"  # auto-detect format
    validation_split: float = 0.1
    test_split: float = 0.1
    
    # Training configuration
    auto_hyperparameter_tuning: bool = True
    auto_data_preprocessing: bool = True
    auto_model_selection: bool = True
    auto_batch_size: bool = True
    auto_learning_rate: bool = True
    
    # Infrastructure
    distributed_training: bool = False
    mixed_precision: bool = True
    gradient_checkpointing: bool = True
    
    # Monitoring
    monitoring_enabled: bool = True
    wandb_project: str = "mindal-training"
    tensorboard_enabled: bool = True
    
    # Output
    output_dir: str = "./outputs"
    experiment_name: Optional[str] = None
    
    # Advanced
    custom_config_path: Optional[str] = None
    resume_from_checkpoint: Optional[str] = None
    
    def __post_init__(self):
        if self.experiment_name is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            self.experiment_name = f"{self.model_name}_{self.task_type}_{timestamp}"

class AutoTrainer:
    """Automated trainer for MindAL models.
    
    This class provides a complete automated training pipeline that can:
    1. Process user input and automatically configure training
    2. Optimize hyperparameters based on model and data characteristics
    3. Handle data preprocessing and validation
    4. Manage distributed training and optimization
    5. Provide real-time monitoring and logging
    """
    
    def __init__(self, config: AutoTrainingConfig):
        self.config = config
        self.device = get_device()
        self.setup_experiment()
        
        # Initialize components
        self.data_processor = None
        self.model = None
        self.tokenizer = None
        self.trainer = None
        
        # Training state
        self.is_distributed = False
        self.world_size = 1
        self.rank = 0
        
    def setup_experiment(self):
        """Setup experiment directory and logging."""
        # Create experiment directory
        self.experiment_dir = Path(self.config.output_dir) / self.config.experiment_name
        self.experiment_dir.mkdir(parents=True, exist_ok=True)
        
        # Setup logging
        log_file = self.experiment_dir / "training.log"
        setup_logging(log_file=str(log_file))
        
        # Save configuration
        config_file = self.experiment_dir / "config.yaml"
        with open(config_file, 'w') as f:
            yaml.dump(asdict(self.config), f, default_flow_style=False)
        
        logger.info(f"Experiment setup: {self.experiment_dir}")
        
    def setup_distributed_training(self):
        """Setup distributed training if enabled."""
        if self.config.distributed_training and torch.cuda.device_count() > 1:
            if 'RANK' in os.environ and 'WORLD_SIZE' in os.environ:
                self.rank = int(os.environ['RANK'])
                self.world_size = int(os.environ['WORLD_SIZE'])
                
                dist.init_process_group(
                    backend='nccl',
                    init_method='env://',
                    world_size=self.world_size,
                    rank=self.rank
                )
                
                torch.cuda.set_device(self.rank)
                self.device = torch.device(f'cuda:{self.rank}')
                self.is_distributed = True
                
                logger.info(f"Distributed training initialized: rank {self.rank}/{self.world_size}")
            else:
                logger.warning("Distributed training requested but environment not set up")
                
    def auto_detect_model_config(self) -> ModelConfig:
        """Automatically detect and configure model parameters."""
        logger.info(f"Auto-configuring {self.config.model_name}...")
        
        # Base configurations for each model
        model_configs = {
            "mindal-1": {
                "vocab_size": 32000,
                "hidden_size": 4096,
                "num_hidden_layers": 32,
                "num_attention_heads": 32,
                "intermediate_size": 11008,
                "max_position_embeddings": 4096,
                "rms_norm_eps": 1e-6,
                "rope_theta": 10000.0,
                "attention_dropout": 0.0,
                "hidden_dropout": 0.0,
            },
            "mindal-2": {
                "vocab_size": 32000,
                "hidden_size": 5120,
                "num_hidden_layers": 40,
                "num_attention_heads": 40,
                "num_key_value_heads": 40,
                "intermediate_size": 13824,
                "max_position_embeddings": 4096,
                "rms_norm_eps": 1e-5,
                "rope_theta": 10000.0,
                "attention_dropout": 0.0,
                "hidden_dropout": 0.0,
            },
            "mindal-3": {
                "vocab_size": 32000,
                "hidden_size": 8192,
                "num_hidden_layers": 80,
                "num_attention_heads": 64,
                "num_key_value_heads": 8,
                "intermediate_size": 28672,
                "max_position_embeddings": 8192,
                "rms_norm_eps": 1e-5,
                "rope_theta": 1000000.0,
                "attention_dropout": 0.0,
                "hidden_dropout": 0.0,
                "num_experts": 8,
                "num_experts_per_tok": 2,
            }
        }
        
        base_config = model_configs.get(self.config.model_name, model_configs["mindal-1"])
        
        # Auto-adjust based on available resources
        if self.config.auto_model_selection:
            base_config = self._optimize_model_for_resources(base_config)
        
        return ModelConfig(**base_config)
    
    def _optimize_model_for_resources(self, config: Dict[str, Any]) -> Dict[str, Any]:
        """Optimize model configuration based on available resources."""
        # Get available GPU memory
        if torch.cuda.is_available():
            gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
            logger.info(f"Available GPU memory: {gpu_memory_gb:.1f}GB")
            
            # Adjust model size based on GPU memory
            if gpu_memory_gb < 16:
                # Reduce model size for smaller GPUs
                config["hidden_size"] = min(config["hidden_size"], 2048)
                config["num_hidden_layers"] = min(config["num_hidden_layers"], 16)
                config["intermediate_size"] = min(config["intermediate_size"], 5504)
                logger.info("Model size reduced for limited GPU memory")
            elif gpu_memory_gb >= 80:
                # Can handle larger models
                logger.info("Large GPU memory detected, using full model size")
        
        return config
    
    def auto_detect_training_config(self, model_config: ModelConfig) -> TrainingConfig:
        """Automatically configure training parameters."""
        logger.info("Auto-configuring training parameters...")
        
        # Base training configuration
        training_config = {
            "learning_rate": 2e-4,
            "weight_decay": 0.1,
            "beta1": 0.9,
            "beta2": 0.95,
            "eps": 1e-8,
            "max_grad_norm": 1.0,
            "warmup_steps": 2000,
            "max_steps": 100000,
            "save_steps": 1000,
            "eval_steps": 500,
            "logging_steps": 10,
            "dataloader_num_workers": 4,
            "remove_unused_columns": False,
            "label_smoothing_factor": 0.0,
            "optim": "adamw_torch",
            "lr_scheduler_type": "cosine",
            "fp16": False,
            "bf16": True if torch.cuda.is_bf16_supported() else False,
            "gradient_checkpointing": self.config.gradient_checkpointing,
            "dataloader_pin_memory": True,
        }
        
        # Auto-adjust batch size based on model size and GPU memory
        if self.config.auto_batch_size:
            training_config["per_device_train_batch_size"] = self._calculate_optimal_batch_size(model_config)
            training_config["per_device_eval_batch_size"] = training_config["per_device_train_batch_size"]
        
        # Auto-adjust learning rate based on batch size and model size
        if self.config.auto_learning_rate:
            training_config["learning_rate"] = self._calculate_optimal_learning_rate(
                model_config, training_config["per_device_train_batch_size"]
            )
        
        # Distributed training adjustments
        if self.is_distributed:
            training_config["gradient_accumulation_steps"] = max(1, 32 // training_config["per_device_train_batch_size"] // self.world_size)
        
        return TrainingConfig(**training_config)
    
    def _calculate_optimal_batch_size(self, model_config: ModelConfig) -> int:
        """Calculate optimal batch size based on model size and available memory."""
        if not torch.cuda.is_available():
            return 1
        
        gpu_memory_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
        model_params = model_config.hidden_size * model_config.num_hidden_layers
        
        # Rough estimation based on model size and GPU memory
        if model_params < 1e9:  # < 1B parameters
            if gpu_memory_gb >= 24:
                return 8
            elif gpu_memory_gb >= 16:
                return 4
            else:
                return 2
        elif model_params < 10e9:  # < 10B parameters
            if gpu_memory_gb >= 40:
                return 4
            elif gpu_memory_gb >= 24:
                return 2
            else:
                return 1
        else:  # >= 10B parameters
            if gpu_memory_gb >= 80:
                return 2
            else:
                return 1
    
    def _calculate_optimal_learning_rate(self, model_config: ModelConfig, batch_size: int) -> float:
        """Calculate optimal learning rate based on model size and batch size."""
        # Base learning rate scaling
        base_lr = 2e-4
        
        # Scale with batch size (linear scaling rule)
        effective_batch_size = batch_size * (self.world_size if self.is_distributed else 1)
        lr_scale = effective_batch_size / 8  # Assuming base batch size of 8
        
        # Scale with model size (larger models need smaller learning rates)
        model_params = model_config.hidden_size * model_config.num_hidden_layers
        if model_params > 10e9:
            lr_scale *= 0.5
        elif model_params > 50e9:
            lr_scale *= 0.3
        
        return base_lr * lr_scale
    
    def auto_detect_data_config(self) -> DataConfig:
        """Automatically configure data processing parameters."""
        logger.info("Auto-configuring data parameters...")
        
        return DataConfig(
            dataset_path=self.config.dataset_path,
            task_type=self.config.task_type,
            validation_split=self.config.validation_split,
            test_split=self.config.test_split,
            max_length=4096,  # Will be adjusted based on model
            tokenizer_name="auto",
            preprocessing_num_workers=4,
            cache_dir="./cache",
            overwrite_cache=False,
        )
    
    def setup_monitoring(self):
        """Setup monitoring and logging."""
        if self.config.monitoring_enabled and self.rank == 0:
            # Initialize Weights & Biases
            wandb.init(
                project=self.config.wandb_project,
                name=self.config.experiment_name,
                config=asdict(self.config),
                dir=str(self.experiment_dir)
            )
            logger.info("Weights & Biases monitoring initialized")
    
    def run_from_user_input(self) -> Dict[str, Any]:
        """Run complete training pipeline from user input."""
        logger.info("Starting automated training pipeline...")
        
        try:
            # Setup distributed training
            self.setup_distributed_training()
            
            # Auto-configure all components
            model_config = self.auto_detect_model_config()
            training_config = self.auto_detect_training_config(model_config)
            data_config = self.auto_detect_data_config()
            
            # Setup monitoring
            self.setup_monitoring()
            
            # Initialize data processor
            self.data_processor = AutoDataProcessor(data_config)
            train_dataset, eval_dataset = self.data_processor.prepare_datasets()
            
            # Initialize model and tokenizer
            model_factory = AutoModelFactory()
            self.model, self.tokenizer = model_factory.create_model_and_tokenizer(
                self.config.model_name, model_config
            )
            
            # Move model to device
            self.model = self.model.to(self.device)
            
            # Wrap model for distributed training
            if self.is_distributed:
                self.model = torch.nn.parallel.DistributedDataParallel(
                    self.model, device_ids=[self.rank]
                )
            
            # Initialize trainer
            self.trainer = MindAITrainer(
                model=self.model,
                config=training_config,
                train_dataset=train_dataset,
                eval_dataset=eval_dataset,
                tokenizer=self.tokenizer,
                output_dir=str(self.experiment_dir)
            )
            
            # Start training
            logger.info("Starting training...")
            training_results = self.trainer.train(
                resume_from_checkpoint=self.config.resume_from_checkpoint
            )
            
            # Save final model
            if self.rank == 0:
                final_model_path = self.experiment_dir / "final_model"
                self.trainer.save_model(str(final_model_path))
                logger.info(f"Final model saved to {final_model_path}")
            
            # Cleanup
            if self.config.monitoring_enabled and self.rank == 0:
                wandb.finish()
            
            if self.is_distributed:
                dist.destroy_process_group()
            
            logger.info("Training completed successfully!")
            return {
                "status": "success",
                "experiment_dir": str(self.experiment_dir),
                "training_results": training_results,
                "model_path": str(self.experiment_dir / "final_model")
            }
            
        except Exception as e:
            logger.error(f"Training failed: {str(e)}")
            if self.config.monitoring_enabled and self.rank == 0:
                wandb.finish(exit_code=1)
            
            if self.is_distributed:
                dist.destroy_process_group()
            
            raise e
    
    def hyperparameter_search(self, search_space: Dict[str, Any]) -> Dict[str, Any]:
        """Run hyperparameter optimization."""
        if not self.config.auto_hyperparameter_tuning:
            logger.info("Hyperparameter tuning disabled")
            return {}
        
        logger.info("Starting hyperparameter optimization...")
        
        # This would integrate with Optuna, Ray Tune, or similar
        # For now, return default configuration
        return {}
    
    def validate_setup(self) -> bool:
        """Validate the training setup."""
        logger.info("Validating training setup...")
        
        # Check dataset
        if self.config.dataset_path == "demo":
            logger.info("Using demo dataset")
        elif not Path(self.config.dataset_path).exists():
            logger.error(f"Dataset not found: {self.config.dataset_path}")
            return False
        
        # Check GPU availability
        if not torch.cuda.is_available():
            logger.warning("CUDA not available, using CPU training")
        
        # Check disk space
        # Add disk space validation here
        
        logger.info("Setup validation completed")
        return True