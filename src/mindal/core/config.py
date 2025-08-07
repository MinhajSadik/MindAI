"""Configuration management for MindAL platform.

This module provides:
- Centralized configuration management
- Environment-specific settings
- Automatic configuration validation
- Dynamic configuration updates
"""

import os
import yaml
import json
from typing import Dict, Any, Optional, Union, List
from dataclasses import dataclass, field, asdict
from pathlib import Path
import logging

logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Base configuration for MindAL models."""
    # Model architecture
    vocab_size: int = 32000
    hidden_size: int = 4096
    num_hidden_layers: int = 32
    num_attention_heads: int = 32
    intermediate_size: int = 11008
    max_position_embeddings: int = 4096
    
    # Training parameters
    hidden_dropout: float = 0.0
    attention_dropout: float = 0.0
    initializer_range: float = 0.02
    
    # Normalization
    rms_norm_eps: float = 1e-6
    
    # RoPE parameters
    rope_theta: float = 10000.0
    rope_scaling: Optional[Dict[str, Any]] = None
    
    # Model-specific parameters (will be overridden by subclasses)
    num_key_value_heads: Optional[int] = None
    num_experts: Optional[int] = None
    num_experts_per_tok: Optional[int] = None
    
    # Additional parameters
    tie_word_embeddings: bool = False
    use_cache: bool = True
    
    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.num_key_value_heads is None:
            self.num_key_value_heads = self.num_attention_heads
        
        # Validate attention heads
        if self.hidden_size % self.num_attention_heads != 0:
            raise ValueError(f"hidden_size ({self.hidden_size}) must be divisible by num_attention_heads ({self.num_attention_heads})")
    
    def to_dict(self) -> Dict[str, Any]:
        """Convert config to dictionary."""
        return asdict(self)
    
    @classmethod
    def from_dict(cls, config_dict: Dict[str, Any]) -> 'ModelConfig':
        """Create config from dictionary."""
        return cls(**config_dict)
    
    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> "ModelConfig":
        """Load config from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls.from_dict(config_dict)

@dataclass
class TrainingConfig:
    """Configuration for training MindAL models."""
    # Basic training parameters
    learning_rate: float = 2e-4
    batch_size: int = 4
    gradient_accumulation_steps: int = 4
    max_steps: int = 10000
    warmup_steps: int = 1000
    
    # Optimization
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    beta1: float = 0.9
    beta2: float = 0.999
    epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    
    # Learning rate scheduling
    lr_scheduler: str = "cosine"
    lr_scheduler_kwargs: Dict[str, Any] = field(default_factory=dict)
    
    # Mixed precision
    fp16: bool = False
    bf16: bool = True
    
    # Checkpointing
    save_steps: int = 1000
    save_total_limit: int = 3
    output_dir: str = "./outputs"
    
    # Evaluation
    eval_steps: int = 500
    eval_strategy: str = "steps"  # "steps" or "epoch"
    
    # Logging
    logging_steps: int = 100
    logging_dir: str = "./logs"
    
    # Data
    max_seq_length: int = 2048
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    
    # Distributed training
    local_rank: int = -1
    deepspeed_config: Optional[str] = None
    
    # Advanced training techniques
    gradient_checkpointing: bool = True
    use_flash_attention: bool = True
    
    def __post_init__(self):
        """Validate training configuration."""
        if self.batch_size <= 0:
            raise ValueError("batch_size must be positive")
        
        if self.learning_rate <= 0:
            raise ValueError("learning_rate must be positive")
        
        # Create output directories
        Path(self.output_dir).mkdir(parents=True, exist_ok=True)
        Path(self.logging_dir).mkdir(parents=True, exist_ok=True)

@dataclass
class DataConfig:
    """Configuration for data processing."""
    # Data sources
    train_data_path: Optional[str] = None
    eval_data_path: Optional[str] = None
    test_data_path: Optional[str] = None
    
    # Data format
    data_format: str = "json"  # json, csv, txt, parquet
    text_column: str = "text"
    
    # Task configuration
    task_type: str = "text_generation"  # text_generation, instruction_following, conversation
    
    # Tokenization
    tokenizer_name: str = "microsoft/DialoGPT-medium"
    max_length: int = 2048
    truncation: bool = True
    padding: str = "max_length"
    
    # Data processing
    preprocessing_num_workers: int = 4
    cache_dir: Optional[str] = None
    overwrite_cache: bool = False
    
    # Data validation
    min_text_length: int = 10
    max_text_length: int = 10000
    
    # Data augmentation
    enable_data_augmentation: bool = False
    augmentation_probability: float = 0.1
    
    def __post_init__(self):
        """Validate data configuration."""
        if self.max_length <= 0:
            raise ValueError("max_length must be positive")
        
        if self.task_type not in ["text_generation", "instruction_following", "conversation"]:
            raise ValueError(f"Unsupported task_type: {self.task_type}")

@dataclass
class ServingConfig:
    """Configuration for model serving."""
    # Server settings
    host: str = "0.0.0.0"
    port: int = 8000
    workers: int = 1
    
    # Model settings
    model_name: str = "mindal-1"
    model_path: Optional[str] = None
    device: str = "auto"  # auto, cpu, cuda, cuda:0, etc.
    
    # Inference settings
    max_batch_size: int = 8
    max_sequence_length: int = 2048
    temperature: float = 0.7
    top_p: float = 0.9
    top_k: int = 50
    
    # Performance optimization
    enable_batching: bool = True
    batch_timeout_ms: int = 100
    enable_streaming: bool = True
    
    # Quantization
    quantization: Optional[str] = None  # None, "int8", "int4"
    
    # Monitoring
    enable_metrics: bool = True
    metrics_port: int = 9090
    
    # Security
    enable_auth: bool = False
    api_key: Optional[str] = None

class ConfigManager:
    """Centralized configuration manager for MindAL platform."""
    
    def __init__(self, config_dir: Optional[str] = None):
        self.config_dir = Path(config_dir or "./configs")
        self.config_dir.mkdir(parents=True, exist_ok=True)
        
        # Default configurations
        self._default_configs = {
            "model": ModelConfig(),
            "training": TrainingConfig(),
            "data": DataConfig(),
            "serving": ServingConfig()
        }
        
        # Environment-specific overrides
        self.env = os.getenv("MINDAL_ENV", "development")
        
    def load_config(
        self, 
        config_type: str, 
        config_name: Optional[str] = None,
        config_path: Optional[str] = None
    ) -> Union[ModelConfig, TrainingConfig, DataConfig, ServingConfig]:
        """Load configuration from file or return default."""
        if config_path:
            config_file = Path(config_path)
        elif config_name:
            config_file = self.config_dir / f"{config_name}.yaml"
        else:
            config_file = self.config_dir / f"{config_type}_{self.env}.yaml"
        
        # Load from file if exists
        if config_file.exists():
            logger.info(f"Loading {config_type} config from {config_file}")
            return self._load_config_from_file(config_type, config_file)
        
        # Return default config
        logger.info(f"Using default {config_type} config")
        return self._default_configs[config_type]
    
    def _load_config_from_file(
        self, 
        config_type: str, 
        config_file: Path
    ) -> Union[ModelConfig, TrainingConfig, DataConfig, ServingConfig]:
        """Load configuration from YAML or JSON file."""
        try:
            with open(config_file, 'r') as f:
                if config_file.suffix.lower() == '.json':
                    config_dict = json.load(f)
                else:
                    config_dict = yaml.safe_load(f)
            
            # Create appropriate config object
            config_classes = {
                "model": ModelConfig,
                "training": TrainingConfig,
                "data": DataConfig,
                "serving": ServingConfig
            }
            
            config_class = config_classes[config_type]
            return config_class(**config_dict)
            
        except Exception as e:
            logger.error(f"Failed to load config from {config_file}: {e}")
            logger.info(f"Falling back to default {config_type} config")
            return self._default_configs[config_type]

# Global config manager instance
config_manager = ConfigManager()

def load_config(config_type: str, **kwargs) -> Union[ModelConfig, TrainingConfig, DataConfig, ServingConfig]:
    """Convenience function to load configuration."""
    return config_manager.load_config(config_type, **kwargs)

def save_config(config: Union[ModelConfig, TrainingConfig, DataConfig, ServingConfig], config_type: str, **kwargs):
    """Convenience function to save configuration."""
    return config_manager.save_config(config, config_type, **kwargs)


@dataclass
class TrainingConfig:
    """Configuration for training parameters and hyperparameters."""
    
    # Basic training parameters
    batch_size: int = 32
    learning_rate: float = 5e-5
    num_epochs: int = 3
    max_steps: Optional[int] = None
    
    # Optimization
    optimizer: str = "adamw"
    weight_decay: float = 0.01
    adam_beta1: float = 0.9
    adam_beta2: float = 0.999
    adam_epsilon: float = 1e-8
    max_grad_norm: float = 1.0
    
    # Learning rate scheduling
    lr_scheduler: str = "cosine"
    warmup_steps: int = 1000
    warmup_ratio: float = 0.1
    
    # Regularization
    dropout_rate: float = 0.1
    label_smoothing: float = 0.0
    
    # Distributed training
    distributed: bool = False
    world_size: int = 1
    local_rank: int = -1
    
    # Mixed precision
    fp16: bool = False
    bf16: bool = False
    
    # Gradient accumulation
    gradient_accumulation_steps: int = 1
    
    # Checkpointing
    save_steps: int = 1000
    save_total_limit: int = 3
    load_best_model_at_end: bool = True
    
    # Evaluation
    eval_steps: int = 500
    eval_strategy: str = "steps"  # "steps" or "epoch"
    
    # Logging
    logging_steps: int = 100
    logging_dir: str = "./logs"
    
    # Output
    output_dir: str = "./outputs"
    overwrite_output_dir: bool = False
    
    # Early stopping
    early_stopping_patience: int = 3
    early_stopping_threshold: float = 0.001
    
    # Advanced training techniques
    use_rlhf: bool = False
    use_constitutional_ai: bool = False
    
    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> "TrainingConfig":
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, config_path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        with open(config_path, 'w') as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)


@dataclass
class DataConfig:
    """Configuration for data processing and loading."""
    
    # Dataset paths
    train_data_path: str
    eval_data_path: Optional[str] = None
    test_data_path: Optional[str] = None
    
    # Data format
    data_format: str = "jsonl"  # "jsonl", "csv", "parquet", "hf_dataset"
    text_column: str = "text"
    
    # Tokenization
    tokenizer_name: str = "gpt2"
    max_length: int = 2048
    truncation: bool = True
    padding: str = "max_length"
    
    # Data processing
    preprocessing_num_workers: int = 4
    cache_dir: Optional[str] = None
    overwrite_cache: bool = False
    
    # Data loading
    dataloader_num_workers: int = 4
    dataloader_pin_memory: bool = True
    
    # Data augmentation
    use_data_augmentation: bool = False
    augmentation_probability: float = 0.1
    
    # Streaming
    streaming: bool = False
    
    # Validation
    validation_split: float = 0.1
    
    @classmethod
    def from_yaml(cls, config_path: Union[str, Path]) -> "DataConfig":
        """Load configuration from YAML file."""
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        return cls(**config_dict)
    
    def to_yaml(self, config_path: Union[str, Path]) -> None:
        """Save configuration to YAML file."""
        with open(config_path, 'w') as f:
            yaml.dump(self.__dict__, f, default_flow_style=False)