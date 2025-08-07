"""Auto model factory for MindAL models.

This module provides automatic model creation and configuration with:
- Intelligent model selection based on requirements
- Automatic optimization for available hardware
- Dynamic configuration adjustment
- Support for all MindAL model variants
"""

import logging
from typing import Dict, Any, Tuple, Optional, Union, List
from pathlib import Path

import torch
import torch.nn as nn
from transformers import AutoTokenizer, PreTrainedTokenizer

from ..core.config import ModelConfig
from .mindai1 import MindAI1, MindAI1Config
from .mindai2 import MindAI2, MindAI2Config  
from .mindai3 import MindAI3, MindAI3Config

logger = logging.getLogger(__name__)

class AutoModelFactory:
    """Factory for automatically creating and configuring MindAL models.
    
    This factory provides:
    1. Automatic model selection based on requirements
    2. Hardware-optimized configuration
    3. Dynamic parameter adjustment
    4. Intelligent tokenizer pairing
    """
    
    def __init__(self):
        self.model_registry = {
            'mindal-1': {
                'class': MindAI1,
                'config_class': MindAI1Config,
                'description': '7B parameter GPT-like model',
                'min_memory_gb': 16,
                'recommended_memory_gb': 32
            },
            'mindal-2': {
                'class': MindAI2,
                'config_class': MindAI2Config,
                'description': '13B parameter Llama-like model',
                'min_memory_gb': 32,
                'recommended_memory_gb': 64
            },
            'mindal-3': {
                'class': MindAI3,
                'config_class': MindAI3Config,
                'description': '70B parameter MoE model',
                'min_memory_gb': 80,
                'recommended_memory_gb': 160
            }
        }
    
    def create_model_and_tokenizer(
        self, 
        model_name: str, 
        model_config: Optional[ModelConfig] = None,
        tokenizer_name: Optional[str] = None,
        device: Optional[torch.device] = None
    ) -> Tuple[nn.Module, PreTrainedTokenizer]:
        """Create model and tokenizer pair with automatic optimization.
        
        Args:
            model_name: Name of the model (mindal-1, mindal-2, mindal-3)
            model_config: Optional model configuration
            tokenizer_name: Optional tokenizer name
            device: Target device
            
        Returns:
            Tuple of (model, tokenizer)
        """
        logger.info(f"Creating {model_name} model and tokenizer...")
        
        if model_name not in self.model_registry:
            raise ValueError(f"Unknown model: {model_name}. Available: {list(self.model_registry.keys())}")
        
        # Get model info
        model_info = self.model_registry[model_name]
        
        # Create model configuration
        if model_config is None:
            model_config = self._create_default_config(model_name)
        
        # Optimize configuration for hardware
        optimized_config = self._optimize_config_for_hardware(model_config, model_info)
        
        # Create model
        model = self._create_model(model_name, optimized_config)
        
        # Create tokenizer
        tokenizer = self._create_tokenizer(tokenizer_name or self._get_default_tokenizer(model_name))
        
        # Resize model embeddings if needed
        if len(tokenizer) != model.config.vocab_size:
            logger.info(f"Resizing model embeddings from {model.config.vocab_size} to {len(tokenizer)}")
            model.resize_token_embeddings(len(tokenizer))
        
        # Move to device if specified
        if device is not None:
            model = model.to(device)
        
        logger.info(f"Model created successfully:")
        logger.info(f"  Parameters: {self._count_parameters(model):,}")
        logger.info(f"  Memory usage: {self._estimate_memory_usage(model):.1f}GB")
        
        return model, tokenizer
    
    def _create_default_config(self, model_name: str) -> ModelConfig:
        """Create default configuration for the specified model."""
        base_configs = {
            'mindal-1': {
                'vocab_size': 32000,
                'hidden_size': 4096,
                'num_hidden_layers': 32,
                'num_attention_heads': 32,
                'intermediate_size': 11008,
                'max_position_embeddings': 4096,
                'rms_norm_eps': 1e-6,
                'rope_theta': 10000.0,
                'attention_dropout': 0.0,
                'hidden_dropout': 0.0,
            },
            'mindal-2': {
                'vocab_size': 32000,
                'hidden_size': 5120,
                'num_hidden_layers': 40,
                'num_attention_heads': 40,
                'num_key_value_heads': 40,
                'intermediate_size': 13824,
                'max_position_embeddings': 4096,
                'rms_norm_eps': 1e-5,
                'rope_theta': 10000.0,
                'attention_dropout': 0.0,
                'hidden_dropout': 0.0,
            },
            'mindal-3': {
                'vocab_size': 32000,
                'hidden_size': 8192,
                'num_hidden_layers': 80,
                'num_attention_heads': 64,
                'num_key_value_heads': 8,
                'intermediate_size': 28672,
                'max_position_embeddings': 8192,
                'rms_norm_eps': 1e-5,
                'rope_theta': 1000000.0,
                'attention_dropout': 0.0,
                'hidden_dropout': 0.0,
                'num_experts': 8,
                'num_experts_per_tok': 2,
            }
        }
        
        config_dict = base_configs[model_name]
        return ModelConfig(**config_dict)
    
    def _optimize_config_for_hardware(self, config: ModelConfig, model_info: Dict[str, Any]) -> ModelConfig:
        """Optimize model configuration based on available hardware."""
        # Get available memory
        available_memory = self._get_available_memory()
        
        logger.info(f"Available memory: {available_memory:.1f}GB")
        logger.info(f"Model requires: {model_info['min_memory_gb']}GB (min), {model_info['recommended_memory_gb']}GB (recommended)")
        
        # Create a copy of the config
        optimized_config = ModelConfig(**config.__dict__)
        
        # Adjust configuration based on available memory
        if available_memory < model_info['min_memory_gb']:
            logger.warning("Insufficient memory detected. Reducing model size...")
            
            # Reduce model dimensions
            scale_factor = available_memory / model_info['min_memory_gb']
            
            optimized_config.hidden_size = int(optimized_config.hidden_size * scale_factor)
            optimized_config.num_hidden_layers = max(8, int(optimized_config.num_hidden_layers * scale_factor))
            optimized_config.num_attention_heads = max(8, int(optimized_config.num_attention_heads * scale_factor))
            optimized_config.intermediate_size = int(optimized_config.intermediate_size * scale_factor)
            
            # Ensure attention heads divide hidden size
            while optimized_config.hidden_size % optimized_config.num_attention_heads != 0:
                optimized_config.num_attention_heads -= 1
            
            logger.info(f"Model size reduced:")
            logger.info(f"  Hidden size: {config.hidden_size} -> {optimized_config.hidden_size}")
            logger.info(f"  Layers: {config.num_hidden_layers} -> {optimized_config.num_hidden_layers}")
            logger.info(f"  Attention heads: {config.num_attention_heads} -> {optimized_config.num_attention_heads}")
        
        elif available_memory >= model_info['recommended_memory_gb'] * 1.5:
            logger.info("Abundant memory detected. Model can run at full capacity.")
        
        return optimized_config
    
    def _get_available_memory(self) -> float:
        """Get available GPU memory in GB."""
        if torch.cuda.is_available():
            # Get GPU memory
            device = torch.cuda.current_device()
            total_memory = torch.cuda.get_device_properties(device).total_memory
            allocated_memory = torch.cuda.memory_allocated(device)
            available_memory = (total_memory - allocated_memory) / (1024**3)
            return available_memory * 0.8  # Leave some buffer
        else:
            # Estimate available system RAM (simplified)
            try:
                import psutil
                available_memory = psutil.virtual_memory().available / (1024**3)
                return min(available_memory * 0.5, 32)  # Conservative estimate for CPU
            except ImportError:
                return 8  # Conservative fallback
    
    def _create_model(self, model_name: str, config: ModelConfig) -> nn.Module:
        """Create the actual model instance."""
        model_info = self.model_registry[model_name]
        model_class = model_info['class']
        config_class = model_info['config_class']
        
        # Convert ModelConfig to model-specific config
        model_config = config_class(**config.__dict__)
        
        # Create model
        model = model_class(model_config)
        
        # Initialize weights
        model.apply(self._init_weights)
        
        return model
    
    def _init_weights(self, module: nn.Module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=0.02)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def _create_tokenizer(self, tokenizer_name: str) -> PreTrainedTokenizer:
        """Create and configure tokenizer."""
        logger.info(f"Loading tokenizer: {tokenizer_name}")
        
        try:
            tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
        except Exception as e:
            logger.warning(f"Failed to load {tokenizer_name}, falling back to default")
            tokenizer = AutoTokenizer.from_pretrained("microsoft/DialoGPT-medium")
        
        # Configure special tokens
        if tokenizer.pad_token is None:
            tokenizer.pad_token = tokenizer.eos_token
        
        if tokenizer.bos_token is None:
            tokenizer.bos_token = tokenizer.eos_token
        
        return tokenizer
    
    def _get_default_tokenizer(self, model_name: str) -> str:
        """Get default tokenizer for the model."""
        # Map models to appropriate tokenizers
        tokenizer_map = {
            'mindal-1': 'microsoft/DialoGPT-medium',
            'mindal-2': 'microsoft/DialoGPT-medium',  # Fallback since Llama may not be available
            'mindal-3': 'microsoft/DialoGPT-medium'   # Fallback since Llama may not be available
        }
        
        return tokenizer_map.get(model_name, 'microsoft/DialoGPT-medium')
    
    def _count_parameters(self, model: nn.Module) -> int:
        """Count total parameters in the model."""
        return sum(p.numel() for p in model.parameters())
    
    def _estimate_memory_usage(self, model: nn.Module) -> float:
        """Estimate memory usage in GB."""
        param_count = self._count_parameters(model)
        # Rough estimate: 4 bytes per parameter (float32) + overhead
        memory_gb = (param_count * 4) / (1024**3) * 1.5  # 1.5x for overhead
        return memory_gb
    
    def get_model_info(self, model_name: str) -> Dict[str, Any]:
        """Get information about a specific model."""
        if model_name not in self.model_registry:
            raise ValueError(f"Unknown model: {model_name}")
        
        return self.model_registry[model_name].copy()
    
    def list_available_models(self) -> List[str]:
        """List all available models."""
        return list(self.model_registry.keys())
    
    def recommend_model(self, requirements: Dict[str, Any]) -> str:
        """Recommend a model based on requirements."""
        available_memory = requirements.get('memory_gb', self._get_available_memory())
        task_complexity = requirements.get('complexity', 'medium')  # low, medium, high
        performance_priority = requirements.get('performance_priority', 'balanced')  # speed, quality, balanced
        
        # Simple recommendation logic
        if available_memory >= 80 and task_complexity == 'high':
            return 'mindal-3'
        elif available_memory >= 32 and task_complexity in ['medium', 'high']:
            return 'mindal-2'
        else:
            return 'mindal-1'
    
    def validate_model_config(self, model_name: str, config: ModelConfig) -> bool:
        """Validate model configuration."""
        try:
            # Check if configuration is valid for the model
            model_info = self.model_registry[model_name]
            
            # Basic validation
            if config.hidden_size <= 0 or config.num_hidden_layers <= 0:
                return False
            
            if config.num_attention_heads <= 0 or config.hidden_size % config.num_attention_heads != 0:
                return False
            
            # Model-specific validation
            if model_name == 'mindal-3':
                if not hasattr(config, 'num_experts') or config.num_experts <= 0:
                    return False
            
            return True
            
        except Exception as e:
            logger.error(f"Config validation failed: {e}")
            return False

def create_model_from_config(config_path: str) -> Tuple[nn.Module, PreTrainedTokenizer]:
    """Create model from configuration file."""
    import yaml
    
    with open(config_path, 'r') as f:
        config_dict = yaml.safe_load(f)
    
    model_name = config_dict.pop('model_name')
    model_config = ModelConfig(**config_dict)
    
    factory = AutoModelFactory()
    return factory.create_model_and_tokenizer(model_name, model_config)

def auto_select_model(requirements: Optional[Dict[str, Any]] = None) -> str:
    """Automatically select the best model for the given requirements."""
    factory = AutoModelFactory()
    return factory.recommend_model(requirements or {})