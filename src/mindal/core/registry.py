"""Model registry for managing different MindAI model architectures."""

from typing import Dict, Type, Callable, Any, Optional
from functools import wraps
import logging

from mindal.core.base import BaseModel
from mindal.core.config import ModelConfig

logger = logging.getLogger(__name__)


class ModelRegistry:
    """Registry for managing model architectures and their configurations."""
    
    _models: Dict[str, Type[BaseModel]] = {}
    _configs: Dict[str, ModelConfig] = {}
    _descriptions: Dict[str, str] = {}
    
    @classmethod
    def register(
        cls,
        name: str,
        model_class: Type[BaseModel],
        config: ModelConfig,
        description: str = ""
    ) -> None:
        """Register a model architecture.
        
        Args:
            name: Unique name for the model
            model_class: Model class
            config: Default configuration for the model
            description: Description of the model
        """
        if name in cls._models:
            logger.warning(f"Model '{name}' is already registered. Overwriting.")
        
        cls._models[name] = model_class
        cls._configs[name] = config
        cls._descriptions[name] = description
        
        logger.info(f"Registered model: {name}")
    
    @classmethod
    def get_model_class(cls, name: str) -> Type[BaseModel]:
        """Get a model class by name.
        
        Args:
            name: Name of the model
            
        Returns:
            Model class
            
        Raises:
            KeyError: If model is not registered
        """
        if name not in cls._models:
            raise KeyError(f"Model '{name}' is not registered. Available models: {list(cls._models.keys())}")
        
        return cls._models[name]
    
    @classmethod
    def get_model_config(cls, name: str) -> ModelConfig:
        """Get the default configuration for a model.
        
        Args:
            name: Name of the model
            
        Returns:
            Model configuration
            
        Raises:
            KeyError: If model is not registered
        """
        if name not in cls._configs:
            raise KeyError(f"Model '{name}' is not registered. Available models: {list(cls._configs.keys())}")
        
        return cls._configs[name]
    
    @classmethod
    def create_model(
        cls, 
        name: str, 
        config: Optional[ModelConfig] = None,
        **kwargs
    ) -> BaseModel:
        """Create a model instance.
        
        Args:
            name: Name of the model
            config: Optional custom configuration
            **kwargs: Additional arguments for model creation
            
        Returns:
            Model instance
        """
        model_class = cls.get_model_class(name)
        
        if config is None:
            config = cls.get_model_config(name)
        
        return model_class(config, **kwargs)
    
    @classmethod
    def list_models(cls) -> Dict[str, str]:
        """List all registered models with their descriptions.
        
        Returns:
            Dictionary mapping model names to descriptions
        """
        return {name: cls._descriptions.get(name, "No description") for name in cls._models.keys()}
    
    @classmethod
    def is_registered(cls, name: str) -> bool:
        """Check if a model is registered.
        
        Args:
            name: Name of the model
            
        Returns:
            True if model is registered, False otherwise
        """
        return name in cls._models
    
    @classmethod
    def unregister(cls, name: str) -> None:
        """Unregister a model.
        
        Args:
            name: Name of the model to unregister
        """
        if name in cls._models:
            del cls._models[name]
            del cls._configs[name]
            if name in cls._descriptions:
                del cls._descriptions[name]
            logger.info(f"Unregistered model: {name}")
        else:
            logger.warning(f"Model '{name}' is not registered")
    
    @classmethod
    def clear(cls) -> None:
        """Clear all registered models."""
        cls._models.clear()
        cls._configs.clear()
        cls._descriptions.clear()
        logger.info("Cleared all registered models")


def register_model(
    name: str,
    config: Optional[ModelConfig] = None,
    description: str = ""
) -> Callable[[Type[BaseModel]], Type[BaseModel]]:
    """Decorator for registering model classes.
    
    Args:
        name: Unique name for the model
        config: Default configuration for the model
        description: Description of the model
        
    Returns:
        Decorator function
        
    Example:
        @register_model("mindai-1", config=mindai1_config, description="Base MindAI model")
        class MindAI1(BaseModel):
            pass
    """
    def decorator(model_class: Type[BaseModel]) -> Type[BaseModel]:
        # If no config provided, try to get it from the class
        model_config = config
        if model_config is None and hasattr(model_class, 'default_config'):
            model_config = model_class.default_config
        
        if model_config is None:
            raise ValueError(f"No configuration provided for model '{name}'")
        
        ModelRegistry.register(name, model_class, model_config, description)
        return model_class
    
    return decorator


# Convenience functions
def get_model(name: str, config: Optional[ModelConfig] = None, **kwargs) -> BaseModel:
    """Create a model instance by name.
    
    Args:
        name: Name of the model
        config: Optional custom configuration
        **kwargs: Additional arguments for model creation
        
    Returns:
        Model instance
    """
    return ModelRegistry.create_model(name, config, **kwargs)


def list_available_models() -> Dict[str, str]:
    """List all available models.
    
    Returns:
        Dictionary mapping model names to descriptions
    """
    return ModelRegistry.list_models()


def is_model_available(name: str) -> bool:
    """Check if a model is available.
    
    Args:
        name: Name of the model
        
    Returns:
        True if model is available, False otherwise
    """
    return ModelRegistry.is_registered(name)