"""Utility functions for MindAI core functionality."""

import os
import random
import logging
from typing import Dict, Any, Optional, Union
from pathlib import Path
import json

import torch
import numpy as np

logger = logging.getLogger(__name__)


def get_device(device: Optional[str] = None) -> torch.device:
    """Get the appropriate device for computation.
    
    Args:
        device: Specific device to use ("cpu", "cuda", "mps", etc.)
                If None, automatically selects the best available device
    
    Returns:
        PyTorch device object
    """
    if device is not None:
        return torch.device(device)
    
    # Auto-select device
    if torch.cuda.is_available():
        device = torch.device("cuda")
        logger.info(f"Using CUDA device: {torch.cuda.get_device_name()}")
    elif hasattr(torch.backends, 'mps') and torch.backends.mps.is_available():
        device = torch.device("mps")
        logger.info("Using MPS (Apple Silicon) device")
    else:
        device = torch.device("cpu")
        logger.info("Using CPU device")
    
    return device


def set_seed(seed: int = 42) -> None:
    """Set random seeds for reproducibility.
    
    Args:
        seed: Random seed value
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        # For deterministic behavior on CUDA
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False
    
    # Set environment variable for Python hash seed
    os.environ['PYTHONHASHSEED'] = str(seed)
    
    logger.info(f"Random seed set to {seed}")


def save_checkpoint(
    model: torch.nn.Module,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler],
    epoch: int,
    step: int,
    loss: float,
    metrics: Dict[str, float],
    checkpoint_path: Union[str, Path],
    model_config: Optional[Dict[str, Any]] = None,
    training_config: Optional[Dict[str, Any]] = None,
) -> None:
    """Save a training checkpoint.
    
    Args:
        model: Model to save
        optimizer: Optimizer state
        scheduler: Learning rate scheduler (optional)
        epoch: Current epoch
        step: Current step
        loss: Current loss value
        metrics: Training metrics
        checkpoint_path: Path to save the checkpoint
        model_config: Model configuration
        training_config: Training configuration
    """
    checkpoint_path = Path(checkpoint_path)
    checkpoint_path.parent.mkdir(parents=True, exist_ok=True)
    
    checkpoint = {
        'model_state_dict': model.state_dict(),
        'optimizer_state_dict': optimizer.state_dict(),
        'epoch': epoch,
        'step': step,
        'loss': loss,
        'metrics': metrics,
    }
    
    if scheduler is not None:
        checkpoint['scheduler_state_dict'] = scheduler.state_dict()
    
    if model_config is not None:
        checkpoint['model_config'] = model_config
    
    if training_config is not None:
        checkpoint['training_config'] = training_config
    
    torch.save(checkpoint, checkpoint_path)
    logger.info(f"Checkpoint saved to {checkpoint_path}")


def load_checkpoint(
    checkpoint_path: Union[str, Path],
    model: Optional[torch.nn.Module] = None,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scheduler: Optional[torch.optim.lr_scheduler._LRScheduler] = None,
    device: Optional[torch.device] = None,
) -> Dict[str, Any]:
    """Load a training checkpoint.
    
    Args:
        checkpoint_path: Path to the checkpoint
        model: Model to load state into (optional)
        optimizer: Optimizer to load state into (optional)
        scheduler: Scheduler to load state into (optional)
        device: Device to load the checkpoint on
    
    Returns:
        Dictionary containing checkpoint information
    """
    if device is None:
        device = get_device()
    
    checkpoint = torch.load(checkpoint_path, map_location=device)
    
    if model is not None and 'model_state_dict' in checkpoint:
        model.load_state_dict(checkpoint['model_state_dict'])
        logger.info("Model state loaded from checkpoint")
    
    if optimizer is not None and 'optimizer_state_dict' in checkpoint:
        optimizer.load_state_dict(checkpoint['optimizer_state_dict'])
        logger.info("Optimizer state loaded from checkpoint")
    
    if scheduler is not None and 'scheduler_state_dict' in checkpoint:
        scheduler.load_state_dict(checkpoint['scheduler_state_dict'])
        logger.info("Scheduler state loaded from checkpoint")
    
    logger.info(f"Checkpoint loaded from {checkpoint_path}")
    return checkpoint


def count_parameters(model: torch.nn.Module, trainable_only: bool = False) -> int:
    """Count the number of parameters in a model.
    
    Args:
        model: PyTorch model
        trainable_only: If True, count only trainable parameters
    
    Returns:
        Number of parameters
    """
    if trainable_only:
        return sum(p.numel() for p in model.parameters() if p.requires_grad)
    return sum(p.numel() for p in model.parameters())


def format_number(num: int) -> str:
    """Format a large number with appropriate suffixes.
    
    Args:
        num: Number to format
    
    Returns:
        Formatted string (e.g., "1.2M", "3.4B")
    """
    if num >= 1e9:
        return f"{num / 1e9:.1f}B"
    elif num >= 1e6:
        return f"{num / 1e6:.1f}M"
    elif num >= 1e3:
        return f"{num / 1e3:.1f}K"
    else:
        return str(num)


def get_model_size(model: torch.nn.Module) -> str:
    """Get a human-readable model size.
    
    Args:
        model: PyTorch model
    
    Returns:
        Formatted model size string
    """
    total_params = count_parameters(model)
    trainable_params = count_parameters(model, trainable_only=True)
    
    return f"Total: {format_number(total_params)}, Trainable: {format_number(trainable_params)}"


def setup_logging(
    level: str = "INFO",
    log_file: Optional[Union[str, Path]] = None,
    format_string: Optional[str] = None,
) -> None:
    """Setup logging configuration.
    
    Args:
        level: Logging level ("DEBUG", "INFO", "WARNING", "ERROR")
        log_file: Optional file to write logs to
        format_string: Custom format string for log messages
    """
    if format_string is None:
        format_string = "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    
    logging_config = {
        'level': getattr(logging, level.upper()),
        'format': format_string,
        'handlers': [logging.StreamHandler()]
    }
    
    if log_file is not None:
        log_file = Path(log_file)
        log_file.parent.mkdir(parents=True, exist_ok=True)
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(logging.Formatter(format_string))
        logging_config['handlers'].append(file_handler)
    
    logging.basicConfig(**logging_config)
    logger.info(f"Logging setup complete. Level: {level}")


def save_json(data: Dict[str, Any], file_path: Union[str, Path]) -> None:
    """Save data to a JSON file.
    
    Args:
        data: Data to save
        file_path: Path to save the file
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    with open(file_path, 'w') as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Data saved to {file_path}")


def load_json(file_path: Union[str, Path]) -> Dict[str, Any]:
    """Load data from a JSON file.
    
    Args:
        file_path: Path to the JSON file
    
    Returns:
        Loaded data
    """
    with open(file_path, 'r') as f:
        data = json.load(f)
    
    logger.info(f"Data loaded from {file_path}")
    return data


def ensure_dir(dir_path: Union[str, Path]) -> Path:
    """Ensure a directory exists, creating it if necessary.
    
    Args:
        dir_path: Path to the directory
    
    Returns:
        Path object for the directory
    """
    dir_path = Path(dir_path)
    dir_path.mkdir(parents=True, exist_ok=True)
    return dir_path


def get_gpu_memory_info() -> Dict[str, Any]:
    """Get GPU memory information.
    
    Returns:
        Dictionary with GPU memory statistics
    """
    if not torch.cuda.is_available():
        return {"gpu_available": False}
    
    device = torch.cuda.current_device()
    total_memory = torch.cuda.get_device_properties(device).total_memory
    allocated_memory = torch.cuda.memory_allocated(device)
    cached_memory = torch.cuda.memory_reserved(device)
    
    return {
        "gpu_available": True,
        "device_name": torch.cuda.get_device_name(device),
        "total_memory_gb": total_memory / (1024**3),
        "allocated_memory_gb": allocated_memory / (1024**3),
        "cached_memory_gb": cached_memory / (1024**3),
        "free_memory_gb": (total_memory - allocated_memory) / (1024**3),
    }


def clear_gpu_cache() -> None:
    """Clear GPU memory cache."""
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
        logger.info("GPU cache cleared")
    else:
        logger.warning("CUDA not available, cannot clear GPU cache")