"""Base classes for MindAI models, trainers, and data loaders."""

from abc import ABC, abstractmethod
from typing import Dict, Any, Optional, Union, Tuple, List
from pathlib import Path
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import PreTrainedModel, PreTrainedTokenizer
import logging

from mindal.core.config import ModelConfig, TrainingConfig, DataConfig

logger = logging.getLogger(__name__)


class BaseModel(nn.Module, ABC):
    """Base class for all MindAI models."""
    
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.config = config
        self.model_name = config.name
        self.model_version = config.version
        
    @abstractmethod
    def forward(
        self, 
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        """Forward pass of the model.
        
        Args:
            input_ids: Input token IDs
            attention_mask: Attention mask
            labels: Labels for training
            **kwargs: Additional arguments
            
        Returns:
            Dictionary containing model outputs
        """
        pass
    
    @abstractmethod
    def generate(
        self,
        input_ids: torch.Tensor,
        max_length: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        **kwargs
    ) -> torch.Tensor:
        """Generate text using the model.
        
        Args:
            input_ids: Input token IDs
            max_length: Maximum generation length
            temperature: Sampling temperature
            top_p: Top-p sampling parameter
            top_k: Top-k sampling parameter
            **kwargs: Additional generation arguments
            
        Returns:
            Generated token IDs
        """
        pass
    
    def get_num_parameters(self, trainable_only: bool = False) -> int:
        """Get the number of parameters in the model.
        
        Args:
            trainable_only: If True, count only trainable parameters
            
        Returns:
            Number of parameters
        """
        if trainable_only:
            return sum(p.numel() for p in self.parameters() if p.requires_grad)
        return sum(p.numel() for p in self.parameters())
    
    def save_pretrained(self, save_directory: Union[str, Path]) -> None:
        """Save the model to a directory.
        
        Args:
            save_directory: Directory to save the model
        """
        save_directory = Path(save_directory)
        save_directory.mkdir(parents=True, exist_ok=True)
        
        # Save model state dict
        torch.save(self.state_dict(), save_directory / "pytorch_model.bin")
        
        # Save config
        self.config.to_yaml(save_directory / "config.yaml")
        
        logger.info(f"Model saved to {save_directory}")
    
    @classmethod
    def from_pretrained(
        cls, 
        model_path: Union[str, Path],
        config: Optional[ModelConfig] = None
    ) -> "BaseModel":
        """Load a model from a directory.
        
        Args:
            model_path: Path to the saved model
            config: Optional config override
            
        Returns:
            Loaded model instance
        """
        model_path = Path(model_path)
        
        # Load config if not provided
        if config is None:
            config = ModelConfig.from_yaml(model_path / "config.yaml")
        
        # Create model instance
        model = cls(config)
        
        # Load state dict
        state_dict = torch.load(model_path / "pytorch_model.bin", map_location="cpu")
        model.load_state_dict(state_dict)
        
        logger.info(f"Model loaded from {model_path}")
        return model


class BaseTrainer(ABC):
    """Base class for all MindAI trainers."""
    
    def __init__(
        self,
        model: BaseModel,
        training_config: TrainingConfig,
        train_dataloader: DataLoader,
        eval_dataloader: Optional[DataLoader] = None,
        tokenizer: Optional[PreTrainedTokenizer] = None,
    ):
        self.model = model
        self.config = training_config
        self.train_dataloader = train_dataloader
        self.eval_dataloader = eval_dataloader
        self.tokenizer = tokenizer
        
        # Training state
        self.global_step = 0
        self.epoch = 0
        self.best_metric = float('inf')
        
        # Setup optimizer and scheduler
        self.optimizer = self._setup_optimizer()
        self.scheduler = self._setup_scheduler()
        
    @abstractmethod
    def train(self) -> Dict[str, Any]:
        """Train the model.
        
        Returns:
            Training metrics and results
        """
        pass
    
    @abstractmethod
    def evaluate(self) -> Dict[str, float]:
        """Evaluate the model.
        
        Returns:
            Evaluation metrics
        """
        pass
    
    def _setup_optimizer(self) -> torch.optim.Optimizer:
        """Setup the optimizer."""
        if self.config.optimizer.lower() == "adamw":
            return torch.optim.AdamW(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=(self.config.adam_beta1, self.config.adam_beta2),
                eps=self.config.adam_epsilon,
            )
        elif self.config.optimizer.lower() == "adam":
            return torch.optim.Adam(
                self.model.parameters(),
                lr=self.config.learning_rate,
                weight_decay=self.config.weight_decay,
                betas=(self.config.adam_beta1, self.config.adam_beta2),
                eps=self.config.adam_epsilon,
            )
        else:
            raise ValueError(f"Unsupported optimizer: {self.config.optimizer}")
    
    def _setup_scheduler(self) -> Optional[torch.optim.lr_scheduler._LRScheduler]:
        """Setup the learning rate scheduler."""
        if self.config.lr_scheduler.lower() == "cosine":
            return torch.optim.lr_scheduler.CosineAnnealingLR(
                self.optimizer,
                T_max=self.config.num_epochs,
            )
        elif self.config.lr_scheduler.lower() == "linear":
            return torch.optim.lr_scheduler.LinearLR(
                self.optimizer,
                start_factor=1.0,
                end_factor=0.0,
                total_iters=self.config.num_epochs,
            )
        return None
    
    def save_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Save training checkpoint.
        
        Args:
            checkpoint_path: Path to save the checkpoint
        """
        checkpoint = {
            "model_state_dict": self.model.state_dict(),
            "optimizer_state_dict": self.optimizer.state_dict(),
            "global_step": self.global_step,
            "epoch": self.epoch,
            "best_metric": self.best_metric,
            "config": self.config,
        }
        
        if self.scheduler is not None:
            checkpoint["scheduler_state_dict"] = self.scheduler.state_dict()
        
        torch.save(checkpoint, checkpoint_path)
        logger.info(f"Checkpoint saved to {checkpoint_path}")
    
    def load_checkpoint(self, checkpoint_path: Union[str, Path]) -> None:
        """Load training checkpoint.
        
        Args:
            checkpoint_path: Path to the checkpoint
        """
        checkpoint = torch.load(checkpoint_path, map_location="cpu")
        
        self.model.load_state_dict(checkpoint["model_state_dict"])
        self.optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
        self.global_step = checkpoint["global_step"]
        self.epoch = checkpoint["epoch"]
        self.best_metric = checkpoint["best_metric"]
        
        if self.scheduler is not None and "scheduler_state_dict" in checkpoint:
            self.scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
        
        logger.info(f"Checkpoint loaded from {checkpoint_path}")


class BaseDataLoader(ABC):
    """Base class for all MindAI data loaders."""
    
    def __init__(self, config: DataConfig, tokenizer: PreTrainedTokenizer):
        self.config = config
        self.tokenizer = tokenizer
        
    @abstractmethod
    def get_train_dataloader(self) -> DataLoader:
        """Get the training data loader.
        
        Returns:
            Training DataLoader
        """
        pass
    
    @abstractmethod
    def get_eval_dataloader(self) -> Optional[DataLoader]:
        """Get the evaluation data loader.
        
        Returns:
            Evaluation DataLoader or None
        """
        pass
    
    @abstractmethod
    def get_test_dataloader(self) -> Optional[DataLoader]:
        """Get the test data loader.
        
        Returns:
            Test DataLoader or None
        """
        pass
    
    def preprocess_data(self, examples: Dict[str, List[Any]]) -> Dict[str, List[Any]]:
        """Preprocess data examples.
        
        Args:
            examples: Batch of examples
            
        Returns:
            Preprocessed examples
        """
        # Default implementation - tokenize text
        texts = examples[self.config.text_column]
        
        tokenized = self.tokenizer(
            texts,
            truncation=self.config.truncation,
            padding=self.config.padding,
            max_length=self.config.max_length,
            return_tensors="pt",
        )
        
        return {
            "input_ids": tokenized["input_ids"],
            "attention_mask": tokenized["attention_mask"],
        }


class BaseDataset(Dataset, ABC):
    """Base dataset class for MindAI."""
    
    def __init__(self, data_path: str, tokenizer: PreTrainedTokenizer, config: DataConfig):
        self.data_path = data_path
        self.tokenizer = tokenizer
        self.config = config
        self.data = self._load_data()
        
    @abstractmethod
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load data from file.
        
        Returns:
            List of data examples
        """
        pass
    
    @abstractmethod
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        """Get a single data example.
        
        Args:
            idx: Index of the example
            
        Returns:
            Tokenized example
        """
        pass
    
    def __len__(self) -> int:
        """Get the length of the dataset.
        
        Returns:
            Number of examples
        """
        return len(self.data)