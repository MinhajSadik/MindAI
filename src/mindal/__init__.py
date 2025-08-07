"""MindAL: Advanced AI Model Development Platform.

This package provides a comprehensive framework for developing, training,
and deploying state-of-the-art AI models including MindAL-1, MindAL-2, and MindAL-3.
Built with industry best practices for automated training and scalable deployment.

Key Components:
- Core: Base classes, configurations, and utilities
- Models: Model implementations (MindAL-1, MindAL-2, MindAL-3)
- Training: Automated training frameworks and utilities
- Data: Intelligent data processing and management
- Evaluation: Comprehensive model evaluation and benchmarking
- Serving: Production-ready model deployment and serving
- Tools: Advanced development and deployment tools
"""

__version__ = "1.0.0"
__author__ = "MindAL Team"
__email__ = "team@mindal.com"
__license__ = "MIT"

# Import core components
from mindal.core import (
    ModelConfig,
    TrainingConfig,
    DataConfig,
    BaseModel,
    BaseTrainer,
    BaseDataLoader
)

# Import models
from mindal.models import MindAI1, MindAI2, MindAI3

# Import training utilities
from mindal.training import MindAITrainer, AutoTrainer

# Import data utilities
from mindal.data import TextDataset, DataCollatorForLanguageModeling

# Import evaluation utilities
from mindal.evaluation import compute_perplexity, compute_bleu

# Import serving utilities
from mindal.serving import InferenceEngine, MindALAPI

__all__ = [
    # Core
    "ModelConfig",
    "TrainingConfig",
    "DataConfig",
    "AutoTrainingConfig",
    "BaseModel",
    "BaseTrainer",
    "BaseDataLoader",
    # Models
    "MindAI1",
    "MindAI2",
    "MindAI3",
    # Training
    "MindAITrainer",
    "AutoTrainer",
    # Data
    "TextDataset",
    "DataCollatorForLanguageModeling",
    # Evaluation
    "compute_perplexity",
    "compute_bleu",
    # Serving
    "InferenceEngine",
    "MindALAPI",
]