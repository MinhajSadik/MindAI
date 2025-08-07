"""Training module for MindAI models.

This module provides comprehensive training capabilities including:
- Base trainer implementation
- Distributed training support
- Advanced optimization techniques
- Evaluation and metrics
- Checkpoint management
"""

from mindal.training.trainer import MindAITrainer
from mindal.training.auto_trainer import AutoTrainer
from mindal.training.distributed import DistributedTrainer
from mindal.training.optimizers import get_optimizer, get_scheduler
from mindal.training.metrics import compute_metrics, perplexity
from mindal.training.callbacks import (
    TrainingCallback,
    EarlyStoppingCallback,
    ModelCheckpointCallback,
    LearningRateSchedulerCallback,
    WandbCallback
)

__all__ = [
    "MindAITrainer",
    "AutoTrainer",
    "DistributedTrainer",
    "get_optimizer",
    "get_scheduler",
    "compute_metrics",
    "perplexity",
    "TrainingCallback",
    "EarlyStoppingCallback",
    "ModelCheckpointCallback",
    "LearningRateSchedulerCallback",
    "WandbCallback",
]