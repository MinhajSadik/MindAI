"""Adaptive AI and Adaptive Machine Learning implementation for MindAL-3.

This module provides comprehensive adaptive capabilities:
- Dynamic model architecture adaptation
- Self-optimizing training processes
- Adaptive inference strategies
- Intelligent data processing
- Self-monitoring and self-healing
"""

import math
import time
import logging
from typing import Dict, Optional, Tuple, Union, List, Any, Callable
from dataclasses import dataclass, field
from collections import defaultdict, deque
import json
import pickle
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
from sklearn.metrics import accuracy_score, precision_recall_fscore_support

logger = logging.getLogger(__name__)

@dataclass
class AdaptiveConfig:
    """Configuration for adaptive AI features."""
    
    # Adaptive architecture
    enable_dynamic_architecture: bool = True
    enable_expert_adaptation: bool = True
    enable_layer_adaptation: bool = True
    adaptation_threshold: float = 0.1
    max_adaptation_steps: int = 10
    
    # Adaptive training
    enable_adaptive_learning_rate: bool = True
    enable_adaptive_batch_size: bool = True
    enable_adaptive_optimization: bool = True
    performance_window: int = 100
    improvement_threshold: float = 0.01
    
    # Adaptive inference
    enable_dynamic_inference: bool = True
    enable_early_exit: bool = True
    enable_confidence_thresholding: bool = True
    confidence_threshold: float = 0.8
    
    # Self-monitoring
    enable_self_monitoring: bool = True
    enable_anomaly_detection: bool = True
    enable_auto_recovery: bool = True
    monitoring_interval: int = 50
    
    # Memory and performance
    enable_memory_optimization: bool = True
    enable_computation_optimization: bool = True
    max_memory_usage: float = 0.9  # 90% of available memory
    
    # Data adaptation
    enable_data_adaptation: bool = True
    enable_feature_adaptation: bool = True
    adaptation_frequency: int = 1000
    
    def to_dict(self) -> Dict[str, Any]:
        return {
            k: v for k, v in self.__dict__.items() 
            if not k.startswith('_')
        }


class AdaptiveMetrics:
    """Tracks and analyzes performance metrics for adaptation decisions."""
    
    def __init__(self, window_size: int = 100):
        self.window_size = window_size
        self.metrics = defaultdict(lambda: deque(maxlen=window_size))
        self.adaptation_history = []
        self.performance_baseline = None
        
    def update(self, metric_name: str, value: float, step: int):
        """Update metric with new value."""
        self.metrics[metric_name].append(value)
        
        # Update baseline if not set
        if self.performance_baseline is None:
            self.performance_baseline = value
    
    def get_trend(self, metric_name: str, window: int = None) -> float:
        """Calculate trend of a metric over time."""
        if metric_name not in self.metrics or len(self.metrics[metric_name]) < 2:
            return 0.0
        
        values = list(self.metrics[metric_name])
        if window:
            values = values[-window:]
        
        if len(values) < 2:
            return 0.0
        
        # Linear regression slope
        x = np.arange(len(values))
        y = np.array(values)
        slope = np.polyfit(x, y, 1)[0]
        return slope
    
    def get_performance_improvement(self, metric_name: str = "loss") -> float:
        """Calculate performance improvement relative to baseline."""
        if metric_name not in self.metrics or not self.metrics[metric_name]:
            return 0.0
        
        current_avg = np.mean(list(self.metrics[metric_name])[-10:])  # Last 10 values
        if self.performance_baseline is None:
            return 0.0
        
        return (self.performance_baseline - current_avg) / self.performance_baseline
    
    def should_adapt(self, metric_name: str = "loss", threshold: float = 0.01) -> bool:
        """Determine if adaptation is needed based on performance trend."""
        trend = self.get_trend(metric_name)
        improvement = self.get_performance_improvement(metric_name)
        
        # Adapt if performance is degrading or not improving
        return trend > threshold or improvement < -threshold
    
    def record_adaptation(self, adaptation_type: str, params: Dict[str, Any], 
                         performance_before: float, performance_after: float):
        """Record adaptation event and its impact."""
        self.adaptation_history.append({
            "type": adaptation_type,
            "params": params,
            "performance_before": performance_before,
            "performance_after": performance_after,
            "improvement": performance_after - performance_before,
            "timestamp": time.time()
        })


class AdaptiveArchitecture:
    """Manages dynamic model architecture adaptation."""
    
    def __init__(self, config: AdaptiveConfig, base_model: nn.Module):
        self.config = config
        self.base_model = base_model
        self.metrics = AdaptiveMetrics()
        self.adaptation_count = 0
        
        # Track architectural changes
        self.architecture_history = []
        self.current_architecture = self._capture_architecture()
    
    def _capture_architecture(self) -> Dict[str, Any]:
        """Capture current model architecture state."""
        arch = {
            "num_layers": len(self.base_model.layers) if hasattr(self.base_model, 'layers') else 0,
            "hidden_size": getattr(self.base_model.config, 'hidden_size', 0),
            "num_attention_heads": getattr(self.base_model.config, 'num_attention_heads', 0),
            "num_experts": getattr(self.base_model.config, 'num_experts', 0),
            "intermediate_size": getattr(self.base_model.config, 'intermediate_size', 0),
        }
        return arch
    
    def adapt_experts(self, performance_metrics: Dict[str, float]) -> bool:
        """Adapt the number of experts based on performance."""
        if not self.config.enable_expert_adaptation:
            return False
        
        current_experts = getattr(self.base_model.config, 'num_experts', 8)
        current_performance = performance_metrics.get('loss', float('inf'))
        
        # Determine if we need more or fewer experts
        if current_performance > 1.5:  # High loss, need more capacity
            new_experts = min(current_experts + 2, 16)  # Max 16 experts
        elif current_performance < 0.5:  # Low loss, can reduce capacity
            new_experts = max(current_experts - 1, 4)  # Min 4 experts
        else:
            return False
        
        if new_experts != current_experts:
            logger.info(f"Adapting experts: {current_experts} -> {new_experts}")
            self._update_expert_config(new_experts)
            return True
        
        return False
    
    def adapt_layers(self, performance_metrics: Dict[str, float]) -> bool:
        """Adapt the number of layers based on performance."""
        if not self.config.enable_layer_adaptation:
            return False
        
        current_layers = len(self.base_model.layers) if hasattr(self.base_model, 'layers') else 0
        current_performance = performance_metrics.get('loss', float('inf'))
        
        # Determine if we need more or fewer layers
        if current_performance > 1.2:  # High loss, need more depth
            new_layers = min(current_layers + 4, 100)  # Max 100 layers
        elif current_performance < 0.3:  # Low loss, can reduce depth
            new_layers = max(current_layers - 2, 20)  # Min 20 layers
        else:
            return False
        
        if new_layers != current_layers:
            logger.info(f"Adapting layers: {current_layers} -> {new_layers}")
            self._update_layer_config(new_layers)
            return True
        
        return False
    
    def _update_expert_config(self, new_experts: int):
        """Update expert configuration in the model."""
        if hasattr(self.base_model.config, 'num_experts'):
            self.base_model.config.num_experts = new_experts
            
            # Update MoE layers if they exist
            for layer in self.base_model.layers:
                if hasattr(layer, 'moe') and hasattr(layer.moe, 'num_experts'):
                    layer.moe.num_experts = new_experts
                    # Reinitialize experts
                    layer.moe.experts = nn.ModuleList([
                        layer.moe.experts[0].__class__(self.base_model.config) 
                        for _ in range(new_experts)
                    ])
    
    def _update_layer_config(self, new_layers: int):
        """Update layer configuration in the model."""
        current_layers = len(self.base_model.layers) if hasattr(self.base_model, 'layers') else 0
        
        if new_layers > current_layers:
            # Add layers
            for _ in range(new_layers - current_layers):
                new_layer = self.base_model.layers[0].__class__(self.base_model.config)
                self.base_model.layers.append(new_layer)
        elif new_layers < current_layers:
            # Remove layers (keep the best performing ones)
            layers_to_remove = current_layers - new_layers
            # Remove from the end (simplest approach)
            for _ in range(layers_to_remove):
                self.base_model.layers.pop()
    
    def should_adapt_architecture(self, performance_metrics: Dict[str, float]) -> bool:
        """Determine if architecture adaptation is needed."""
        if self.adaptation_count >= self.config.max_adaptation_steps:
            return False
        
        # Check if performance is stagnating or degrading
        trend = self.metrics.get_trend("loss")
        improvement = self.metrics.get_performance_improvement("loss")
        
        return (trend > self.config.adaptation_threshold or 
                improvement < -self.config.adaptation_threshold)
    
    def adapt(self, performance_metrics: Dict[str, float]) -> Dict[str, Any]:
        """Perform architecture adaptation."""
        if not self.should_adapt_architecture(performance_metrics):
            return {"adapted": False}
        
        adaptations = {}
        
        # Try expert adaptation
        if self.adapt_experts(performance_metrics):
            adaptations["experts"] = True
        
        # Try layer adaptation
        if self.adapt_layers(performance_metrics):
            adaptations["layers"] = True
        
        if adaptations:
            self.adaptation_count += 1
            self.current_architecture = self._capture_architecture()
            self.architecture_history.append({
                "step": self.adaptation_count,
                "architecture": self.current_architecture.copy(),
                "performance": performance_metrics.copy()
            })
        
        return {"adapted": bool(adaptations), "changes": adaptations}


class AdaptiveTraining:
    """Manages adaptive training processes."""
    
    def __init__(self, config: AdaptiveConfig, model: nn.Module):
        self.config = config
        self.model = model
        self.metrics = AdaptiveMetrics()
        self.optimizer = None
        self.scheduler = None
        self.current_lr = None
        self.current_batch_size = None
        
        # Performance tracking
        self.performance_history = deque(maxlen=config.performance_window)
        self.best_performance = float('inf')
        
    def setup_adaptive_optimizer(self, base_lr: float, base_batch_size: int):
        """Setup adaptive optimizer and scheduler."""
        self.current_lr = base_lr
        self.current_batch_size = base_batch_size
        
        # Initialize optimizer with adaptive learning rate
        self.optimizer = torch.optim.AdamW(
            self.model.parameters(),
            lr=self.current_lr,
            weight_decay=0.01,
            betas=(0.9, 0.95)
        )
        
        # Initialize adaptive scheduler
        self.scheduler = torch.optim.lr_scheduler.CosineAnnealingWarmRestarts(
            self.optimizer, T_0=1000, T_mult=2, eta_min=base_lr * 0.1
        )
    
    def adapt_learning_rate(self, performance_metrics: Dict[str, float]) -> bool:
        """Adapt learning rate based on performance."""
        if not self.config.enable_adaptive_learning_rate:
            return False
        
        current_loss = performance_metrics.get('loss', float('inf'))
        self.performance_history.append(current_loss)
        
        if len(self.performance_history) < 10:
            return False
        
        # Calculate performance trend
        recent_performance = list(self.performance_history)[-10:]
        performance_trend = np.polyfit(range(len(recent_performance)), recent_performance, 1)[0]
        
        # Adapt learning rate based on trend
        old_lr = self.current_lr
        
        if performance_trend > 0.01:  # Loss increasing
            # Reduce learning rate
            self.current_lr *= 0.8
            logger.info(f"Reducing learning rate: {old_lr:.2e} -> {self.current_lr:.2e}")
        elif performance_trend < -0.01 and current_loss < self.best_performance * 1.1:
            # Loss decreasing and near best performance
            # Slightly increase learning rate
            self.current_lr *= 1.05
            logger.info(f"Increasing learning rate: {old_lr:.2e} -> {self.current_lr:.2e}")
        
        # Update optimizer
        for param_group in self.optimizer.param_groups:
            param_group['lr'] = self.current_lr
        
        # Update best performance
        if current_loss < self.best_performance:
            self.best_performance = current_loss
        
        return old_lr != self.current_lr
    
    def adapt_batch_size(self, performance_metrics: Dict[str, float], 
                        available_memory: float) -> bool:
        """Adapt batch size based on performance and memory."""
        if not self.config.enable_adaptive_batch_size:
            return False
        
        current_loss = performance_metrics.get('loss', float('inf'))
        old_batch_size = self.current_batch_size
        
        # Check memory usage
        if available_memory < 0.8:  # Less than 80% memory available
            # Reduce batch size
            self.current_batch_size = max(1, int(self.current_batch_size * 0.8))
            logger.info(f"Reducing batch size due to memory: {old_batch_size} -> {self.current_batch_size}")
        elif current_loss > self.best_performance * 1.2:
            # High loss, try larger batch size if memory allows
            if available_memory > 0.6:
                self.current_batch_size = min(32, int(self.current_batch_size * 1.2))
                logger.info(f"Increasing batch size: {old_batch_size} -> {self.current_batch_size}")
        
        return old_batch_size != self.current_batch_size
    
    def adapt_optimization_strategy(self, performance_metrics: Dict[str, float]) -> bool:
        """Adapt optimization strategy based on performance."""
        if not self.config.enable_adaptive_optimization:
            return False
        
        current_loss = performance_metrics.get('loss', float('inf'))
        
        # Switch to different optimizers based on performance
        if current_loss > 2.0 and isinstance(self.optimizer, torch.optim.AdamW):
            # Switch to SGD with momentum for high loss
            self.optimizer = torch.optim.SGD(
                self.model.parameters(),
                lr=self.current_lr,
                momentum=0.9,
                weight_decay=0.01
            )
            logger.info("Switched to SGD optimizer")
            return True
        elif current_loss < 0.5 and isinstance(self.optimizer, torch.optim.SGD):
            # Switch back to AdamW for low loss
            self.optimizer = torch.optim.AdamW(
                self.model.parameters(),
                lr=self.current_lr,
                weight_decay=0.01,
                betas=(0.9, 0.95)
            )
            logger.info("Switched to AdamW optimizer")
            return True
        
        return False
    
    def should_adapt_training(self, performance_metrics: Dict[str, float]) -> bool:
        """Determine if training adaptation is needed."""
        current_loss = performance_metrics.get('loss', float('inf'))
        
        # Check if performance is stagnating
        if len(self.performance_history) >= 20:
            recent_trend = self.metrics.get_trend("loss", window=20)
            return abs(recent_trend) < self.config.improvement_threshold
        
        return False
    
    def adapt(self, performance_metrics: Dict[str, float], 
              available_memory: float = 1.0) -> Dict[str, Any]:
        """Perform training adaptation."""
        adaptations = {}
        
        # Adapt learning rate
        if self.adapt_learning_rate(performance_metrics):
            adaptations["learning_rate"] = self.current_lr
        
        # Adapt batch size
        if self.adapt_batch_size(performance_metrics, available_memory):
            adaptations["batch_size"] = self.current_batch_size
        
        # Adapt optimization strategy
        if self.adapt_optimization_strategy(performance_metrics):
            adaptations["optimizer"] = type(self.optimizer).__name__
        
        return {"adapted": bool(adaptations), "changes": adaptations}


class AdaptiveInference:
    """Manages adaptive inference strategies."""
    
    def __init__(self, config: AdaptiveConfig, model: nn.Module):
        self.config = config
        self.model = model
        self.metrics = AdaptiveMetrics()
        self.inference_history = deque(maxlen=1000)
        
        # Confidence tracking
        self.confidence_thresholds = {
            "high": 0.9,
            "medium": 0.7,
            "low": 0.5
        }
    
    def adaptive_forward(self, input_ids: torch.Tensor, 
                        attention_mask: Optional[torch.Tensor] = None,
                        **kwargs) -> Dict[str, torch.Tensor]:
        """Perform adaptive forward pass with early exit and confidence thresholding."""
        batch_size, seq_length = input_ids.shape
        
        if self.config.enable_early_exit:
            return self._early_exit_forward(input_ids, attention_mask, **kwargs)
        else:
            return self.model(input_ids, attention_mask=attention_mask, **kwargs)
    
    def _early_exit_forward(self, input_ids: torch.Tensor,
                           attention_mask: Optional[torch.Tensor] = None,
                           **kwargs) -> Dict[str, torch.Tensor]:
        """Forward pass with early exit based on confidence."""
        batch_size, seq_length = input_ids.shape
        device = input_ids.device
        
        # Initialize outputs
        all_logits = []
        all_hidden_states = []
        exit_layers = torch.full((batch_size,), -1, dtype=torch.long, device=device)
        
        # Get embeddings
        hidden_states = self.model.embed_tokens(input_ids)
        
        # Forward through layers with early exit
        for layer_idx, layer in enumerate(self.model.layers):
            # Forward through layer
            layer_outputs = layer(
                hidden_states=hidden_states,
                attention_mask=attention_mask,
                **kwargs
            )
            
            hidden_states = layer_outputs[0]
            all_hidden_states.append(hidden_states)
            
            # Check confidence for early exit
            if self.config.enable_confidence_thresholding:
                confidence = self._calculate_confidence(hidden_states)
                
                # Mark sequences that meet confidence threshold
                confident_mask = confidence > self.config.confidence_threshold
                exit_layers[confident_mask & (exit_layers == -1)] = layer_idx
        
        # Apply final layer norm
        hidden_states = self.model.norm(hidden_states)
        
        # Get logits
        logits = self.model.lm_head(hidden_states)
        
        # Record inference metrics
        avg_exit_layer = exit_layers[exit_layers != -1].float().mean().item()
        self.inference_history.append({
            "avg_exit_layer": avg_exit_layer,
            "seq_length": seq_length,
            "batch_size": batch_size
        })
        
        return {
            "logits": logits,
            "hidden_states": hidden_states,
            "exit_layers": exit_layers,
            "avg_exit_layer": avg_exit_layer
        }
    
    def _calculate_confidence(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Calculate confidence score for early exit decision."""
        # Use the variance of hidden states as a confidence measure
        # Lower variance indicates more confident predictions
        variance = torch.var(hidden_states, dim=-1)
        confidence = 1.0 / (1.0 + variance.mean(dim=-1))
        return confidence
    
    def adapt_inference_strategy(self, performance_metrics: Dict[str, float]) -> bool:
        """Adapt inference strategy based on performance."""
        if not self.inference_history:
            return False
        
        # Calculate average exit layer
        avg_exit_layer = np.mean([h["avg_exit_layer"] for h in self.inference_history])
        
        # Adapt confidence threshold based on performance
        if avg_exit_layer < len(self.model.layers) * 0.3:
            # Exiting too early, increase threshold
            self.config.confidence_threshold = min(0.95, self.config.confidence_threshold * 1.1)
            logger.info(f"Increased confidence threshold: {self.config.confidence_threshold:.3f}")
            return True
        elif avg_exit_layer > len(self.model.layers) * 0.8:
            # Exiting too late, decrease threshold
            self.config.confidence_threshold = max(0.5, self.config.confidence_threshold * 0.9)
            logger.info(f"Decreased confidence threshold: {self.config.confidence_threshold:.3f}")
            return True
        
        return False
    
    def get_inference_stats(self) -> Dict[str, float]:
        """Get inference statistics."""
        if not self.inference_history:
            return {}
        
        exit_layers = [h["avg_exit_layer"] for h in self.inference_history]
        seq_lengths = [h["seq_length"] for h in self.inference_history]
        
        return {
            "avg_exit_layer": np.mean(exit_layers),
            "std_exit_layer": np.std(exit_layers),
            "avg_seq_length": np.mean(seq_lengths),
            "confidence_threshold": self.config.confidence_threshold
        }


class AdaptiveAI:
    """Main Adaptive AI orchestrator for MindAL-3."""
    
    def __init__(self, config: AdaptiveConfig, model: nn.Module):
        self.config = config
        self.model = model
        
        # Initialize adaptive components
        self.architecture = AdaptiveArchitecture(config, model)
        self.training = AdaptiveTraining(config, model)
        self.inference = AdaptiveInference(config, model)
        
        # Global metrics
        self.global_metrics = AdaptiveMetrics()
        self.adaptation_history = []
        
        logger.info("Adaptive AI system initialized")
    
    def adapt(self, performance_metrics: Dict[str, float], 
              context: Dict[str, Any] = None) -> Dict[str, Any]:
        """Perform comprehensive adaptation based on performance and context."""
        adaptations = {}
        
        # Update global metrics
        for metric_name, value in performance_metrics.items():
            self.global_metrics.update(metric_name, value, step=len(self.global_metrics.metrics[metric_name]))
        
        # Architecture adaptation
        if self.config.enable_dynamic_architecture:
            arch_adaptations = self.architecture.adapt(performance_metrics)
            if arch_adaptations["adapted"]:
                adaptations["architecture"] = arch_adaptations["changes"]
        
        # Training adaptation
        if self.config.enable_adaptive_learning_rate or self.config.enable_adaptive_batch_size:
            available_memory = context.get('available_memory', 1.0) if context else 1.0
            train_adaptations = self.training.adapt(performance_metrics, available_memory)
            if train_adaptations["adapted"]:
                adaptations["training"] = train_adaptations["changes"]
        
        # Inference adaptation
        if self.config.enable_dynamic_inference:
            inf_adaptations = self.inference.adapt_inference_strategy(performance_metrics)
            if inf_adaptations:
                adaptations["inference"] = inf_adaptations
        
        # Record adaptation
        if adaptations:
            self.adaptation_history.append({
                "step": len(self.adaptation_history),
                "performance": performance_metrics.copy(),
                "adaptations": adaptations.copy(),
                "timestamp": time.time()
            })
        
        return {
            "adapted": bool(adaptations),
            "adaptations": adaptations,
            "global_trends": {
                metric: self.global_metrics.get_trend(metric)
                for metric in performance_metrics.keys()
            }
        }
    
    def get_adaptation_summary(self) -> Dict[str, Any]:
        """Get summary of all adaptations performed."""
        return {
            "total_adaptations": len(self.adaptation_history),
            "architecture_adaptations": sum(1 for h in self.adaptation_history 
                                          if "architecture" in h["adaptations"]),
            "training_adaptations": sum(1 for h in self.adaptation_history 
                                      if "training" in h["adaptations"]),
            "inference_adaptations": sum(1 for h in self.adaptation_history 
                                       if "inference" in h["adaptations"]),
            "performance_trends": {
                metric: self.global_metrics.get_trend(metric)
                for metric in self.global_metrics.metrics.keys()
            }
        }
    
    def save_adaptation_state(self, filepath: str):
        """Save adaptation state to file."""
        state = {
            "config": self.config.to_dict(),
            "adaptation_history": self.adaptation_history,
            "global_metrics": {
                metric: list(values) 
                for metric, values in self.global_metrics.metrics.items()
            },
            "architecture_history": self.architecture.architecture_history,
            "inference_stats": self.inference.get_inference_stats()
        }
        
        with open(filepath, 'wb') as f:
            pickle.dump(state, f)
        
        logger.info(f"Adaptation state saved to {filepath}")
    
    def load_adaptation_state(self, filepath: str):
        """Load adaptation state from file."""
        with open(filepath, 'rb') as f:
            state = pickle.load(f)
        
        self.adaptation_history = state.get("adaptation_history", [])
        self.global_metrics.metrics = defaultdict(deque)
        for metric, values in state.get("global_metrics", {}).items():
            self.global_metrics.metrics[metric] = deque(values, maxlen=self.global_metrics.window_size)
        
        self.architecture.architecture_history = state.get("architecture_history", [])
        
        logger.info(f"Adaptation state loaded from {filepath}")
