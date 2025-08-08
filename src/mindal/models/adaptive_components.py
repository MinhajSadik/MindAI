"""Additional adaptive components for MindAL-3.

This module contains the AdaptiveInference and AdaptiveAI classes
that complete the adaptive AI implementation.
"""

import time
import logging
from typing import Dict, Optional, Any
from collections import deque
import pickle
from pathlib import Path

import torch
import torch.nn as nn
import numpy as np

from .adaptive_ai import AdaptiveConfig, AdaptiveMetrics, AdaptiveArchitecture, AdaptiveTraining

logger = logging.getLogger(__name__)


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
