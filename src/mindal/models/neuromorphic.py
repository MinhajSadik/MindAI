"""Neuromorphic Computing Simulation for MindAL.

This module implements brain-inspired neuromorphic computing capabilities that simulate
biological neural networks with spiking neurons, synaptic plasticity, and adaptive
learning mechanisms for 2025-2030 AI systems.

Key Features:
- Spiking neural networks (SNNs)
- Synaptic plasticity and learning
- Brain-inspired attention mechanisms
- Adaptive neural dynamics
- Bio-realistic learning algorithms
"""

import math
import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Optional, Tuple, List, Dict, Any
from dataclasses import dataclass
import numpy as np

from mindal.core.base import BaseModel
from mindal.core.config import ModelConfig
from mindal.core.registry import register_model


@dataclass
class NeuromorphicConfig(ModelConfig):
    """Configuration for Neuromorphic Computing Model."""
    
    # Model identification
    name: str = "neuromorphic"
    version: str = "1.0.0"
    architecture: str = "spiking_neural_network"
    
    # Neuromorphic parameters
    num_neurons: int = 1024
    num_layers: int = 8
    spike_threshold: float = 1.0
    refractory_period: float = 2.0
    membrane_decay: float = 0.95
    synaptic_strength: float = 0.1
    
    # Learning parameters
    learning_rate: float = 0.01
    plasticity_enabled: bool = True
    hebbian_learning: bool = True
    spike_timing_dependent_plasticity: bool = True
    
    # Biological parameters
    excitatory_ratio: float = 0.8
    inhibitory_ratio: float = 0.2
    noise_level: float = 0.1
    adaptation_enabled: bool = True


class SpikingNeuron(nn.Module):
    """Spiking neuron with biological dynamics."""
    
    def __init__(self, config: NeuromorphicConfig):
        super().__init__()
        self.config = config
        
        # Membrane potential
        self.membrane_potential = nn.Parameter(torch.zeros(config.num_neurons))
        self.spike_threshold = config.spike_threshold
        self.refractory_period = config.refractory_period
        self.membrane_decay = config.membrane_decay
        
        # Refractory state
        self.refractory_counter = nn.Parameter(torch.zeros(config.num_neurons))
        
        # Adaptation parameters
        self.adaptation_current = nn.Parameter(torch.zeros(config.num_neurons))
        self.adaptation_decay = 0.99
        
        # Noise
        self.noise_level = config.noise_level
    
    def forward(self, input_current: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass of spiking neuron."""
        
        batch_size, num_neurons = input_current.shape
        
        # Update membrane potential
        self.membrane_potential = self.membrane_potential * self.membrane_decay + input_current
        
        # Add noise
        if self.noise_level > 0:
            noise = torch.randn_like(self.membrane_potential) * self.noise_level
            self.membrane_potential = self.membrane_potential + noise
        
        # Check for spikes
        spikes = (self.membrane_potential >= self.spike_threshold).float()
        
        # Update refractory counter
        self.refractory_counter = torch.where(
            spikes > 0,
            torch.full_like(self.refractory_counter, self.refractory_period),
            torch.clamp(self.refractory_counter - 1, min=0)
        )
        
        # Reset membrane potential for refractory neurons
        self.membrane_potential = torch.where(
            self.refractory_counter > 0,
            torch.zeros_like(self.membrane_potential),
            self.membrane_potential
        )
        
        # Adaptation
        if self.config.adaptation_enabled:
            self.adaptation_current = self.adaptation_current * self.adaptation_decay + spikes
            self.membrane_potential = self.membrane_potential - self.adaptation_current * 0.1
        
        return spikes, self.membrane_potential


class SynapticPlasticity(nn.Module):
    """Synaptic plasticity with Hebbian learning and STDP."""
    
    def __init__(self, config: NeuromorphicConfig):
        super().__init__()
        self.config = config
        
        # Synaptic weights
        self.synaptic_weights = nn.Parameter(
            torch.randn(config.num_neurons, config.num_neurons) * config.synaptic_strength
        )
        
        # STDP parameters
        self.stdp_learning_rate = 0.01
        self.stdp_window = 20
        
        # Hebbian learning parameters
        self.hebbian_learning_rate = 0.001
        
        # Plasticity history
        self.spike_history = []
        self.max_history = 100
    
    def forward(
        self, 
        spikes: torch.Tensor, 
        membrane_potentials: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Apply synaptic plasticity and compute output."""
        
        batch_size, num_neurons = spikes.shape
        
        # Store spike history for STDP
        self.spike_history.append(spikes.detach().clone())
        if len(self.spike_history) > self.max_history:
            self.spike_history.pop(0)
        
        # Compute synaptic input
        synaptic_input = torch.matmul(spikes, self.synaptic_weights)
        
        # Apply plasticity if enabled
        if self.config.plasticity_enabled:
            self._apply_plasticity(spikes, membrane_potentials)
        
        return synaptic_input, self.synaptic_weights
    
    def _apply_plasticity(self, spikes: torch.Tensor, membrane_potentials: torch.Tensor):
        """Apply Hebbian learning and STDP."""
        
        # Hebbian learning
        if self.config.hebbian_learning:
            hebbian_update = torch.outer(spikes.mean(0), spikes.mean(0))
            self.synaptic_weights.data += self.hebbian_learning_rate * hebbian_update
        
        # STDP
        if self.config.spike_timing_dependent_plasticity and len(self.spike_history) > 1:
            self._apply_stdp()
    
    def _apply_stdp(self):
        """Apply Spike-Timing Dependent Plasticity."""
        
        if len(self.spike_history) < 2:
            return
        
        # Get recent spikes
        current_spikes = self.spike_history[-1]
        previous_spikes = self.spike_history[-2]
        
        # Compute STDP update
        stdp_update = torch.zeros_like(self.synaptic_weights)
        
        for i in range(self.synaptic_weights.shape[0]):
            for j in range(self.synaptic_weights.shape[1]):
                # Pre-post pairing (LTP)
                if previous_spikes[i] > 0 and current_spikes[j] > 0:
                    stdp_update[i, j] += self.stdp_learning_rate
                
                # Post-pre pairing (LTD)
                if current_spikes[i] > 0 and previous_spikes[j] > 0:
                    stdp_update[i, j] -= self.stdp_learning_rate * 0.5
        
        # Apply STDP update
        self.synaptic_weights.data += stdp_update


class NeuromorphicAttention(nn.Module):
    """Brain-inspired attention mechanism."""
    
    def __init__(self, config: NeuromorphicConfig):
        super().__init__()
        self.config = config
        
        # Attention neurons
        self.attention_neurons = SpikingNeuron(config)
        
        # Attention weights
        self.attention_weights = nn.Parameter(torch.randn(config.num_neurons, config.num_neurons))
        
        # Gating mechanism
        self.gate_neurons = SpikingNeuron(config)
        
        # Temporal dynamics
        self.temporal_decay = 0.9
        self.attention_memory = nn.Parameter(torch.zeros(config.num_neurons))
    
    def forward(self, spikes: torch.Tensor, membrane_potentials: torch.Tensor) -> torch.Tensor:
        """Apply neuromorphic attention."""
        
        batch_size, num_neurons = spikes.shape
        
        # Compute attention scores
        attention_scores = torch.matmul(spikes, self.attention_weights)
        
        # Apply temporal dynamics
        self.attention_memory = self.attention_memory * self.temporal_decay + attention_scores.mean(0)
        
        # Generate attention spikes
        attention_spikes, _ = self.attention_neurons(attention_scores)
        
        # Generate gate spikes
        gate_spikes, _ = self.gate_neurons(membrane_potentials)
        
        # Apply attention gating
        attended_spikes = spikes * attention_spikes * gate_spikes
        
        return attended_spikes


class NeuromorphicLayer(nn.Module):
    """Complete neuromorphic layer."""
    
    def __init__(self, config: NeuromorphicConfig):
        super().__init__()
        self.config = config
        
        # Neuromorphic components
        self.spiking_neurons = SpikingNeuron(config)
        self.synaptic_plasticity = SynapticPlasticity(config)
        self.neuromorphic_attention = NeuromorphicAttention(config)
        
        # Excitatory/Inhibitory balance
        self.excitatory_mask = torch.rand(config.num_neurons) < config.excitatory_ratio
        self.inhibitory_mask = ~self.excitatory_mask
        
        # Layer normalization
        self.layer_norm = nn.LayerNorm(config.num_neurons)
    
    def forward(
        self, 
        input_spikes: torch.Tensor,
        input_membrane: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Forward pass through neuromorphic layer."""
        
        batch_size, num_neurons = input_spikes.shape
        
        # Apply synaptic plasticity
        synaptic_input, synaptic_weights = self.synaptic_plasticity(input_spikes, input_membrane)
        
        # Apply excitatory/inhibitory balance
        excitatory_input = synaptic_input * self.excitatory_mask.to(synaptic_input.device)
        inhibitory_input = synaptic_input * self.inhibitory_mask.to(synaptic_input.device)
        
        balanced_input = excitatory_input - inhibitory_input * 0.5
        
        # Generate spikes
        spikes, membrane_potentials = self.spiking_neurons(balanced_input)
        
        # Apply neuromorphic attention
        attended_spikes = self.neuromorphic_attention(spikes, membrane_potentials)
        
        # Layer normalization
        normalized_spikes = self.layer_norm(attended_spikes)
        
        return normalized_spikes, membrane_potentials


class NeuromorphicMemory(nn.Module):
    """Neuromorphic memory system with persistent activity."""
    
    def __init__(self, config: NeuromorphicConfig):
        super().__init__()
        self.config = config
        
        # Memory neurons
        self.memory_neurons = SpikingNeuron(config)
        
        # Memory weights
        self.memory_weights = nn.Parameter(torch.randn(config.num_neurons, config.num_neurons))
        
        # Persistent activity
        self.persistent_activity = nn.Parameter(torch.zeros(config.num_neurons))
        self.persistence_decay = 0.99
        
        # Memory consolidation
        self.consolidation_rate = 0.01
    
    def forward(self, spikes: torch.Tensor, membrane_potentials: torch.Tensor) -> torch.Tensor:
        """Apply neuromorphic memory operations."""
        
        # Update persistent activity
        self.persistent_activity = self.persistent_activity * self.persistence_decay + spikes.mean(0)
        
        # Memory recall
        memory_input = torch.matmul(spikes, self.memory_weights) + self.persistent_activity.unsqueeze(0)
        
        # Generate memory spikes
        memory_spikes, _ = self.memory_neurons(memory_input)
        
        # Memory consolidation
        if self.config.plasticity_enabled:
            self.memory_weights.data += self.consolidation_rate * torch.outer(
                spikes.mean(0), memory_spikes.mean(0)
            )
        
        return memory_spikes


@register_model(
    name="neuromorphic",
    config=NeuromorphicConfig(),
    description="Revolutionary neuromorphic computing simulation for 2025-2030 AI"
)
class NeuromorphicModel(BaseModel):
    """Neuromorphic Computing Model for MindAL.
    
    This model implements brain-inspired neuromorphic computing capabilities:
    - Spiking neural networks (SNNs)
    - Synaptic plasticity and learning
    - Brain-inspired attention mechanisms
    - Adaptive neural dynamics
    - Bio-realistic learning algorithms
    """
    
    def __init__(self, config: NeuromorphicConfig):
        super().__init__(config)
        self.config = config
        
        # Input encoding
        self.input_encoder = nn.Linear(config.vocab_size, config.num_neurons)
        
        # Neuromorphic layers
        self.neuromorphic_layers = nn.ModuleList([
            NeuromorphicLayer(config) for _ in range(config.num_layers)
        ])
        
        # Neuromorphic memory
        self.neuromorphic_memory = NeuromorphicMemory(config)
        
        # Output decoding
        self.output_decoder = nn.Linear(config.num_neurons, config.vocab_size)
        
        # Spike-to-rate conversion
        self.spike_rate_window = 10
        self.spike_history = []
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.LayerNorm):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)
    
    def _encode_input(self, input_ids: torch.Tensor) -> torch.Tensor:
        """Encode input tokens to spike patterns."""
        
        batch_size, seq_len = input_ids.shape
        
        # One-hot encoding
        one_hot = F.one_hot(input_ids, num_classes=self.config.vocab_size).float()
        
        # Encode to neural activity
        neural_activity = self.input_encoder(one_hot)  # [batch, seq, num_neurons]
        
        # Convert to spike patterns
        spike_probability = torch.sigmoid(neural_activity)
        spikes = (torch.rand_like(spike_probability) < spike_probability).float()
        
        return spikes
    
    def _decode_output(self, spike_rates: torch.Tensor) -> torch.Tensor:
        """Decode spike rates to output logits."""
        
        return self.output_decoder(spike_rates)
    
    def _spike_rate_conversion(self, spikes: torch.Tensor) -> torch.Tensor:
        """Convert spike patterns to firing rates."""
        
        # Store spike history
        self.spike_history.append(spikes.detach().clone())
        if len(self.spike_history) > self.spike_rate_window:
            self.spike_history.pop(0)
        
        # Compute firing rate
        if len(self.spike_history) > 0:
            spike_rates = torch.stack(self.spike_history, dim=0).mean(0)
        else:
            spike_rates = spikes
        
        return spike_rates
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        labels: Optional[torch.Tensor] = None,
        return_spike_info: bool = False
    ) -> Dict[str, torch.Tensor]:
        """Forward pass with neuromorphic processing."""
        
        batch_size, seq_len = input_ids.shape
        
        # Encode input to spikes
        input_spikes = self._encode_input(input_ids)  # [batch, seq, num_neurons]
        
        # Initialize membrane potentials
        membrane_potentials = torch.zeros(batch_size, seq_len, self.config.num_neurons, device=input_ids.device)
        
        # Process through neuromorphic layers
        current_spikes = input_spikes
        layer_outputs = []
        
        for layer in self.neuromorphic_layers:
            layer_spikes, layer_membrane = layer(current_spikes, membrane_potentials)
            layer_outputs.append({
                "spikes": layer_spikes,
                "membrane": layer_membrane
            })
            current_spikes = layer_spikes
            membrane_potentials = layer_membrane
        
        # Apply neuromorphic memory
        memory_spikes = self.neuromorphic_memory(current_spikes, membrane_potentials)
        
        # Convert spikes to rates
        output_spike_rates = self._spike_rate_conversion(memory_spikes)
        
        # Decode to output
        logits = self._decode_output(output_spike_rates)
        
        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            # Shift for causal language modeling
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = nn.CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        
        outputs = {
            "logits": logits,
            "loss": loss,
            "spike_rates": output_spike_rates,
            "final_spikes": memory_spikes
        }
        
        if return_spike_info:
            outputs.update({
                "layer_outputs": layer_outputs,
                "input_spikes": input_spikes,
                "membrane_potentials": membrane_potentials
            })
        
        return outputs
    
    def generate_with_spiking_dynamics(
        self,
        input_ids: torch.Tensor,
        max_length: int = 100,
        temperature: float = 1.0,
        spike_threshold: Optional[float] = None
    ) -> torch.Tensor:
        """Generate text using spiking neural dynamics."""
        
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        generated = input_ids.clone()
        
        # Set spike threshold if provided
        original_threshold = self.spiking_neurons.spike_threshold
        if spike_threshold is not None:
            self.spiking_neurons.spike_threshold = spike_threshold
        
        for _ in range(max_length):
            # Forward pass
            outputs = self.forward(generated, return_spike_info=True)
            logits = outputs["logits"][:, -1, :]
            spike_rates = outputs["spike_rates"][:, -1, :]
            
            # Use spike rates to modulate generation
            spike_modulation = torch.sigmoid(spike_rates.mean(-1, keepdim=True))
            logits = logits * (1 + spike_modulation)
            
            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature
            
            # Sample next token
            probs = F.softmax(logits, dim=-1)
            next_token = torch.multinomial(probs, num_samples=1)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=-1)
        
        # Restore original spike threshold
        self.spiking_neurons.spike_threshold = original_threshold
        
        return generated
    
    def get_network_activity(self) -> Dict[str, torch.Tensor]:
        """Get current network activity statistics."""
        
        activity_stats = {}
        
        # Layer activity
        for i, layer in enumerate(self.neuromorphic_layers):
            activity_stats[f"layer_{i}_membrane"] = layer.spiking_neurons.membrane_potential
            activity_stats[f"layer_{i}_refractory"] = layer.spiking_neurons.refractory_counter
        
        # Memory activity
        activity_stats["memory_persistent"] = self.neuromorphic_memory.persistent_activity
        
        # Synaptic weights
        activity_stats["synaptic_weights"] = self.neuromorphic_layers[0].synaptic_plasticity.synaptic_weights
        
        return activity_stats
