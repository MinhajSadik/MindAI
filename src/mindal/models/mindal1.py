"""MindAI-1: Base transformer language model implementation.

This module implements the foundational MindAI-1 model with a standard
transformer architecture optimized for language understanding and generation.
"""

import math
from typing import Dict, Optional, Tuple, Union
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

from mindal.core.base import BaseModel
from mindal.core.config import ModelConfig
from mindal.core.registry import register_model


@dataclass
class MindAI1Config(ModelConfig):
    """Configuration for MindAI-1 model."""
    
    # Model identification
    name: str = "mindai-1"
    version: str = "1.0.0"
    architecture: str = "transformer"
    
    # Model dimensions (7B parameter configuration)
    vocab_size: int = 50257
    max_seq_length: int = 2048
    hidden_size: int = 4096
    num_layers: int = 32
    num_attention_heads: int = 32
    intermediate_size: int = 16384
    
    # Attention configuration
    attention_dropout: float = 0.1
    hidden_dropout: float = 0.1
    layer_norm_epsilon: float = 1e-5
    
    # Activation and initialization
    activation_function: str = "gelu"
    initializer_range: float = 0.02
    
    # Position embeddings
    use_absolute_position_embeddings: bool = True
    use_rotary_position_embeddings: bool = False
    
    # Advanced features
    use_cache: bool = True
    gradient_checkpointing: bool = False
    tie_word_embeddings: bool = True


class MindAI1Attention(nn.Module):
    """Multi-head self-attention mechanism for MindAI-1."""
    
    def __init__(self, config: MindAI1Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.head_dim = self.hidden_size // self.num_heads
        
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"Hidden size ({self.hidden_size}) must be divisible by "
                f"number of attention heads ({self.num_heads})"
            )
        
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Linear projections for Q, K, V
        self.query = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.key = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        self.value = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        
        # Output projection
        self.out_proj = nn.Linear(self.hidden_size, self.hidden_size, bias=False)
        
        # Dropout
        self.attention_dropout = nn.Dropout(config.attention_dropout)
        self.output_dropout = nn.Dropout(config.hidden_dropout)
        
        # Causal mask
        self.register_buffer(
            "causal_mask",
            torch.tril(torch.ones(config.max_seq_length, config.max_seq_length))
            .view(1, 1, config.max_seq_length, config.max_seq_length)
        )
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_length, _ = hidden_states.size()
        
        # Compute Q, K, V
        query = self.query(hidden_states)
        key = self.key(hidden_states)
        value = self.value(hidden_states)
        
        # Reshape for multi-head attention
        query = query.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        key = key.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        value = value.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        
        # Handle past key-value cache
        if past_key_value is not None:
            past_key, past_value = past_key_value
            key = torch.cat([past_key, key], dim=-2)
            value = torch.cat([past_value, value], dim=-2)
        
        present_key_value = (key, value) if use_cache else None
        
        # Compute attention scores
        attention_scores = torch.matmul(query, key.transpose(-2, -1)) * self.scale
        
        # Apply causal mask
        if attention_scores.size(-1) <= self.causal_mask.size(-1):
            causal_mask = self.causal_mask[:, :, :seq_length, :attention_scores.size(-1)]
            attention_scores = attention_scores.masked_fill(causal_mask == 0, float('-inf'))
        
        # Apply attention mask if provided
        if attention_mask is not None:
            attention_scores = attention_scores + attention_mask
        
        # Compute attention probabilities
        attention_probs = F.softmax(attention_scores, dim=-1)
        attention_probs = self.attention_dropout(attention_probs)
        
        # Apply attention to values
        context = torch.matmul(attention_probs, value)
        
        # Reshape and project output
        context = context.transpose(1, 2).contiguous().view(
            batch_size, seq_length, self.hidden_size
        )
        output = self.out_proj(context)
        output = self.output_dropout(output)
        
        return output, present_key_value


class MindAI1MLP(nn.Module):
    """Feed-forward network for MindAI-1."""
    
    def __init__(self, config: MindAI1Config):
        super().__init__()
        self.config = config
        
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        
        self.dropout = nn.Dropout(config.hidden_dropout)
        
        # Activation function
        if config.activation_function == "gelu":
            self.activation = nn.GELU()
        elif config.activation_function == "relu":
            self.activation = nn.ReLU()
        elif config.activation_function == "swiglu":
            self.activation = nn.SiLU()  # SwiGLU uses SiLU activation
        else:
            raise ValueError(f"Unsupported activation function: {config.activation_function}")
    
    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.config.activation_function == "swiglu":
            # SwiGLU: gate * activation(up) * down
            gate = self.gate_proj(hidden_states)
            up = self.up_proj(hidden_states)
            hidden_states = self.down_proj(self.activation(gate) * up)
        else:
            # Standard FFN
            hidden_states = self.gate_proj(hidden_states)
            hidden_states = self.activation(hidden_states)
            hidden_states = self.down_proj(hidden_states)
        
        return self.dropout(hidden_states)


class MindAI1Layer(nn.Module):
    """Single transformer layer for MindAI-1."""
    
    def __init__(self, config: MindAI1Config):
        super().__init__()
        self.config = config
        
        self.attention = MindAI1Attention(config)
        self.mlp = MindAI1MLP(config)
        
        self.input_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        self.post_attention_layernorm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        # Self-attention with residual connection
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        attention_output, present_key_value = self.attention(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        
        hidden_states = residual + attention_output
        
        # Feed-forward with residual connection
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states = self.mlp(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states, present_key_value


@register_model(
    name="mindai-1",
    config=MindAI1Config(),
    description="Base MindAI transformer model with 7B parameters"
)
class MindAI1(BaseModel):
    """MindAI-1: Base transformer language model.
    
    This model implements a standard transformer architecture with:
    - Multi-head self-attention
    - Feed-forward networks
    - Layer normalization
    - Residual connections
    - Causal language modeling objective
    """
    
    def __init__(self, config: MindAI1Config):
        super().__init__(config)
        self.config = config
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # Position embeddings (if using absolute positioning)
        if config.use_absolute_position_embeddings:
            self.embed_positions = nn.Embedding(config.max_seq_length, config.hidden_size)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            MindAI1Layer(config) for _ in range(config.num_layers)
        ])
        
        # Final layer norm
        self.norm = nn.LayerNorm(config.hidden_size, eps=config.layer_norm_epsilon)
        
        # Language modeling head
        if config.tie_word_embeddings:
            self.lm_head = None  # Will use embed_tokens.weight
        else:
            self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Dropout
        self.dropout = nn.Dropout(config.hidden_dropout)
        
        # Initialize weights
        self.apply(self._init_weights)
    
    def _init_weights(self, module):
        """Initialize model weights."""
        if isinstance(module, nn.Linear):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)
        elif isinstance(module, nn.Embedding):
            torch.nn.init.normal_(module.weight, mean=0.0, std=self.config.initializer_range)
        elif isinstance(module, nn.LayerNorm):
            torch.nn.init.zeros_(module.bias)
            torch.nn.init.ones_(module.weight)
    
    def get_input_embeddings(self):
        return self.embed_tokens
    
    def set_input_embeddings(self, value):
        self.embed_tokens = value
    
    def get_output_embeddings(self):
        if self.config.tie_word_embeddings:
            return self.embed_tokens
        return self.lm_head
    
    def set_output_embeddings(self, new_embeddings):
        if self.config.tie_word_embeddings:
            self.embed_tokens = new_embeddings
        else:
            self.lm_head = new_embeddings
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        batch_size, seq_length = input_ids.size()
        
        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)
        
        # Position embeddings
        if self.config.use_absolute_position_embeddings:
            if past_key_values is not None:
                position_offset = past_key_values[0][0].size(-2)
            else:
                position_offset = 0
            
            position_ids = torch.arange(
                position_offset, seq_length + position_offset,
                dtype=torch.long, device=input_ids.device
            ).unsqueeze(0).expand(batch_size, -1)
            
            position_embeddings = self.embed_positions(position_ids)
            hidden_states = hidden_states + position_embeddings
        
        hidden_states = self.dropout(hidden_states)
        
        # Prepare attention mask
        if attention_mask is not None:
            attention_mask = attention_mask.view(batch_size, -1)
            attention_mask = attention_mask[:, None, None, :]
            attention_mask = attention_mask.to(dtype=hidden_states.dtype)
            attention_mask = (1.0 - attention_mask) * torch.finfo(hidden_states.dtype).min
        
        # Forward through transformer layers
        present_key_values = () if use_cache else None
        
        for i, layer in enumerate(self.layers):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            
            if self.config.gradient_checkpointing and self.training:
                hidden_states, present_key_value = torch.utils.checkpoint.checkpoint(
                    layer,
                    hidden_states,
                    attention_mask,
                    past_key_value,
                    use_cache,
                )
            else:
                hidden_states, present_key_value = layer(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                )
            
            if use_cache:
                present_key_values = present_key_values + (present_key_value,)
        
        # Final layer norm
        hidden_states = self.norm(hidden_states)
        
        # Language modeling head
        if self.config.tie_word_embeddings:
            logits = F.linear(hidden_states, self.embed_tokens.weight)
        else:
            logits = self.lm_head(hidden_states)
        
        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            # Shift labels for causal LM
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = CrossEntropyLoss()
            loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
        
        return {
            "logits": logits,
            "loss": loss,
            "past_key_values": present_key_values,
            "hidden_states": hidden_states,
        }
    
    @torch.no_grad()
    def generate(
        self,
        input_ids: torch.Tensor,
        max_length: int = 100,
        temperature: float = 1.0,
        top_p: float = 0.9,
        top_k: int = 50,
        do_sample: bool = True,
        pad_token_id: Optional[int] = None,
        eos_token_id: Optional[int] = None,
        **kwargs
    ) -> torch.Tensor:
        """Generate text using the model."""
        batch_size = input_ids.size(0)
        device = input_ids.device
        
        if pad_token_id is None:
            pad_token_id = self.config.pad_token_id
        if eos_token_id is None:
            eos_token_id = self.config.eos_token_id
        
        # Initialize generation
        generated = input_ids.clone()
        past_key_values = None
        finished = torch.zeros(batch_size, dtype=torch.bool, device=device)
        
        for _ in range(max_length):
            # Forward pass
            outputs = self.forward(
                input_ids=generated[:, -1:] if past_key_values is not None else generated,
                past_key_values=past_key_values,
                use_cache=True,
            )
            
            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]
            
            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature
            
            # Apply top-k filtering
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(logits, top_k)
                logits = torch.full_like(logits, float('-inf'))
                logits.scatter_(1, top_k_indices, top_k_logits)
            
            # Apply top-p filtering
            if top_p < 1.0:
                sorted_logits, sorted_indices = torch.sort(logits, descending=True)
                cumulative_probs = torch.cumsum(F.softmax(sorted_logits, dim=-1), dim=-1)
                
                # Remove tokens with cumulative probability above the threshold
                sorted_indices_to_remove = cumulative_probs > top_p
                sorted_indices_to_remove[..., 1:] = sorted_indices_to_remove[..., :-1].clone()
                sorted_indices_to_remove[..., 0] = 0
                
                indices_to_remove = sorted_indices_to_remove.scatter(1, sorted_indices, sorted_indices_to_remove)
                logits[indices_to_remove] = float('-inf')
            
            # Sample next token
            if do_sample:
                probs = F.softmax(logits, dim=-1)
                next_token = torch.multinomial(probs, num_samples=1)
            else:
                next_token = torch.argmax(logits, dim=-1, keepdim=True)
            
            # Update finished sequences
            if eos_token_id is not None:
                finished = finished | (next_token.squeeze(-1) == eos_token_id)
            
            # Append to generated sequence
            generated = torch.cat([generated, next_token], dim=-1)
            
            # Stop if all sequences are finished
            if finished.all():
                break
        
        return generated