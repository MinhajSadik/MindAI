"""MindAI-3: Advanced transformer language model implementation with Adaptive AI.

This module implements the most advanced MindAL-3 model with:
- Mixture of Experts (MoE) architecture
- Advanced attention mechanisms
- Constitutional AI support
- Multi-modal capabilities
- State-of-the-art optimization techniques
- Adaptive AI and Adaptive Machine Learning capabilities
"""

import math
import logging
from typing import Dict, Optional, Tuple, Union, List
from dataclasses import dataclass

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.nn import CrossEntropyLoss

from mindal.core.base import BaseModel
from mindal.core.config import ModelConfig
from mindal.core.registry import register_model
from mindal.models.mindai2 import RotaryPositionEmbedding, apply_rotary_pos_emb, RMSNorm
from mindal.models.adaptive_ai import AdaptiveConfig, AdaptiveAI

logger = logging.getLogger(__name__)


@dataclass
class MindAI3Config(ModelConfig):
    """Configuration for MindAI-3 model."""
    
    # Model identification
    name: str = "mindai-3"
    version: str = "3.0.0"
    architecture: str = "moe_transformer"
    
    # Model dimensions (70B parameter configuration)
    vocab_size: int = 50257
    max_seq_length: int = 8192
    hidden_size: int = 8192
    num_layers: int = 80
    num_attention_heads: int = 64
    num_key_value_heads: int = 8  # Grouped-query attention
    intermediate_size: int = 28672
    
    # Mixture of Experts configuration
    num_experts: int = 8
    num_experts_per_tok: int = 2
    expert_capacity: Optional[int] = None
    aux_loss_coef: float = 0.01
    
    # Enhanced attention configuration
    attention_dropout: float = 0.0
    hidden_dropout: float = 0.0
    layer_norm_epsilon: float = 1e-6
    
    # RoPE configuration
    use_rotary_position_embeddings: bool = True
    rope_theta: float = 500000.0
    rope_scaling: Optional[Dict[str, Union[str, float]]] = None
    
    # Activation and initialization
    activation_function: str = "swiglu"
    initializer_range: float = 0.02
    rms_norm_eps: float = 1e-6
    
    # Advanced features
    use_cache: bool = True
    gradient_checkpointing: bool = False
    tie_word_embeddings: bool = False
    
    # Enhanced capabilities
    use_grouped_query_attention: bool = True
    use_flash_attention: bool = True
    use_rms_norm: bool = True
    use_sliding_window_attention: bool = False
    sliding_window: int = 4096
    
    # Constitutional AI configuration
    constitutional_ai_enabled: bool = False
    value_head_dim: int = 1
    
    # Multi-modal configuration
    multimodal_enabled: bool = False
    vision_config: Optional[Dict] = None
    audio_config: Optional[Dict] = None
    
    # Adaptive AI configuration
    adaptive_ai_enabled: bool = True
    adaptive_config: Optional[AdaptiveConfig] = None


class MoEGate(nn.Module):
    """Gating mechanism for Mixture of Experts."""
    
    def __init__(self, config: MindAI3Config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        
        self.gate = nn.Linear(config.hidden_size, config.num_experts, bias=False)
        
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Forward pass of the gating mechanism.
        
        Returns:
            gate_logits: Raw gate logits
            indices: Selected expert indices
            load_balancing_loss: Load balancing auxiliary loss
        """
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states = hidden_states.view(-1, hidden_dim)
        
        # Compute gate logits
        gate_logits = self.gate(hidden_states)
        
        # Select top-k experts
        top_k_logits, top_k_indices = torch.topk(gate_logits, self.num_experts_per_tok, dim=-1)
        
        # Compute softmax over selected experts
        top_k_gates = F.softmax(top_k_logits, dim=-1)
        
        # Compute load balancing loss
        gates_mean = gate_logits.float().mean(dim=0)
        selection_mean = F.one_hot(top_k_indices, num_classes=self.num_experts).float().mean(dim=[0, 1])
        load_balancing_loss = (gates_mean * selection_mean).sum() * self.num_experts
        
        return top_k_gates, top_k_indices, load_balancing_loss


class MoEExpert(nn.Module):
    """Individual expert in the Mixture of Experts."""
    
    def __init__(self, config: MindAI3Config):
        super().__init__()
        self.gate_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.up_proj = nn.Linear(config.hidden_size, config.intermediate_size, bias=False)
        self.down_proj = nn.Linear(config.intermediate_size, config.hidden_size, bias=False)
        self.act_fn = nn.SiLU()
    
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))


class MoELayer(nn.Module):
    """Mixture of Experts layer."""
    
    def __init__(self, config: MindAI3Config):
        super().__init__()
        self.config = config
        self.num_experts = config.num_experts
        self.num_experts_per_tok = config.num_experts_per_tok
        
        self.gate = MoEGate(config)
        self.experts = nn.ModuleList([MoEExpert(config) for _ in range(config.num_experts)])
    
    def forward(self, hidden_states: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size, seq_len, hidden_dim = hidden_states.shape
        hidden_states_flat = hidden_states.view(-1, hidden_dim)
        
        # Get gating decisions
        gates, expert_indices, load_balancing_loss = self.gate(hidden_states)
        
        # Initialize output
        final_hidden_states = torch.zeros_like(hidden_states_flat)
        
        # Process each token
        for i in range(hidden_states_flat.shape[0]):
            token_hidden_state = hidden_states_flat[i:i+1]
            token_gates = gates[i]
            token_expert_indices = expert_indices[i]
            
            # Compute expert outputs
            token_output = torch.zeros_like(token_hidden_state)
            for j, expert_idx in enumerate(token_expert_indices):
                expert_output = self.experts[expert_idx](token_hidden_state)
                token_output += token_gates[j] * expert_output
            
            final_hidden_states[i] = token_output.squeeze(0)
        
        # Reshape back to original shape
        final_hidden_states = final_hidden_states.view(batch_size, seq_len, hidden_dim)
        
        return final_hidden_states, load_balancing_loss


class MindAI3Attention(nn.Module):
    """Advanced multi-head attention with sliding window support."""
    
    def __init__(self, config: MindAI3Config):
        super().__init__()
        self.config = config
        self.hidden_size = config.hidden_size
        self.num_heads = config.num_attention_heads
        self.num_key_value_heads = config.num_key_value_heads
        self.head_dim = self.hidden_size // self.num_heads
        self.num_key_value_groups = self.num_heads // self.num_key_value_heads
        self.sliding_window = config.sliding_window if config.use_sliding_window_attention else None
        
        if self.hidden_size % self.num_heads != 0:
            raise ValueError(
                f"Hidden size ({self.hidden_size}) must be divisible by "
                f"number of attention heads ({self.num_heads})"
            )
        
        self.scale = 1.0 / math.sqrt(self.head_dim)
        
        # Linear projections
        self.q_proj = nn.Linear(self.hidden_size, self.num_heads * self.head_dim, bias=False)
        self.k_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.v_proj = nn.Linear(self.hidden_size, self.num_key_value_heads * self.head_dim, bias=False)
        self.o_proj = nn.Linear(self.num_heads * self.head_dim, self.hidden_size, bias=False)
        
        # Rotary position embedding
        if config.use_rotary_position_embeddings:
            self.rotary_emb = RotaryPositionEmbedding(
                self.head_dim,
                max_seq_len=config.max_seq_length,
                base=config.rope_theta
            )
        
        # Dropout
        self.attention_dropout = nn.Dropout(config.attention_dropout)
    
    def _repeat_kv(self, hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
        """Repeat key/value heads for grouped-query attention."""
        batch, num_key_value_heads, slen, head_dim = hidden_states.shape
        if n_rep == 1:
            return hidden_states
        hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
    
    def _apply_sliding_window_mask(self, attention_scores: torch.Tensor) -> torch.Tensor:
        """Apply sliding window attention mask."""
        if self.sliding_window is None:
            return attention_scores
        
        seq_len = attention_scores.size(-1)
        mask = torch.triu(torch.ones(seq_len, seq_len), diagonal=1)
        mask = mask + torch.tril(torch.ones(seq_len, seq_len), diagonal=-self.sliding_window)
        mask = mask.bool().to(attention_scores.device)
        
        attention_scores = attention_scores.masked_fill(mask, float('-inf'))
        return attention_scores
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]]]:
        batch_size, seq_length, _ = hidden_states.size()
        
        # Compute Q, K, V
        query_states = self.q_proj(hidden_states)
        key_states = self.k_proj(hidden_states)
        value_states = self.v_proj(hidden_states)
        
        # Reshape for multi-head attention
        query_states = query_states.view(batch_size, seq_length, self.num_heads, self.head_dim).transpose(1, 2)
        key_states = key_states.view(batch_size, seq_length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        value_states = value_states.view(batch_size, seq_length, self.num_key_value_heads, self.head_dim).transpose(1, 2)
        
        # Apply rotary position embedding
        if self.config.use_rotary_position_embeddings:
            kv_seq_len = key_states.shape[-2]
            if past_key_value is not None:
                kv_seq_len += past_key_value[0].shape[-2]
            
            cos, sin = self.rotary_emb(value_states, seq_len=kv_seq_len)
            query_states, key_states = apply_rotary_pos_emb(query_states, key_states, cos, sin)
        
        # Handle past key-value cache
        if past_key_value is not None:
            key_states = torch.cat([past_key_value[0], key_states], dim=2)
            value_states = torch.cat([past_key_value[1], value_states], dim=2)
        
        present_key_value = (key_states, value_states) if use_cache else None
        
        # Repeat k/v heads for grouped-query attention
        key_states = self._repeat_kv(key_states, self.num_key_value_groups)
        value_states = self._repeat_kv(value_states, self.num_key_value_groups)
        
        # Compute attention scores
        attn_weights = torch.matmul(query_states, key_states.transpose(2, 3)) * self.scale
        
        # Apply sliding window mask if enabled
        if self.config.use_sliding_window_attention:
            attn_weights = self._apply_sliding_window_mask(attn_weights)
        
        # Apply attention mask
        if attention_mask is not None:
            attn_weights = attn_weights + attention_mask
        
        # Compute attention probabilities
        attn_weights = F.softmax(attn_weights, dim=-1, dtype=torch.float32).to(query_states.dtype)
        attn_weights = self.attention_dropout(attn_weights)
        
        # Apply attention to values
        attn_output = torch.matmul(attn_weights, value_states)
        
        # Reshape and project output
        attn_output = attn_output.transpose(1, 2).contiguous()
        attn_output = attn_output.reshape(batch_size, seq_length, self.hidden_size)
        attn_output = self.o_proj(attn_output)
        
        return attn_output, present_key_value


class MindAI3Layer(nn.Module):
    """Advanced transformer layer for MindAI-3 with MoE."""
    
    def __init__(self, config: MindAI3Config):
        super().__init__()
        self.config = config
        
        self.self_attn = MindAI3Attention(config)
        self.moe = MoELayer(config)
        
        self.input_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        self.post_attention_layernorm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_value: Optional[Tuple[torch.Tensor, torch.Tensor]] = None,
        use_cache: bool = False,
    ) -> Tuple[torch.Tensor, Optional[Tuple[torch.Tensor, torch.Tensor]], torch.Tensor]:
        # Self-attention with residual connection
        residual = hidden_states
        hidden_states = self.input_layernorm(hidden_states)
        
        hidden_states, present_key_value = self.self_attn(
            hidden_states=hidden_states,
            attention_mask=attention_mask,
            past_key_value=past_key_value,
            use_cache=use_cache,
        )
        
        hidden_states = residual + hidden_states
        
        # MoE with residual connection
        residual = hidden_states
        hidden_states = self.post_attention_layernorm(hidden_states)
        hidden_states, aux_loss = self.moe(hidden_states)
        hidden_states = residual + hidden_states
        
        return hidden_states, present_key_value, aux_loss


@register_model(
    name="mindai-3",
    config=MindAI3Config(),
    description="Advanced MindAI transformer model with 70B parameters, MoE, and Constitutional AI"
)
class MindAI3(BaseModel):
    """MindAI-3: Advanced transformer language model.
    
    This model implements state-of-the-art transformer architecture with:
    - Mixture of Experts (MoE) for efficient scaling
    - Advanced attention mechanisms with sliding window
    - Constitutional AI support
    - Multi-modal capabilities foundation
    - Grouped-Query Attention for efficiency
    """
    
    def __init__(self, config: MindAI3Config):
        super().__init__(config)
        self.config = config
        
        # Token embeddings
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        
        # Transformer layers
        self.layers = nn.ModuleList([
            MindAI3Layer(config) for _ in range(config.num_layers)
        ])
        
        # Final layer norm
        self.norm = RMSNorm(config.hidden_size, eps=config.rms_norm_eps)
        
        # Language modeling head
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        
        # Value head for Constitutional AI
        if config.constitutional_ai_enabled:
            self.value_head = nn.Linear(config.hidden_size, config.value_head_dim, bias=False)
        
        # Initialize Adaptive AI system
        if config.adaptive_ai_enabled:
            if config.adaptive_config is None:
                config.adaptive_config = AdaptiveConfig()
            self.adaptive_ai = AdaptiveAI(config.adaptive_config, self)
            logger.info("Adaptive AI system initialized for MindAL-3")
        else:
            self.adaptive_ai = None
        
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
    
    def get_input_embeddings(self):
        return self.embed_tokens
    
    def set_input_embeddings(self, value):
        self.embed_tokens = value
    
    def get_output_embeddings(self):
        return self.lm_head
    
    def set_output_embeddings(self, new_embeddings):
        self.lm_head = new_embeddings
    
    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: Optional[torch.Tensor] = None,
        past_key_values: Optional[Tuple[Tuple[torch.Tensor, torch.Tensor], ...]] = None,
        labels: Optional[torch.Tensor] = None,
        use_cache: bool = False,
        return_values: bool = False,
        **kwargs
    ) -> Dict[str, torch.Tensor]:
        batch_size, seq_length = input_ids.size()
        
        # Token embeddings
        hidden_states = self.embed_tokens(input_ids)
        
        # Prepare attention mask
        if attention_mask is not None:
            attention_mask = self._prepare_decoder_attention_mask(
                attention_mask, (batch_size, seq_length), hidden_states, past_key_values
            )
        
        # Forward through transformer layers
        present_key_values = () if use_cache else None
        total_aux_loss = 0.0
        
        for i, layer in enumerate(self.layers):
            past_key_value = past_key_values[i] if past_key_values is not None else None
            
            if self.config.gradient_checkpointing and self.training:
                def create_custom_forward(module):
                    def custom_forward(*inputs):
                        return module(*inputs)
                    return custom_forward
                
                layer_outputs = torch.utils.checkpoint.checkpoint(
                    create_custom_forward(layer),
                    hidden_states,
                    attention_mask,
                    past_key_value,
                    use_cache,
                )
            else:
                layer_outputs = layer(
                    hidden_states=hidden_states,
                    attention_mask=attention_mask,
                    past_key_value=past_key_value,
                    use_cache=use_cache,
                )
            
            hidden_states = layer_outputs[0]
            
            if use_cache:
                present_key_values = present_key_values + (layer_outputs[1],)
            
            # Accumulate auxiliary loss from MoE
            if len(layer_outputs) > 2:
                total_aux_loss += layer_outputs[2]
        
        # Final layer norm
        hidden_states = self.norm(hidden_states)
        
        # Language modeling head
        logits = self.lm_head(hidden_states)
        
        # Value head for Constitutional AI
        values = None
        if return_values and self.config.constitutional_ai_enabled:
            values = self.value_head(hidden_states)
        
        # Compute loss if labels are provided
        loss = None
        if labels is not None:
            # Shift labels for causal LM
            shift_logits = logits[..., :-1, :].contiguous()
            shift_labels = labels[..., 1:].contiguous()
            
            loss_fct = CrossEntropyLoss()
            lm_loss = loss_fct(
                shift_logits.view(-1, shift_logits.size(-1)),
                shift_labels.view(-1)
            )
            
            # Add auxiliary loss from MoE
            aux_loss = total_aux_loss * self.config.aux_loss_coef
            loss = lm_loss + aux_loss
        
        outputs = {
            "logits": logits,
            "loss": loss,
            "past_key_values": present_key_values,
            "hidden_states": hidden_states,
            "aux_loss": total_aux_loss,
        }
        
        if values is not None:
            outputs["values"] = values
        
        # Apply adaptive AI if enabled
        if self.adaptive_ai is not None and self.training:
            # Get performance metrics for adaptation
            performance_metrics = {
                "loss": loss.item() if loss is not None else float('inf'),
                "aux_loss": total_aux_loss.item() if total_aux_loss is not None else 0.0
            }
            
            # Get available memory for context
            if torch.cuda.is_available():
                available_memory = torch.cuda.memory_reserved() / torch.cuda.max_memory_reserved()
            else:
                available_memory = 1.0
            
            context = {"available_memory": available_memory}
            
            # Perform adaptation
            adaptation_result = self.adaptive_ai.adapt(performance_metrics, context)
            
            if adaptation_result["adapted"]:
                logger.info(f"Adaptive AI performed adaptations: {adaptation_result['adaptations']}")
                outputs["adaptation_result"] = adaptation_result
        
        return outputs
    
    def _prepare_decoder_attention_mask(self, attention_mask, input_shape, inputs_embeds, past_key_values_length):
        """Prepare causal attention mask with sliding window support."""
        batch_size, seq_length = input_shape
        
        # Create causal mask
        mask = torch.full((seq_length, seq_length), torch.finfo(inputs_embeds.dtype).min, device=inputs_embeds.device)
        mask_cond = torch.arange(mask.size(-1), device=inputs_embeds.device)
        mask.masked_fill_(mask_cond < (mask_cond + 1).view(mask.size(-1), 1), 0)
        
        # Apply sliding window if enabled
        if self.config.use_sliding_window_attention and self.config.sliding_window is not None:
            sliding_window_mask = torch.tril(torch.ones_like(mask), diagonal=-self.config.sliding_window)
            mask = mask + sliding_window_mask * torch.finfo(inputs_embeds.dtype).min
        
        mask = mask.to(inputs_embeds.dtype)
        
        if past_key_values_length > 0:
            mask = torch.cat([torch.zeros(seq_length, past_key_values_length, dtype=inputs_embeds.dtype, device=inputs_embeds.device), mask], dim=-1)
        
        # Combine with attention mask
        if attention_mask is not None:
            expanded_mask = attention_mask[:, None, None, :].expand(batch_size, 1, seq_length, seq_length + past_key_values_length).to(inputs_embeds.dtype)
            mask = mask[None, None, :, :] + expanded_mask
        
        return mask[None, None, :, :]
    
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
        repetition_penalty: float = 1.0,
        **kwargs
    ) -> torch.Tensor:
        """Generate text using the model with advanced sampling techniques."""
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
        
        for step in range(max_length):
            # Forward pass
            outputs = self.forward(
                input_ids=generated[:, -1:] if past_key_values is not None else generated,
                past_key_values=past_key_values,
                use_cache=True,
            )
            
            logits = outputs["logits"][:, -1, :]
            past_key_values = outputs["past_key_values"]
            
            # Apply repetition penalty
            if repetition_penalty != 1.0:
                for i in range(batch_size):
                    for token_id in set(generated[i].tolist()):
                        if logits[i, token_id] < 0:
                            logits[i, token_id] *= repetition_penalty
                        else:
                            logits[i, token_id] /= repetition_penalty
            
            # Apply temperature
            if temperature != 1.0:
                logits = logits / temperature
            
            # Apply top-k filtering
            if top_k > 0:
                top_k_logits, top_k_indices = torch.topk(logits, min(top_k, logits.size(-1)))
                logits = torch.full_like(logits, float('-inf'))
                logits.scatter_(1, top_k_indices, top_k_logits)
            
            # Apply top-p filtering (nucleus sampling)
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
    
    def get_adaptation_summary(self) -> Dict[str, Any]:
        """Get summary of adaptive AI adaptations."""
        if self.adaptive_ai is None:
            return {"adaptive_ai_enabled": False}
        
        return {
            "adaptive_ai_enabled": True,
            **self.adaptive_ai.get_adaptation_summary()
        }
    
    def save_adaptation_state(self, filepath: str):
        """Save adaptive AI state to file."""
        if self.adaptive_ai is not None:
            self.adaptive_ai.save_adaptation_state(filepath)
    
    def load_adaptation_state(self, filepath: str):
        """Load adaptive AI state from file."""
        if self.adaptive_ai is not None:
            self.adaptive_ai.load_adaptation_state(filepath)
    
    def enable_adaptive_inference(self, enable: bool = True):
        """Enable or disable adaptive inference."""
        if self.adaptive_ai is not None:
            self.adaptive_ai.config.enable_dynamic_inference = enable
            logger.info(f"Adaptive inference {'enabled' if enable else 'disabled'}")
    
    def get_adaptive_config(self) -> Optional[AdaptiveConfig]:
        """Get the current adaptive AI configuration."""
        return self.adaptive_ai.config if self.adaptive_ai is not None else None
    
    def update_adaptive_config(self, config: AdaptiveConfig):
        """Update the adaptive AI configuration."""
        if self.adaptive_ai is not None:
            self.adaptive_ai.config = config
            logger.info("Adaptive AI configuration updated")