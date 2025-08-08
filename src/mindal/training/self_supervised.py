"""Self-Supervised Learning with Advanced Contrastive Objectives for MindAL.

This module implements state-of-the-art self-supervised learning capabilities with
contrastive objectives, masked language modeling, and advanced pre-training strategies
for 2025-2030 AI systems.

Key Features:
- Multi-modal contrastive learning
- Advanced masked language modeling
- Self-supervised vision-language pre-training
- Contrastive objectives with hard negative mining
- Adaptive pre-training strategies
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from typing import Dict, List, Optional, Tuple, Any
from dataclasses import dataclass
import numpy as np
from collections import defaultdict
import copy

from mindal.core.config import ModelConfig
from mindal.training.trainer import BaseTrainer


@dataclass
class SelfSupervisedConfig:
    """Configuration for Self-Supervised Learning."""
    
    # Contrastive learning parameters
    temperature: float = 0.07
    queue_size: int = 65536
    momentum: float = 0.999
    embedding_dim: int = 128
    
    # Masked language modeling
    mlm_probability: float = 0.15
    max_predictions_per_seq: int = 20
    
    # Multi-modal contrastive
    multimodal_enabled: bool = True
    vision_language_contrastive: bool = True
    
    # Hard negative mining
    hard_negative_mining: bool = True
    negative_queue_size: int = 1024
    
    # Adaptive strategies
    adaptive_masking: bool = True
    curriculum_learning: bool = True


class ContrastiveLearning(nn.Module):
    """Advanced contrastive learning module."""
    
    def __init__(self, config: SelfSupervisedConfig):
        super().__init__()
        self.config = config
        
        # Projection heads
        self.text_projection = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, config.embedding_dim)
        )
        
        self.vision_projection = nn.Sequential(
            nn.Linear(768, 512),
            nn.ReLU(),
            nn.Linear(512, config.embedding_dim)
        )
        
        # Momentum encoders
        self.text_momentum_encoder = copy.deepcopy(self.text_projection)
        self.vision_momentum_encoder = copy.deepcopy(self.vision_projection)
        
        # Queues for contrastive learning
        self.text_queue = nn.Parameter(torch.randn(config.embedding_dim, config.queue_size))
        self.vision_queue = nn.Parameter(torch.randn(config.embedding_dim, config.queue_size))
        self.queue_ptr = 0
        
        # Hard negative queue
        if config.hard_negative_mining:
            self.hard_negative_queue = nn.Parameter(
                torch.randn(config.embedding_dim, config.negative_queue_size)
            )
    
    def forward(
        self,
        text_features: torch.Tensor,
        vision_features: torch.Tensor,
        text_augmented: torch.Tensor,
        vision_augmented: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for contrastive learning."""
        
        batch_size = text_features.size(0)
        
        # Project features
        text_proj = F.normalize(self.text_projection(text_features), dim=-1)
        vision_proj = F.normalize(self.vision_projection(vision_features), dim=-1)
        
        text_aug_proj = F.normalize(self.text_projection(text_augmented), dim=-1)
        vision_aug_proj = F.normalize(self.vision_projection(vision_augmented), dim=-1)
        
        # Momentum projections
        with torch.no_grad():
            text_momentum = F.normalize(self.text_momentum_encoder(text_features), dim=-1)
            vision_momentum = F.normalize(self.vision_momentum_encoder(vision_features), dim=-1)
        
        # Compute contrastive loss
        loss_t2v = self._contrastive_loss(text_proj, vision_momentum, self.vision_queue)
        loss_v2t = self._contrastive_loss(vision_proj, text_momentum, self.text_queue)
        
        # Cross-modal contrastive loss
        if self.config.multimodal_enabled:
            loss_t2v_aug = self._contrastive_loss(text_aug_proj, vision_momentum, self.vision_queue)
            loss_v2t_aug = self._contrastive_loss(vision_aug_proj, text_momentum, self.text_queue)
        else:
            loss_t2v_aug = loss_v2t_aug = 0.0
        
        # Update queues
        self._update_queue(text_momentum, vision_momentum, batch_size)
        
        # Hard negative mining
        if self.config.hard_negative_mining:
            hard_negative_loss = self._hard_negative_loss(text_proj, vision_proj)
        else:
            hard_negative_loss = 0.0
        
        total_loss = loss_t2v + loss_v2t + loss_t2v_aug + loss_v2t_aug + hard_negative_loss
        
        return {
            "contrastive_loss": total_loss,
            "t2v_loss": loss_t2v,
            "v2t_loss": loss_v2t,
            "hard_negative_loss": hard_negative_loss
        }
    
    def _contrastive_loss(
        self, 
        query: torch.Tensor, 
        key: torch.Tensor, 
        queue: torch.Tensor
    ) -> torch.Tensor:
        """Compute contrastive loss."""
        
        batch_size = query.size(0)
        
        # Positive pairs
        pos_sim = torch.sum(query * key, dim=1) / self.config.temperature
        
        # Negative pairs from queue
        neg_sim = torch.mm(query, queue.clone().detach()) / self.config.temperature
        
        # Logits
        logits = torch.cat([pos_sim.unsqueeze(1), neg_sim], dim=1)
        
        # Labels (first column is positive)
        labels = torch.zeros(batch_size, dtype=torch.long, device=query.device)
        
        return F.cross_entropy(logits, labels)
    
    def _hard_negative_loss(self, text_proj: torch.Tensor, vision_proj: torch.Tensor) -> torch.Tensor:
        """Compute hard negative mining loss."""
        
        # Find hard negatives from queue
        with torch.no_grad():
            text_queue_sim = torch.mm(text_proj, self.hard_negative_queue.clone().detach())
            vision_queue_sim = torch.mm(vision_proj, self.hard_negative_queue.clone().detach())
            
            # Select hardest negatives
            hard_neg_indices = torch.topk(text_queue_sim, k=10, dim=1)[1]
        
        # Compute loss with hard negatives
        hard_neg_sim = torch.gather(text_queue_sim, 1, hard_neg_indices)
        hard_neg_loss = -torch.log(1 - torch.sigmoid(hard_neg_sim)).mean()
        
        return hard_neg_loss
    
    def _update_queue(self, text_momentum: torch.Tensor, vision_momentum: torch.Tensor, batch_size: int):
        """Update momentum queues."""
        
        ptr = int(self.queue_ptr)
        
        # Update text queue
        if ptr + batch_size <= self.config.queue_size:
            self.text_queue[:, ptr:ptr + batch_size] = text_momentum.T
        else:
            self.text_queue[:, ptr:] = text_momentum.T[:self.config.queue_size - ptr]
            self.text_queue[:, :batch_size - (self.config.queue_size - ptr)] = text_momentum.T[self.config.queue_size - ptr:]
        
        # Update vision queue
        if ptr + batch_size <= self.config.queue_size:
            self.vision_queue[:, ptr:ptr + batch_size] = vision_momentum.T
        else:
            self.vision_queue[:, ptr:] = vision_momentum.T[:self.config.queue_size - ptr]
            self.vision_queue[:, :batch_size - (self.config.queue_size - ptr)] = vision_momentum.T[self.config.queue_size - ptr:]
        
        # Update pointer
        self.queue_ptr = (ptr + batch_size) % self.config.queue_size
    
    def update_momentum_encoders(self):
        """Update momentum encoders."""
        
        for param_q, param_k in zip(self.text_projection.parameters(), self.text_momentum_encoder.parameters()):
            param_k.data = param_k.data * self.config.momentum + param_q.data * (1 - self.config.momentum)
        
        for param_q, param_k in zip(self.vision_projection.parameters(), self.vision_momentum_encoder.parameters()):
            param_k.data = param_k.data * self.config.momentum + param_q.data * (1 - self.config.momentum)


class MaskedLanguageModeling(nn.Module):
    """Advanced masked language modeling."""
    
    def __init__(self, config: SelfSupervisedConfig):
        super().__init__()
        self.config = config
        
        # MLM head
        self.mlm_head = nn.Linear(768, 30522)  # BERT vocab size
        
        # Adaptive masking
        if config.adaptive_masking:
            self.masking_strategy = AdaptiveMasking()
    
    def forward(
        self,
        hidden_states: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor
    ) -> Dict[str, torch.Tensor]:
        """Forward pass for masked language modeling."""
        
        batch_size, seq_len = input_ids.shape
        
        # Create masked inputs
        if self.config.adaptive_masking:
            masked_input_ids, masked_positions, masked_labels = self.masking_strategy(
                input_ids, attention_mask
            )
        else:
            masked_input_ids, masked_positions, masked_labels = self._random_masking(
                input_ids, attention_mask
            )
        
        # Get predictions for masked positions
        masked_hidden_states = hidden_states[masked_positions]
        mlm_logits = self.mlm_head(masked_hidden_states)
        
        # Compute MLM loss
        mlm_loss = F.cross_entropy(mlm_logits, masked_labels)
        
        return {
            "mlm_loss": mlm_loss,
            "masked_input_ids": masked_input_ids,
            "masked_positions": masked_positions,
            "masked_labels": masked_labels,
            "mlm_logits": mlm_logits
        }
    
    def _random_masking(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Random masking strategy."""
        
        batch_size, seq_len = input_ids.shape
        masked_input_ids = input_ids.clone()
        
        # Create mask positions
        mask_positions = []
        mask_labels = []
        
        for i in range(batch_size):
            # Get valid positions (not padding)
            valid_positions = torch.where(attention_mask[i] == 1)[0]
            
            # Randomly select positions to mask
            num_masks = min(
                int(seq_len * self.config.mlm_probability),
                self.config.max_predictions_per_seq,
                len(valid_positions)
            )
            
            if num_masks > 0:
                mask_indices = torch.randperm(len(valid_positions))[:num_masks]
                positions_to_mask = valid_positions[mask_indices]
                
                for pos in positions_to_mask:
                    mask_positions.append(i * seq_len + pos.item())
                    mask_labels.append(input_ids[i, pos].item())
                    masked_input_ids[i, pos] = 103  # [MASK] token
        
        mask_positions = torch.tensor(mask_positions, dtype=torch.long)
        mask_labels = torch.tensor(mask_labels, dtype=torch.long)
        
        return masked_input_ids, mask_positions, mask_labels


class AdaptiveMasking(nn.Module):
    """Adaptive masking strategy based on token importance."""
    
    def __init__(self):
        super().__init__()
        self.token_importance = defaultdict(float)
        self.importance_decay = 0.99
    
    def forward(
        self, 
        input_ids: torch.Tensor, 
        attention_mask: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Apply adaptive masking based on token importance."""
        
        batch_size, seq_len = input_ids.shape
        masked_input_ids = input_ids.clone()
        
        # Calculate token importance scores
        importance_scores = self._calculate_importance(input_ids, attention_mask)
        
        # Create mask positions based on importance
        mask_positions = []
        mask_labels = []
        
        for i in range(batch_size):
            valid_positions = torch.where(attention_mask[i] == 1)[0]
            valid_importance = importance_scores[i, valid_positions]
            
            # Select positions with higher importance for masking
            num_masks = min(
                int(seq_len * 0.15),
                20,
                len(valid_positions)
            )
            
            if num_masks > 0:
                # Sort by importance and select top positions
                _, top_indices = torch.topk(valid_importance, num_masks)
                positions_to_mask = valid_positions[top_indices]
                
                for pos in positions_to_mask:
                    mask_positions.append(i * seq_len + pos.item())
                    mask_labels.append(input_ids[i, pos].item())
                    masked_input_ids[i, pos] = 103
                    
                    # Update token importance
                    token_id = input_ids[i, pos].item()
                    self.token_importance[token_id] = (
                        self.token_importance[token_id] * self.importance_decay + 
                        valid_importance[top_indices[positions_to_mask == pos]].item()
                    )
        
        mask_positions = torch.tensor(mask_positions, dtype=torch.long)
        mask_labels = torch.tensor(mask_labels, dtype=torch.long)
        
        return masked_input_ids, mask_positions, mask_labels
    
    def _calculate_importance(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Calculate importance scores for tokens."""
        
        batch_size, seq_len = input_ids.shape
        importance_scores = torch.zeros_like(input_ids, dtype=torch.float)
        
        for i in range(batch_size):
            for j in range(seq_len):
                if attention_mask[i, j] == 1:
                    token_id = input_ids[i, j].item()
                    importance_scores[i, j] = self.token_importance.get(token_id, 1.0)
        
        return importance_scores


class SelfSupervisedTrainer(BaseTrainer):
    """Self-supervised learning trainer."""
    
    def __init__(self, config: SelfSupervisedConfig, model: nn.Module):
        super().__init__()
        self.config = config
        self.model = model
        
        # Self-supervised components
        self.contrastive_learning = ContrastiveLearning(config)
        self.masked_language_modeling = MaskedLanguageModeling(config)
        
        # Curriculum learning
        if config.curriculum_learning:
            self.curriculum_scheduler = CurriculumScheduler()
    
    def train_step(
        self, 
        batch: Dict[str, torch.Tensor]
    ) -> Dict[str, torch.Tensor]:
        """Single training step with self-supervised objectives."""
        
        # Forward pass through model
        outputs = self.model(**batch)
        hidden_states = outputs["hidden_states"]
        
        # Contrastive learning loss
        if self.config.multimodal_enabled and "vision_features" in batch:
            contrastive_loss = self.contrastive_learning(
                batch["text_features"],
                batch["vision_features"],
                batch.get("text_augmented", batch["text_features"]),
                batch.get("vision_augmented", batch["vision_features"])
            )
        else:
            contrastive_loss = {"contrastive_loss": torch.tensor(0.0)}
        
        # Masked language modeling loss
        mlm_loss = self.masked_language_modeling(
            hidden_states,
            batch["input_ids"],
            batch["attention_mask"]
        )
        
        # Total loss
        total_loss = (
            contrastive_loss["contrastive_loss"] + 
            mlm_loss["mlm_loss"]
        )
        
        # Update momentum encoders
        self.contrastive_learning.update_momentum_encoders()
        
        return {
            "total_loss": total_loss,
            "contrastive_loss": contrastive_loss["contrastive_loss"],
            "mlm_loss": mlm_loss["mlm_loss"],
            **contrastive_loss,
            **mlm_loss
        }
    
    def train_epoch(self) -> Dict[str, float]:
        """Train for one epoch."""
        
        self.model.train()
        epoch_metrics = defaultdict(float)
        num_batches = 0
        
        for batch in self.train_dataloader:
            # Apply curriculum learning if enabled
            if self.config.curriculum_learning:
                batch = self.curriculum_scheduler.apply_curriculum(batch, self.current_epoch)
            
            # Training step
            step_metrics = self.train_step(batch)
            
            # Backward pass
            step_metrics["total_loss"].backward()
            self.optimizer.step()
            self.optimizer.zero_grad()
            
            # Accumulate metrics
            for key, value in step_metrics.items():
                if isinstance(value, torch.Tensor):
                    epoch_metrics[key] += value.item()
                else:
                    epoch_metrics[key] += value
            
            num_batches += 1
        
        # Average metrics
        for key in epoch_metrics:
            epoch_metrics[key] /= num_batches
        
        return dict(epoch_metrics)


class CurriculumScheduler:
    """Curriculum learning scheduler."""
    
    def __init__(self):
        self.difficulty_levels = {
            "easy": {"mlm_probability": 0.1, "max_seq_length": 128},
            "medium": {"mlm_probability": 0.15, "max_seq_length": 256},
            "hard": {"mlm_probability": 0.2, "max_seq_length": 512}
        }
    
    def apply_curriculum(self, batch: Dict[str, torch.Tensor], epoch: int) -> Dict[str, torch.Tensor]:
        """Apply curriculum learning to batch."""
        
        # Determine difficulty based on epoch
        if epoch < 10:
            difficulty = "easy"
        elif epoch < 30:
            difficulty = "medium"
        else:
            difficulty = "hard"
        
        # Apply difficulty settings
        settings = self.difficulty_levels[difficulty]
        
        # Truncate sequences if needed
        max_length = settings["max_seq_length"]
        if batch["input_ids"].size(1) > max_length:
            batch["input_ids"] = batch["input_ids"][:, :max_length]
            batch["attention_mask"] = batch["attention_mask"][:, :max_length]
        
        return batch
