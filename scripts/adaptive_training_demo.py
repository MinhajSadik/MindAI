#!/usr/bin/env python3
"""
Adaptive AI Training Demo for MindAL-3

This script demonstrates the adaptive AI and adaptive machine learning capabilities
of MindAL-3, including:
- Dynamic architecture adaptation
- Self-optimizing training processes
- Adaptive inference strategies
- Self-monitoring and auto-recovery
"""

import os
import sys
import logging
import torch
import numpy as np
from pathlib import Path
from typing import Dict, Any

# Add the src directory to the path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from mindal.models.mindal3 import MindAI3, MindAI3Config
from mindal.models.adaptive_ai import AdaptiveConfig
from mindal.data.auto_processor import AutoDataProcessor
from mindal.core.config import DataConfig

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)


def create_adaptive_config() -> AdaptiveConfig:
    """Create a comprehensive adaptive AI configuration."""
    return AdaptiveConfig(
        # Enable all adaptive features
        enable_dynamic_architecture=True,
        enable_expert_adaptation=True,
        enable_layer_adaptation=True,
        adaptation_threshold=0.05,  # Lower threshold for more frequent adaptations
        max_adaptation_steps=20,
        
        # Adaptive training
        enable_adaptive_learning_rate=True,
        enable_adaptive_batch_size=True,
        enable_adaptive_optimization=True,
        performance_window=50,
        improvement_threshold=0.005,
        
        # Adaptive inference
        enable_dynamic_inference=True,
        enable_early_exit=True,
        enable_confidence_thresholding=True,
        confidence_threshold=0.75,
        
        # Self-monitoring
        enable_self_monitoring=True,
        enable_anomaly_detection=True,
        enable_auto_recovery=True,
        monitoring_interval=25,
        
        # Memory and performance optimization
        enable_memory_optimization=True,
        enable_computation_optimization=True,
        max_memory_usage=0.85,
        
        # Data adaptation
        enable_data_adaptation=True,
        enable_feature_adaptation=True,
        adaptation_frequency=500
    )


def create_model_config() -> MindAI3Config:
    """Create MindAL-3 configuration with adaptive AI enabled."""
    return MindAI3Config(
        # Model parameters
        vocab_size=32000,
        hidden_size=4096,
        num_layers=32,
        num_attention_heads=32,
        num_key_value_heads=8,
        intermediate_size=11008,
        max_seq_length=2048,
        
        # MoE configuration
        num_experts=8,
        num_experts_per_tok=2,
        aux_loss_coef=0.01,
        
        # Adaptive AI configuration
        adaptive_ai_enabled=True,
        adaptive_config=create_adaptive_config()
    )


def create_synthetic_dataset(num_samples: int = 1000, seq_length: int = 512) -> Dict[str, torch.Tensor]:
    """Create a synthetic dataset for demonstration."""
    logger.info(f"Creating synthetic dataset with {num_samples} samples")
    
    # Generate random token sequences
    vocab_size = 32000
    input_ids = torch.randint(0, vocab_size, (num_samples, seq_length))
    
    # Create attention masks
    attention_mask = torch.ones_like(input_ids)
    
    # Create labels (shifted input_ids for causal LM)
    labels = input_ids.clone()
    labels[:, :-1] = input_ids[:, 1:]
    labels[:, -1] = -100  # Ignore index
    
    return {
        "input_ids": input_ids,
        "attention_mask": attention_mask,
        "labels": labels
    }


def train_with_adaptive_ai(model: MindAI3, dataset: Dict[str, torch.Tensor], 
                          num_epochs: int = 3, batch_size: int = 4):
    """Train the model with adaptive AI capabilities."""
    logger.info("Starting adaptive AI training...")
    
    # Setup optimizer
    optimizer = torch.optim.AdamW(model.parameters(), lr=2e-4, weight_decay=0.01)
    
    # Setup adaptive training if available
    if model.adaptive_ai is not None:
        model.adaptive_ai.training.setup_adaptive_optimizer(2e-4, batch_size)
        logger.info("Adaptive training system initialized")
    
    num_samples = dataset["input_ids"].shape[0]
    num_batches = num_samples // batch_size
    
    for epoch in range(num_epochs):
        logger.info(f"Starting epoch {epoch + 1}/{num_epochs}")
        
        epoch_loss = 0.0
        adaptation_count = 0
        
        for batch_idx in range(0, num_samples, batch_size):
            # Get batch
            batch_end = min(batch_idx + batch_size, num_samples)
            batch_input_ids = dataset["input_ids"][batch_idx:batch_end]
            batch_attention_mask = dataset["attention_mask"][batch_idx:batch_end]
            batch_labels = dataset["labels"][batch_idx:batch_end]
            
            # Forward pass
            optimizer.zero_grad()
            outputs = model(
                input_ids=batch_input_ids,
                attention_mask=batch_attention_mask,
                labels=batch_labels
            )
            
            loss = outputs["loss"]
            epoch_loss += loss.item()
            
            # Check for adaptations
            if "adaptation_result" in outputs:
                adaptation_count += 1
                logger.info(f"Adaptation {adaptation_count}: {outputs['adaptation_result']['adaptations']}")
            
            # Backward pass
            loss.backward()
            optimizer.step()
            
            # Log progress
            if batch_idx % 100 == 0:
                logger.info(f"Batch {batch_idx}/{num_samples}, Loss: {loss.item():.4f}")
        
        avg_loss = epoch_loss / num_batches
        logger.info(f"Epoch {epoch + 1} completed. Average loss: {avg_loss:.4f}")
        logger.info(f"Total adaptations in epoch: {adaptation_count}")
        
        # Get adaptation summary
        if model.adaptive_ai is not None:
            summary = model.get_adaptation_summary()
            logger.info(f"Adaptation summary: {summary}")


def demonstrate_adaptive_inference(model: MindAI3, test_input: torch.Tensor):
    """Demonstrate adaptive inference capabilities."""
    logger.info("Demonstrating adaptive inference...")
    
    if model.adaptive_ai is None:
        logger.warning("Adaptive AI not enabled for inference")
        return
    
    # Enable adaptive inference
    model.enable_adaptive_inference(True)
    
    # Perform inference with adaptive features
    with torch.no_grad():
        outputs = model.adaptive_ai.inference.adaptive_forward(
            input_ids=test_input,
            attention_mask=torch.ones_like(test_input)
        )
    
    # Get inference statistics
    stats = model.adaptive_ai.inference.get_inference_stats()
    logger.info(f"Inference statistics: {stats}")
    
    return outputs


def save_and_load_adaptation_state(model: MindAI3, filepath: str):
    """Demonstrate saving and loading adaptation state."""
    logger.info("Saving adaptation state...")
    
    if model.adaptive_ai is not None:
        model.save_adaptation_state(filepath)
        logger.info(f"Adaptation state saved to {filepath}")
        
        # Load adaptation state
        model.load_adaptation_state(filepath)
        logger.info("Adaptation state loaded successfully")


def main():
    """Main demonstration function."""
    logger.info("Starting MindAL-3 Adaptive AI Demonstration")
    
    # Set device
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Using device: {device}")
    
    # Create model configuration
    config = create_model_config()
    logger.info("Model configuration created with adaptive AI enabled")
    
    # Create model
    model = MindAI3(config)
    model = model.to(device)
    logger.info(f"MindAL-3 model created with {sum(p.numel() for p in model.parameters()):,} parameters")
    
    # Create synthetic dataset
    dataset = create_synthetic_dataset(num_samples=500, seq_length=256)
    logger.info("Synthetic dataset created")
    
    # Train with adaptive AI
    train_with_adaptive_ai(model, dataset, num_epochs=2, batch_size=2)
    
    # Demonstrate adaptive inference
    test_input = torch.randint(0, 32000, (1, 64)).to(device)
    inference_outputs = demonstrate_adaptive_inference(model, test_input)
    
    # Save and load adaptation state
    adaptation_file = "adaptation_state.pkl"
    save_and_load_adaptation_state(model, adaptation_file)
    
    # Final adaptation summary
    if model.adaptive_ai is not None:
        final_summary = model.get_adaptation_summary()
        logger.info("Final adaptation summary:")
        for key, value in final_summary.items():
            logger.info(f"  {key}: {value}")
    
    logger.info("Adaptive AI demonstration completed successfully!")


if __name__ == "__main__":
    main()
