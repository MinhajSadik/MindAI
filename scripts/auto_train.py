#!/usr/bin/env python3
"""Auto-training script for MindAL models.

This script provides fully automated training with user input processing,
intelligent hyperparameter optimization, and production-ready deployment.
"""

import argparse
import logging
import sys
from pathlib import Path

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s [%(levelname)s] %(name)s: %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    parser = argparse.ArgumentParser(
        description="Auto-training for MindAL models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python scripts/auto_train.py
  
  # Command line mode
  python scripts/auto_train.py --model mindal-1 --dataset ./data/train.jsonl --task text_generation
  
  # Advanced auto-optimization
  python scripts/auto_train.py --model mindal-2 --auto_optimize --distributed
        """
    )
    
    parser.add_argument("--model", choices=["mindal-1", "mindal-2", "mindal-3"],
                       help="Model to train")
    parser.add_argument("--dataset", type=str, help="Path to training dataset")
    parser.add_argument("--task", type=str, help="Training task type")
    parser.add_argument("--auto_optimize", action="store_true",
                       help="Enable automatic optimization")
    parser.add_argument("--distributed", action="store_true",
                       help="Enable distributed training")
    parser.add_argument("--config", type=str, help="Custom config file")
    
    args = parser.parse_args()
    
    if not any(vars(args).values()):
        # Interactive mode
        logger.info("Starting interactive auto-training setup...")
        interactive_setup()
    else:
        # Command line mode
        logger.info("Starting command line auto-training...")
        command_line_setup(args)

def interactive_setup():
    """Interactive setup for auto-training."""
    print("\n🤖 MindAL Auto-Training Setup")
    print("=" * 40)
    
    # Model selection
    print("\nAvailable models:")
    print("1. MindAL-1 (7B parameters, GPT-like)")
    print("2. MindAL-2 (13B parameters, Llama-like)")
    print("3. MindAL-3 (70B parameters, MoE)")
    
    while True:
        choice = input("\nSelect model (1-3): ").strip()
        if choice in ["1", "2", "3"]:
            model_name = f"mindal-{choice}"
            break
        print("Invalid choice. Please select 1, 2, or 3.")
    
    # Dataset input
    dataset_path = input("\nEnter dataset path (or press Enter for demo data): ").strip()
    if not dataset_path:
        dataset_path = "demo"
    
    # Task type
    print("\nAvailable tasks:")
    print("1. Text Generation (Causal LM)")
    print("2. Instruction Following")
    print("3. Conversation")
    print("4. Custom")
    
    task_choice = input("Select task (1-4): ").strip()
    task_map = {
        "1": "text_generation",
        "2": "instruction_following", 
        "3": "conversation",
        "4": "custom"
    }
    task_type = task_map.get(task_choice, "text_generation")
    
    # Auto-optimization
    auto_opt = input("\nEnable auto-optimization? (y/N): ").strip().lower()
    auto_optimize = auto_opt in ["y", "yes"]
    
    # Distributed training
    distributed = input("Enable distributed training? (y/N): ").strip().lower()
    use_distributed = distributed in ["y", "yes"]
    
    print(f"\n✅ Configuration:")
    print(f"   Model: {model_name}")
    print(f"   Dataset: {dataset_path}")
    print(f"   Task: {task_type}")
    print(f"   Auto-optimize: {auto_optimize}")
    print(f"   Distributed: {use_distributed}")
    
    confirm = input("\nStart training? (Y/n): ").strip().lower()
    if confirm not in ["n", "no"]:
        start_training(model_name, dataset_path, task_type, auto_optimize, use_distributed)
    else:
        print("Training cancelled.")

def command_line_setup(args):
    """Command line setup for auto-training."""
    start_training(
        args.model,
        args.dataset,
        args.task,
        args.auto_optimize,
        args.distributed
    )

def start_training(model_name, dataset_path, task_type, auto_optimize, distributed):
    """Start the training process."""
    logger.info(f"Starting training for {model_name}...")
    
    try:
        # Import MindAL components
        from mindal.training import AutoTrainer
        from mindal.core.config import AutoTrainingConfig
        
        # Create auto-training configuration
        config = AutoTrainingConfig(
            model_name=model_name,
            dataset_path=dataset_path,
            task_type=task_type,
            auto_hyperparameter_tuning=auto_optimize,
            auto_data_preprocessing=True,
            auto_model_selection=auto_optimize,
            distributed_training=distributed,
            monitoring_enabled=True,
            output_dir=f"./outputs/{model_name}"
        )
        
        # Initialize auto-trainer
        trainer = AutoTrainer(config)
        
        # Start training
        results = trainer.run_from_user_input()
        
        logger.info("Training completed successfully!")
        logger.info(f"Results: {results}")
        
    except ImportError as e:
        logger.error(f"Failed to import MindAL components: {e}")
        logger.error("Please ensure the package is properly installed.")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Training failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()
