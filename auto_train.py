#!/usr/bin/env python3
"""Automated training script for MindAL models.

This script provides:
- Interactive model selection and configuration
- Automatic data preprocessing and validation
- Intelligent hyperparameter optimization
- Distributed training setup
- Real-time monitoring and logging

Usage:
    # Interactive mode
    python auto_train.py
    
    # Command line mode
    python auto_train.py --model mindal-1 --data ./data/train.json --output ./outputs
    
    # Configuration file mode
    python auto_train.py --config ./configs/training_config.yaml
"""

import os
import sys
import argparse
import logging
from pathlib import Path
from typing import Dict, Any, Optional

# Add src to path
sys.path.insert(0, str(Path(__file__).parent / "src"))

from mindal.core.config import ConfigManager, ModelConfig, TrainingConfig, DataConfig
from mindal.training.auto_trainer import AutoTrainer, AutoTrainingConfig
from mindal.data.auto_processor import AutoDataProcessor
from mindal.models.auto_model import AutoModelFactory

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
    handlers=[
        logging.StreamHandler(),
        logging.FileHandler('auto_train.log')
    ]
)
logger = logging.getLogger(__name__)

class MindALAutoTrainer:
    """Main class for automated MindAL model training."""
    
    def __init__(self):
        self.config_manager = ConfigManager()
        self.model_factory = AutoModelFactory()
        self.data_processor = AutoDataProcessor()
        
    def interactive_setup(self) -> Dict[str, Any]:
        """Interactive setup for training configuration."""
        print("\n🚀 Welcome to MindAL Auto-Trainer!")
        print("Let's set up your model training...\n")
        
        # Model selection
        available_models = self.model_factory.list_available_models()
        print("Available models:")
        for i, model in enumerate(available_models, 1):
            info = self.model_factory.get_model_info(model)
            print(f"  {i}. {model} - {info['description']} (Min RAM: {info['min_memory_gb']}GB)")
        
        while True:
            try:
                choice = int(input(f"\nSelect model (1-{len(available_models)}): ")) - 1
                if 0 <= choice < len(available_models):
                    model_name = available_models[choice]
                    break
                else:
                    print("Invalid choice. Please try again.")
            except ValueError:
                print("Please enter a valid number.")
        
        # Data configuration
        print(f"\n📊 Data Configuration for {model_name}")
        data_path = input("Enter training data path (or press Enter for demo data): ").strip()
        
        if not data_path:
            print("Using demo data for training...")
            data_path = None
        
        # Training parameters
        print("\n⚙️ Training Configuration")
        
        # Get user preferences
        training_mode = self._get_training_mode()
        output_dir = input("Output directory (default: ./outputs): ").strip() or "./outputs"
        
        # Advanced options
        print("\n🔧 Advanced Options")
        use_distributed = input("Use distributed training? (y/N): ").lower().startswith('y')
        use_mixed_precision = input("Use mixed precision training? (Y/n): ").lower() != 'n'
        
        return {
            'model_name': model_name,
            'data_path': data_path,
            'training_mode': training_mode,
            'output_dir': output_dir,
            'use_distributed': use_distributed,
            'use_mixed_precision': use_mixed_precision
        }
    
    def _get_training_mode(self) -> str:
        """Get training mode from user."""
        modes = {
            '1': ('quick', 'Quick training (1K steps, good for testing)'),
            '2': ('standard', 'Standard training (10K steps, balanced)'),
            '3': ('extensive', 'Extensive training (50K steps, best quality)'),
            '4': ('custom', 'Custom configuration')
        }
        
        print("\nTraining modes:")
        for key, (mode, desc) in modes.items():
            print(f"  {key}. {desc}")
        
        while True:
            choice = input("Select training mode (1-4): ").strip()
            if choice in modes:
                return modes[choice][0]
            print("Invalid choice. Please try again.")
    
    def create_configs(self, setup_params: Dict[str, Any]) -> Dict[str, Any]:
        """Create training configurations based on setup parameters."""
        model_name = setup_params['model_name']
        training_mode = setup_params['training_mode']
        
        # Model configuration
        model_config = self.config_manager.load_config('model')
        
        # Training configuration based on mode
        training_configs = {
            'quick': {
                'max_steps': 1000,
                'save_steps': 200,
                'eval_steps': 200,
                'logging_steps': 50,
                'batch_size': 2,
                'gradient_accumulation_steps': 2
            },
            'standard': {
                'max_steps': 10000,
                'save_steps': 1000,
                'eval_steps': 500,
                'logging_steps': 100,
                'batch_size': 4,
                'gradient_accumulation_steps': 4
            },
            'extensive': {
                'max_steps': 50000,
                'save_steps': 2500,
                'eval_steps': 1000,
                'logging_steps': 250,
                'batch_size': 8,
                'gradient_accumulation_steps': 2
            }
        }
        
        # Base training config
        training_config = self.config_manager.load_config('training')
        
        # Apply mode-specific settings
        if training_mode in training_configs:
            mode_config = training_configs[training_mode]
            for key, value in mode_config.items():
                setattr(training_config, key, value)
        
        # Apply user preferences
        training_config.output_dir = setup_params['output_dir']
        training_config.bf16 = setup_params['use_mixed_precision']
        
        # Data configuration
        data_config = self.config_manager.load_config('data')
        if setup_params['data_path']:
            data_config.train_data_path = setup_params['data_path']
        
        return {
            'model_config': model_config,
            'training_config': training_config,
            'data_config': data_config,
            'model_name': model_name
        }
    
    def run_training(self, configs: Dict[str, Any]):
        """Run the actual training process."""
        logger.info("Starting automated training process...")
        
        try:
            # Create auto training config
            auto_config = AutoTrainingConfig(
                model_name=configs['model_name'],
                model_config=configs['model_config'],
                training_config=configs['training_config'],
                data_config=configs['data_config'],
                enable_auto_optimization=True,
                enable_monitoring=True
            )
            
            # Initialize auto trainer
            trainer = AutoTrainer(auto_config)
            
            # Setup experiment
            trainer.setup_experiment()
            
            # Run training
            results = trainer.train()
            
            # Print results
            print("\n🎉 Training completed successfully!")
            print(f"📊 Final results:")
            print(f"  - Training loss: {results.get('train_loss', 'N/A')}")
            print(f"  - Evaluation loss: {results.get('eval_loss', 'N/A')}")
            print(f"  - Total steps: {results.get('total_steps', 'N/A')}")
            print(f"  - Model saved to: {configs['training_config'].output_dir}")
            
            return results
            
        except Exception as e:
            logger.error(f"Training failed: {e}")
            print(f"\n❌ Training failed: {e}")
            raise
    
    def run_from_config(self, config_path: str):
        """Run training from configuration file."""
        import yaml
        
        logger.info(f"Loading configuration from {config_path}")
        
        with open(config_path, 'r') as f:
            config_dict = yaml.safe_load(f)
        
        # Extract configurations
        model_name = config_dict.get('model_name', 'mindal-1')
        model_config = ModelConfig.from_dict(config_dict.get('model', {}))
        training_config = TrainingConfig(**config_dict.get('training', {}))
        data_config = DataConfig(**config_dict.get('data', {}))
        
        configs = {
            'model_name': model_name,
            'model_config': model_config,
            'training_config': training_config,
            'data_config': data_config
        }
        
        return self.run_training(configs)

def main():
    """Main entry point for auto training."""
    parser = argparse.ArgumentParser(
        description="Automated training for MindAL models",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Interactive mode
  python auto_train.py
  
  # Quick training with specific model
  python auto_train.py --model mindal-1 --data ./data/train.json --mode quick
  
  # Training from config file
  python auto_train.py --config ./configs/my_training.yaml
  
  # Distributed training
  python auto_train.py --model mindal-2 --distributed --output ./outputs/mindal2
"""
    )
    
    parser.add_argument('--model', choices=['mindal-1', 'mindal-2', 'mindal-3'],
                       help='Model to train')
    parser.add_argument('--data', help='Path to training data')
    parser.add_argument('--config', help='Path to configuration file')
    parser.add_argument('--output', default='./outputs', help='Output directory')
    parser.add_argument('--mode', choices=['quick', 'standard', 'extensive', 'custom'],
                       default='standard', help='Training mode')
    parser.add_argument('--distributed', action='store_true',
                       help='Enable distributed training')
    parser.add_argument('--mixed-precision', action='store_true', default=True,
                       help='Enable mixed precision training')
    parser.add_argument('--verbose', '-v', action='store_true',
                       help='Enable verbose logging')
    
    args = parser.parse_args()
    
    # Set logging level
    if args.verbose:
        logging.getLogger().setLevel(logging.DEBUG)
    
    # Initialize trainer
    auto_trainer = MindALAutoTrainer()
    
    try:
        if args.config:
            # Run from config file
            print(f"🔧 Running training from config: {args.config}")
            results = auto_trainer.run_from_config(args.config)
            
        elif args.model:
            # Run from command line arguments
            print(f"🚀 Starting training for {args.model}")
            
            setup_params = {
                'model_name': args.model,
                'data_path': args.data,
                'training_mode': args.mode,
                'output_dir': args.output,
                'use_distributed': args.distributed,
                'use_mixed_precision': args.mixed_precision
            }
            
            configs = auto_trainer.create_configs(setup_params)
            results = auto_trainer.run_training(configs)
            
        else:
            # Interactive mode
            setup_params = auto_trainer.interactive_setup()
            configs = auto_trainer.create_configs(setup_params)
            results = auto_trainer.run_training(configs)
        
        print("\n✅ Auto-training completed successfully!")
        
    except KeyboardInterrupt:
        print("\n⏹️ Training interrupted by user")
        sys.exit(1)
    except Exception as e:
        logger.error(f"Auto-training failed: {e}")
        print(f"\n❌ Auto-training failed: {e}")
        sys.exit(1)

if __name__ == "__main__":
    main()