#!/bin/bash
# MindAL Platform Setup Script
# Automated environment setup with industry best practices

set -e  # Exit on any error

echo "🚀 Setting up MindAL Platform..."

# Colors for output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m' # No Color

# Function to print colored output
print_status() {
    echo -e "${BLUE}[INFO]${NC} $1"
}

print_success() {
    echo -e "${GREEN}[SUCCESS]${NC} $1"
}

print_warning() {
    echo -e "${YELLOW}[WARNING]${NC} $1"
}

print_error() {
    echo -e "${RED}[ERROR]${NC} $1"
}

# Check system requirements
check_requirements() {
    print_status "Checking system requirements..."
    
    # Check Python version
    if command -v python3 &> /dev/null; then
        PYTHON_VERSION=$(python3 --version | cut -d" " -f2)
        PYTHON_MAJOR=$(echo $PYTHON_VERSION | cut -d"." -f1)
        PYTHON_MINOR=$(echo $PYTHON_VERSION | cut -d"." -f2)
        
        if [ "$PYTHON_MAJOR" -eq 3 ] && [ "$PYTHON_MINOR" -ge 9 ]; then
            print_success "Python $PYTHON_VERSION found"
        else
            print_error "Python 3.9+ required, found $PYTHON_VERSION"
            exit 1
        fi
    else
        print_error "Python 3 not found. Please install Python 3.9+"
        exit 1
    fi
    
    # Check CUDA availability
    if command -v nvidia-smi &> /dev/null; then
        CUDA_VERSION=$(nvidia-smi | grep "CUDA Version" | awk '{print $9}')
        print_success "CUDA $CUDA_VERSION detected"
    else
        print_warning "CUDA not detected. CPU-only training will be available"
    fi
    
    # Check available memory
    if [[ "$OSTYPE" == "darwin"* ]]; then
        # macOS
        MEMORY_GB=$(( $(sysctl -n hw.memsize) / 1024 / 1024 / 1024 ))
    else
        # Linux
        MEMORY_GB=$(( $(grep MemTotal /proc/meminfo | awk '{print $2}') / 1024 / 1024 ))
    fi
    
    if [ "$MEMORY_GB" -ge 32 ]; then
        print_success "${MEMORY_GB}GB RAM available"
    else
        print_warning "${MEMORY_GB}GB RAM detected. 32GB+ recommended for optimal performance"
    fi
}

# Setup virtual environment
setup_venv() {
    print_status "Setting up virtual environment..."
    
    if [ ! -d "mindal_env" ]; then
        python3 -m venv mindal_env
        print_success "Virtual environment created"
    else
        print_warning "Virtual environment already exists"
    fi
    
    # Activate virtual environment
    source mindal_env/bin/activate
    
    # Upgrade pip
    pip install --upgrade pip setuptools wheel
    print_success "Virtual environment activated and updated"
}

# Install dependencies
install_dependencies() {
    print_status "Installing dependencies..."
    
    # Install PyTorch with CUDA support if available
    if command -v nvidia-smi &> /dev/null; then
        print_status "Installing PyTorch with CUDA support..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cu121
    else
        print_status "Installing PyTorch CPU version..."
        pip install torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu
    fi
    
    # Install other requirements
    pip install -r requirements.txt
    
    # Install package in development mode
    pip install -e .
    
    print_success "Dependencies installed successfully"
}

# Setup directories
setup_directories() {
    print_status "Setting up project directories..."
    
    # Create necessary directories
    mkdir -p data/{raw,processed,datasets}
    mkdir -p models/{checkpoints,pretrained,exports}
    mkdir -p logs/{training,evaluation,serving}
    mkdir -p outputs/{mindal-1,mindal-2,mindal-3}
    mkdir -p experiments
    mkdir -p docker
    
    print_success "Project directories created"
}

# Setup configuration files
setup_configs() {
    print_status "Setting up configuration files..."
    
    # Create configs directory structure
    mkdir -p configs/{mindal-1,mindal-2,mindal-3}
    
    # Create default config files if they don't exist
    for model in mindal-1 mindal-2 mindal-3; do
        if [ ! -f "configs/$model/model_config.yaml" ]; then
            cat > "configs/$model/model_config.yaml" << EOF
# $model Model Configuration
model_name: "$model"
architecture: "transformer"
auto_optimization: true
monitoring_enabled: true

# Model parameters will be auto-configured based on model type
EOF
        fi
        
        if [ ! -f "configs/$model/training_config.yaml" ]; then
            cat > "configs/$model/training_config.yaml" << EOF
# $model Training Configuration
auto_hyperparameter_tuning: true
auto_data_preprocessing: true
distributed_training: true
mixed_precision: true
gradient_checkpointing: true

# Training parameters will be auto-optimized
EOF
        fi
        
        if [ ! -f "configs/$model/data_config.yaml" ]; then
            cat > "configs/$model/data_config.yaml" << EOF
# $model Data Configuration
auto_data_loading: true
intelligent_batching: true
data_validation: true

# Data parameters will be auto-configured
EOF
        fi
    done
    
    print_success "Configuration files created"
}

# Setup Docker environment
setup_docker() {
    print_status "Setting up Docker environment..."
    
    # Create Dockerfile
    cat > docker/Dockerfile << 'EOF'
FROM nvidia/cuda:12.1-devel-ubuntu22.04

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV CUDA_HOME=/usr/local/cuda

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3 \
    python3-pip \
    python3-dev \
    git \
    wget \
    curl \
    vim \
    htop \
    tmux \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /workspace

# Copy requirements and install Python dependencies
COPY requirements.txt .
RUN pip3 install --no-cache-dir -r requirements.txt

# Copy source code
COPY . .

# Install package
RUN pip3 install -e .

# Expose ports
EXPOSE 8000 8080 6006

# Default command
CMD ["bash"]
EOF

    # Create docker-compose.yml
    cat > docker/docker-compose.yml << 'EOF'
version: '3.8'

services:
  mindal-training:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    container_name: mindal-training
    volumes:
      - ../:/workspace
      - mindal-data:/workspace/data
      - mindal-models:/workspace/models
      - mindal-logs:/workspace/logs
    environment:
      - CUDA_VISIBLE_DEVICES=0
      - WANDB_MODE=offline
    ports:
      - "8888:8888"  # Jupyter
      - "6006:6006"  # TensorBoard
      - "8000:8000"  # API
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: all
              capabilities: [gpu]
    command: tail -f /dev/null

  mindal-serving:
    build:
      context: ..
      dockerfile: docker/Dockerfile
    container_name: mindal-serving
    volumes:
      - ../models:/workspace/models
    ports:
      - "8080:8080"
    environment:
      - CUDA_VISIBLE_DEVICES=0
    deploy:
      resources:
        reservations:
          devices:
            - driver: nvidia
              count: 1
              capabilities: [gpu]
    command: python scripts/serve.py

volumes:
  mindal-data:
  mindal-models:
  mindal-logs:
EOF

    print_success "Docker environment configured"
}

# Setup monitoring and logging
setup_monitoring() {
    print_status "Setting up monitoring and logging..."
    
    # Create logging configuration
    cat > logging_config.yaml << 'EOF'
version: 1
disable_existing_loggers: false

formatters:
  standard:
    format: '%(asctime)s [%(levelname)s] %(name)s: %(message)s'
  detailed:
    format: '%(asctime)s [%(levelname)s] %(name)s:%(lineno)d: %(message)s'

handlers:
  console:
    class: logging.StreamHandler
    level: INFO
    formatter: standard
    stream: ext://sys.stdout
  
  file:
    class: logging.handlers.RotatingFileHandler
    level: DEBUG
    formatter: detailed
    filename: logs/mindal.log
    maxBytes: 10485760  # 10MB
    backupCount: 5

loggers:
  mindal:
    level: DEBUG
    handlers: [console, file]
    propagate: false

root:
  level: INFO
  handlers: [console]
EOF

    print_success "Monitoring and logging configured"
}

# Create auto-training script
create_auto_training_script() {
    print_status "Creating auto-training script..."
    
    cat > scripts/auto_train.py << 'EOF'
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
EOF

    chmod +x scripts/auto_train.py
    print_success "Auto-training script created"
}

# Main setup function
main() {
    echo "🎯 MindAL Platform Setup"
    echo "========================"
    echo "Setting up industry-standard AI development environment..."
    echo ""
    
    check_requirements
    setup_venv
    install_dependencies
    setup_directories
    setup_configs
    setup_docker
    setup_monitoring
    create_auto_training_script
    
    echo ""
    print_success "🎉 MindAL Platform setup completed successfully!"
    echo ""
    echo "Next steps:"
    echo "1. Activate the environment: source mindal_env/bin/activate"
    echo "2. Start auto-training: python scripts/auto_train.py"
    echo "3. Or use Docker: cd docker && docker-compose up"
    echo ""
    echo "For more information, see the README.md file."
}

# Run main function
main "$@"