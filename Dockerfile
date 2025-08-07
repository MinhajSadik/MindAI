# Multi-stage Dockerfile for MindAL Platform
# Supports both training and serving workloads

# Base image with CUDA support
FROM nvidia/cuda:12.1-devel-ubuntu22.04 as base

# Set environment variables
ENV DEBIAN_FRONTEND=noninteractive
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PIP_NO_CACHE_DIR=1
ENV PIP_DISABLE_PIP_VERSION_CHECK=1

# Install system dependencies
RUN apt-get update && apt-get install -y \
    python3.10 \
    python3.10-dev \
    python3-pip \
    git \
    wget \
    curl \
    build-essential \
    cmake \
    ninja-build \
    libopenmpi-dev \
    openmpi-bin \
    openssh-client \
    openssh-server \
    pdsh \
    libaio-dev \
    libnuma1 \
    numactl \
    && rm -rf /var/lib/apt/lists/*

# Create symbolic link for python
RUN ln -sf /usr/bin/python3.10 /usr/bin/python

# Upgrade pip
RUN python -m pip install --upgrade pip setuptools wheel

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Install additional dependencies for training
RUN pip install --no-cache-dir \
    flash-attn --no-build-isolation \
    deepspeed \
    mpi4py

# Copy source code
COPY src/ ./src/
COPY scripts/ ./scripts/
COPY configs/ ./configs/
COPY auto_train.py .
COPY setup.py .
COPY README.md .

# Install the package in development mode
RUN pip install -e .

# Create necessary directories
RUN mkdir -p /app/data /app/models /app/logs /app/outputs /app/experiments

# Set permissions
RUN chmod +x scripts/*.sh
RUN chmod +x auto_train.py

# Training stage
FROM base as training

# Install additional training dependencies
RUN pip install --no-cache-dir \
    wandb \
    tensorboard \
    ray[default]

# Set environment for training
ENV MINDAL_ENV=training
ENV CUDA_VISIBLE_DEVICES=0
ENV NCCL_DEBUG=INFO
ENV PYTHONPATH=/app/src:$PYTHONPATH

# Expose ports for distributed training
EXPOSE 29500 29501 6006 8265

# Default command for training
CMD ["python", "auto_train.py"]

# Serving stage
FROM base as serving

# Install serving-specific dependencies
RUN pip install --no-cache-dir \
    fastapi \
    uvicorn[standard] \
    prometheus-client

# Set environment for serving
ENV MINDAL_ENV=production
ENV WORKERS=1
ENV HOST=0.0.0.0
ENV PORT=8000

# Copy serving scripts
COPY docker/serve.py .
COPY docker/health_check.py .

# Expose serving ports
EXPOSE 8000 9090

# Health check
HEALTHCHECK --interval=30s --timeout=30s --start-period=5s --retries=3 \
    CMD python health_check.py

# Default command for serving
CMD ["python", "serve.py"]

# Development stage
FROM base as development

# Install development dependencies
RUN pip install --no-cache-dir \
    jupyter \
    notebook \
    ipywidgets \
    pytest \
    pytest-cov \
    black \
    isort \
    flake8 \
    mypy \
    pre-commit

# Set environment for development
ENV MINDAL_ENV=development
ENV JUPYTER_ENABLE_LAB=yes

# Expose Jupyter port
EXPOSE 8888

# Install pre-commit hooks
RUN git init . && pre-commit install || true

# Default command for development
CMD ["jupyter", "lab", "--ip=0.0.0.0", "--port=8888", "--no-browser", "--allow-root"]

# Production stage (default)
FROM serving as production

# Additional production optimizations
RUN pip install --no-cache-dir \
    gunicorn \
    gevent

# Set production environment
ENV MINDAL_ENV=production
ENV WORKERS=4
ENV WORKER_CLASS=gevent
ENV WORKER_CONNECTIONS=1000
ENV MAX_REQUESTS=1000
ENV MAX_REQUESTS_JITTER=100
ENV PRELOAD_APP=true
ENV TIMEOUT=300

# Production serving command
CMD ["gunicorn", "serve:app", \
     "--bind", "0.0.0.0:8000", \
     "--workers", "$WORKERS", \
     "--worker-class", "$WORKER_CLASS", \
     "--worker-connections", "$WORKER_CONNECTIONS", \
     "--max-requests", "$MAX_REQUESTS", \
     "--max-requests-jitter", "$MAX_REQUESTS_JITTER", \
     "--preload", \
     "--timeout", "$TIMEOUT", \
     "--access-logfile", "-", \
     "--error-logfile", "-", \
     "--log-level", "info"]