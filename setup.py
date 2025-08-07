#!/usr/bin/env python3
"""Setup script for MindAL platform."""

import os
import sys
from pathlib import Path
from setuptools import setup, find_packages

# Read version from __init__.py
def get_version():
    """Get version from package __init__.py"""
    init_file = Path(__file__).parent / "src" / "mindal" / "__init__.py"
    with open(init_file, "r") as f:
        for line in f:
            if line.startswith("__version__"):
                return line.split("=")[1].strip().strip('"').strip("'")
    return "0.1.0"

# Read long description from README
def get_long_description():
    """Get long description from README.md"""
    readme_file = Path(__file__).parent / "README.md"
    if readme_file.exists():
        with open(readme_file, "r", encoding="utf-8") as f:
            return f.read()
    return ""

# Read requirements from requirements.txt
def get_requirements():
    """Get requirements from requirements.txt"""
    req_file = Path(__file__).parent / "requirements.txt"
    requirements = []
    
    if req_file.exists():
        with open(req_file, "r") as f:
            for line in f:
                line = line.strip()
                # Skip comments and empty lines
                if line and not line.startswith("#"):
                    # Skip optional dependencies (commented out)
                    if not line.startswith("# "):
                        requirements.append(line)
    
    return requirements

# Define extra requirements for different use cases
dev_requirements = [
    "jupyter>=1.0.0",
    "notebook>=7.0.0",
    "ipywidgets>=8.1.0",
    "pytest>=7.4.0",
    "pytest-cov>=4.1.0",
    "black>=23.9.0",
    "isort>=5.12.0",
    "flake8>=6.1.0",
    "mypy>=1.6.0",
    "pre-commit>=3.5.0",
]

training_requirements = [
    "deepspeed>=0.12.0",
    "flash-attn>=2.3.0",
    "ray[default]>=2.8.0",
    "wandb>=0.16.0",
    "tensorboard>=2.14.0",
]

serving_requirements = [
    "fastapi>=0.104.0",
    "uvicorn[standard]>=0.24.0",
    "gunicorn>=21.2.0",
    "prometheus-client>=0.19.0",
]

optimization_requirements = [
    "onnx>=1.15.0",
    "onnxruntime-gpu>=1.16.0",
    "tensorrt>=8.6.0",
    "nvidia-ml-py>=12.0.0",
    "cupy-cuda11x>=12.0.0",
]

all_requirements = (
    dev_requirements + 
    training_requirements + 
    serving_requirements + 
    optimization_requirements
)

setup(
    name="mindal",
    version=get_version(),
    author="MindAL Team",
    author_email="team@mindal.ai",
    description="MindAL: Advanced Language Models with Automated Training",
    long_description=get_long_description(),
    long_description_content_type="text/markdown",
    url="https://github.com/mindal-ai/mindal",
    project_urls={
        "Bug Reports": "https://github.com/mindal-ai/mindal/issues",
        "Source": "https://github.com/mindal-ai/mindal",
        "Documentation": "https://mindal.readthedocs.io",
    },
    package_dir={"":"src"},
    packages=find_packages(where="src"),
    classifiers=[
        "Development Status :: 4 - Beta",
        "Intended Audience :: Developers",
        "Intended Audience :: Science/Research",
        "License :: OSI Approved :: Apache Software License",
        "Operating System :: OS Independent",
        "Programming Language :: Python :: 3",
        "Programming Language :: Python :: 3.9",
        "Programming Language :: Python :: 3.10",
        "Programming Language :: Python :: 3.11",
        "Topic :: Scientific/Engineering :: Artificial Intelligence",
        "Topic :: Software Development :: Libraries :: Python Modules",
    ],
    python_requires=">=3.9",
    install_requires=get_requirements(),
    extras_require={
        "dev": dev_requirements,
        "training": training_requirements,
        "serving": serving_requirements,
        "optimization": optimization_requirements,
        "all": all_requirements,
    },
    entry_points={
        "console_scripts": [
            "mindal-train=mindal.cli.train:main",
            "mindal-serve=mindal.cli.serve:main",
            "mindal-eval=mindal.cli.evaluate:main",
            "mindal-convert=mindal.cli.convert:main",
            "mindal-auto-train=auto_train:main",
        ],
    },
    include_package_data=True,
    package_data={
        "mindal": [
            "configs/*.yaml",
            "configs/*.json",
            "templates/*.txt",
            "templates/*.json",
        ],
    },
    zip_safe=False,
    keywords=[
        "artificial intelligence",
        "machine learning",
        "deep learning",
        "natural language processing",
        "transformers",
        "language models",
        "automated training",
        "distributed training",
        "model serving",
    ],
    license="Apache 2.0",
    platforms=["any"],
)