"""Serving module for MindAI models.

This module provides comprehensive model serving capabilities including:
- REST API endpoints
- WebSocket support for streaming
- Model optimization for inference
- Batch processing
- Load balancing and scaling
- Monitoring and logging
"""

from mindal.serving.api import (
    MindAIAPI,
    create_fastapi_app,
    ChatEndpoint,
    CompletionEndpoint,
    EmbeddingEndpoint
)
from mindal.serving.inference import (
    InferenceEngine,
    OptimizedInference,
    BatchInference,
    StreamingInference
)
from mindal.serving.optimization import (
    optimize_for_inference,
    quantize_model,
    compile_model,
    tensorrt_optimization
)
from mindal.serving.monitoring import (
    MetricsCollector,
    PerformanceMonitor,
    HealthChecker,
    RequestLogger
)
from mindal.serving.utils import (
    load_model_for_serving,
    create_model_pipeline,
    setup_serving_environment,
    validate_serving_config
)

__all__ = [
    "MindAIAPI",
    "create_fastapi_app",
    "ChatEndpoint",
    "CompletionEndpoint",
    "EmbeddingEndpoint",
    "InferenceEngine",
    "OptimizedInference",
    "BatchInference",
    "StreamingInference",
    "optimize_for_inference",
    "quantize_model",
    "compile_model",
    "tensorrt_optimization",
    "MetricsCollector",
    "PerformanceMonitor",
    "HealthChecker",
    "RequestLogger",
    "load_model_for_serving",
    "create_model_pipeline",
    "setup_serving_environment",
    "validate_serving_config",
]