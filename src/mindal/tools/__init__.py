"""Tools module for MindAI platform.

This module provides various utilities and tools including:
- Model conversion utilities
- Data processing tools
- Visualization utilities
- Debugging and profiling tools
- Configuration management
- Deployment helpers
"""

from mindal.tools.conversion import (
    convert_to_onnx,
    convert_to_tensorrt,
    convert_to_coreml,
    export_model,
    import_model
)
from mindal.tools.visualization import (
    plot_training_curves,
    visualize_attention,
    plot_model_architecture,
    create_training_dashboard,
    generate_model_report
)
from mindal.tools.profiling import (
    profile_model,
    benchmark_inference,
    memory_profiler,
    compute_flops,
    analyze_bottlenecks
)
from mindal.tools.debugging import (
    debug_model,
    check_gradients,
    validate_model_output,
    trace_execution,
    inspect_weights
)
from mindal.tools.config import (
    ConfigManager,
    merge_configs,
    validate_config,
    create_config_template,
    config_diff
)
from mindal.tools.deployment import (
    create_docker_image,
    generate_kubernetes_manifests,
    setup_cloud_deployment,
    create_deployment_package
)
from mindal.tools.data_processing import (
    clean_text_data,
    deduplicate_dataset,
    filter_by_quality,
    sample_dataset,
    merge_datasets
)

__all__ = [
    "convert_to_onnx",
    "convert_to_tensorrt",
    "convert_to_coreml",
    "export_model",
    "import_model",
    "plot_training_curves",
    "visualize_attention",
    "plot_model_architecture",
    "create_training_dashboard",
    "generate_model_report",
    "profile_model",
    "benchmark_inference",
    "memory_profiler",
    "compute_flops",
    "analyze_bottlenecks",
    "debug_model",
    "check_gradients",
    "validate_model_output",
    "trace_execution",
    "inspect_weights",
    "ConfigManager",
    "merge_configs",
    "validate_config",
    "create_config_template",
    "config_diff",
    "create_docker_image",
    "generate_kubernetes_manifests",
    "setup_cloud_deployment",
    "create_deployment_package",
    "clean_text_data",
    "deduplicate_dataset",
    "filter_by_quality",
    "sample_dataset",
    "merge_datasets",
]