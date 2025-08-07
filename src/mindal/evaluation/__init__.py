"""Evaluation module for MindAI models.

This module provides comprehensive evaluation capabilities including:
- Standard NLP metrics (BLEU, ROUGE, perplexity)
- Custom evaluation tasks
- Benchmark evaluations
- Human evaluation frameworks
- Safety and bias evaluations
"""

from mindal.evaluation.metrics import (
    compute_perplexity,
    compute_bleu,
    compute_rouge,
    compute_bertscore,
    compute_accuracy,
    compute_f1,
    compute_exact_match
)
from mindal.evaluation.benchmarks import (
    evaluate_on_glue,
    evaluate_on_superglue,
    evaluate_on_hellaswag,
    evaluate_on_mmlu,
    evaluate_on_truthfulqa
)
from mindal.evaluation.safety import (
    evaluate_toxicity,
    evaluate_bias,
    evaluate_fairness,
    evaluate_robustness
)
from mindal.evaluation.human import (
    HumanEvaluationFramework,
    collect_human_feedback,
    analyze_human_preferences
)
from mindal.evaluation.utils import (
    EvaluationSuite,
    create_evaluation_report,
    compare_models,
    statistical_significance_test
)

__all__ = [
    "compute_perplexity",
    "compute_bleu",
    "compute_rouge",
    "compute_bertscore",
    "compute_accuracy",
    "compute_f1",
    "compute_exact_match",
    "evaluate_on_glue",
    "evaluate_on_superglue",
    "evaluate_on_hellaswag",
    "evaluate_on_mmlu",
    "evaluate_on_truthfulqa",
    "evaluate_toxicity",
    "evaluate_bias",
    "evaluate_fairness",
    "evaluate_robustness",
    "HumanEvaluationFramework",
    "collect_human_feedback",
    "analyze_human_preferences",
    "EvaluationSuite",
    "create_evaluation_report",
    "compare_models",
    "statistical_significance_test",
]