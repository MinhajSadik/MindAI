"""Training metrics for MindAI models.

This module provides functions to compute various metrics during training
and evaluation of MindAI models.
"""

import torch
import numpy as np
from typing import Dict, List, Union, Optional
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score


def compute_metrics(predictions: Union[torch.Tensor, np.ndarray, List], 
                   labels: Union[torch.Tensor, np.ndarray, List]) -> Dict[str, float]:
    """Compute various metrics for model evaluation.
    
    Args:
        predictions: Model predictions
        labels: Ground truth labels
        
    Returns:
        Dictionary containing computed metrics
    """
    # Convert to numpy arrays if needed
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.cpu().numpy()
    if isinstance(labels, torch.Tensor):
        labels = labels.cpu().numpy()
    
    predictions = np.array(predictions)
    labels = np.array(labels)
    
    metrics = {}
    
    # For classification tasks
    if predictions.ndim > 1 and predictions.shape[-1] > 1:
        # Multi-class classification
        pred_classes = np.argmax(predictions, axis=-1)
        metrics['accuracy'] = accuracy_score(labels, pred_classes)
        metrics['f1_macro'] = f1_score(labels, pred_classes, average='macro')
        metrics['f1_micro'] = f1_score(labels, pred_classes, average='micro')
        metrics['precision'] = precision_score(labels, pred_classes, average='macro')
        metrics['recall'] = recall_score(labels, pred_classes, average='macro')
    else:
        # Regression or binary classification
        if np.all(np.isin(labels, [0, 1])):
            # Binary classification
            pred_classes = (predictions > 0.5).astype(int)
            metrics['accuracy'] = accuracy_score(labels, pred_classes)
            metrics['f1'] = f1_score(labels, pred_classes)
            metrics['precision'] = precision_score(labels, pred_classes)
            metrics['recall'] = recall_score(labels, pred_classes)
        else:
            # Regression
            mse = np.mean((predictions - labels) ** 2)
            mae = np.mean(np.abs(predictions - labels))
            metrics['mse'] = mse
            metrics['mae'] = mae
            metrics['rmse'] = np.sqrt(mse)
    
    return metrics


def perplexity(loss: float) -> float:
    """Calculate perplexity from loss.
    
    Args:
        loss: Cross-entropy loss value
        
    Returns:
        Perplexity value
    """
    return np.exp(loss)


def compute_bleu_score(predictions: List[str], references: List[str]) -> float:
    """Compute BLEU score for text generation tasks.
    
    Args:
        predictions: Generated text predictions
        references: Reference texts
        
    Returns:
        BLEU score
    """
    try:
        from nltk.translate.bleu_score import sentence_bleu
        from nltk.tokenize import word_tokenize
        
        scores = []
        for pred, ref in zip(predictions, references):
            pred_tokens = word_tokenize(pred.lower())
            ref_tokens = [word_tokenize(ref.lower())]
            score = sentence_bleu(ref_tokens, pred_tokens)
            scores.append(score)
        
        return np.mean(scores)
    except ImportError:
        # Fallback if NLTK is not available
        return 0.0


def compute_rouge_score(predictions: List[str], references: List[str]) -> Dict[str, float]:
    """Compute ROUGE scores for text generation tasks.
    
    Args:
        predictions: Generated text predictions
        references: Reference texts
        
    Returns:
        Dictionary containing ROUGE scores
    """
    try:
        from rouge_score import rouge_scorer
        
        scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        scores = {'rouge1': [], 'rouge2': [], 'rougeL': []}
        
        for pred, ref in zip(predictions, references):
            score = scorer.score(ref, pred)
            for key in scores:
                scores[key].append(score[key].fmeasure)
        
        return {key: np.mean(values) for key, values in scores.items()}
    except ImportError:
        # Fallback if rouge-score is not available
        return {'rouge1': 0.0, 'rouge2': 0.0, 'rougeL': 0.0}