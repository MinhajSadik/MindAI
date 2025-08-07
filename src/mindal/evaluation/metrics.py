"""Evaluation metrics for MindAI models.

This module provides various metrics for evaluating language model performance:
- Perplexity calculation
- BLEU score computation
- ROUGE scores
- Accuracy metrics
- Custom evaluation functions
"""

import math
import logging
from typing import List, Dict, Any, Optional, Union, Tuple
from collections import Counter
import re

import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

logger = logging.getLogger(__name__)

def compute_perplexity(model: torch.nn.Module, 
                      dataloader: DataLoader, 
                      device: torch.device,
                      max_length: Optional[int] = None) -> float:
    """Compute perplexity of a language model on a dataset.
    
    Args:
        model: The language model
        dataloader: DataLoader containing the evaluation data
        device: Device to run evaluation on
        max_length: Maximum sequence length to consider
        
    Returns:
        Perplexity score
    """
    model.eval()
    total_loss = 0.0
    total_tokens = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch.get('attention_mask', None)
            
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            
            # Truncate if max_length is specified
            if max_length is not None:
                input_ids = input_ids[:, :max_length]
                if attention_mask is not None:
                    attention_mask = attention_mask[:, :max_length]
            
            # Prepare labels (shift input_ids by one position)
            labels = input_ids[:, 1:].contiguous()
            input_ids = input_ids[:, :-1].contiguous()
            
            if attention_mask is not None:
                attention_mask = attention_mask[:, :-1].contiguous()
            
            # Forward pass
            outputs = model(input_ids, attention_mask=attention_mask)
            logits = outputs.logits if hasattr(outputs, 'logits') else outputs
            
            # Compute loss
            loss = F.cross_entropy(
                logits.view(-1, logits.size(-1)),
                labels.view(-1),
                reduction='sum',
                ignore_index=-100
            )
            
            # Count valid tokens
            if attention_mask is not None:
                valid_tokens = attention_mask[:, 1:].sum().item()
            else:
                valid_tokens = labels.numel()
            
            total_loss += loss.item()
            total_tokens += valid_tokens
    
    if total_tokens == 0:
        return float('inf')
    
    avg_loss = total_loss / total_tokens
    perplexity = math.exp(avg_loss)
    
    return perplexity

def compute_bleu(predictions: List[str], 
                references: List[str], 
                max_n: int = 4,
                smooth: bool = True) -> Dict[str, float]:
    """Compute BLEU score between predictions and references.
    
    Args:
        predictions: List of predicted sentences
        references: List of reference sentences
        max_n: Maximum n-gram order
        smooth: Whether to apply smoothing
        
    Returns:
        Dictionary containing BLEU scores
    """
    if len(predictions) != len(references):
        raise ValueError("Number of predictions and references must match")
    
    def tokenize(text: str) -> List[str]:
        """Simple tokenization."""
        return re.findall(r'\w+', text.lower())
    
    def get_ngrams(tokens: List[str], n: int) -> Counter:
        """Get n-grams from tokens."""
        if len(tokens) < n:
            return Counter()
        return Counter(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
    
    # Tokenize all sentences
    pred_tokens = [tokenize(pred) for pred in predictions]
    ref_tokens = [tokenize(ref) for ref in references]
    
    # Compute BLEU for each n-gram order
    bleu_scores = {}
    
    for n in range(1, max_n + 1):
        total_pred_ngrams = 0
        total_matched_ngrams = 0
        
        for pred_toks, ref_toks in zip(pred_tokens, ref_tokens):
            pred_ngrams = get_ngrams(pred_toks, n)
            ref_ngrams = get_ngrams(ref_toks, n)
            
            total_pred_ngrams += sum(pred_ngrams.values())
            
            # Count matches
            for ngram, count in pred_ngrams.items():
                total_matched_ngrams += min(count, ref_ngrams.get(ngram, 0))
        
        if total_pred_ngrams == 0:
            precision = 0.0
        else:
            precision = total_matched_ngrams / total_pred_ngrams
        
        # Apply smoothing if needed
        if smooth and precision == 0.0:
            precision = 1.0 / (total_pred_ngrams + 1)
        
        bleu_scores[f'bleu_{n}'] = precision
    
    # Compute overall BLEU score (geometric mean)
    if all(score > 0 for score in bleu_scores.values()):
        geometric_mean = 1.0
        for score in bleu_scores.values():
            geometric_mean *= score
        bleu_scores['bleu'] = geometric_mean ** (1.0 / max_n)
    else:
        bleu_scores['bleu'] = 0.0
    
    # Compute brevity penalty
    total_pred_len = sum(len(tokens) for tokens in pred_tokens)
    total_ref_len = sum(len(tokens) for tokens in ref_tokens)
    
    if total_pred_len >= total_ref_len:
        bp = 1.0
    else:
        bp = math.exp(1 - total_ref_len / total_pred_len) if total_pred_len > 0 else 0.0
    
    bleu_scores['bleu'] *= bp
    bleu_scores['brevity_penalty'] = bp
    
    return bleu_scores

def compute_rouge(predictions: List[str], 
                 references: List[str],
                 rouge_types: List[str] = ['rouge1', 'rouge2', 'rougeL']) -> Dict[str, float]:
    """Compute ROUGE scores between predictions and references.
    
    Args:
        predictions: List of predicted sentences
        references: List of reference sentences
        rouge_types: Types of ROUGE to compute
        
    Returns:
        Dictionary containing ROUGE scores
    """
    if len(predictions) != len(references):
        raise ValueError("Number of predictions and references must match")
    
    def tokenize(text: str) -> List[str]:
        """Simple tokenization."""
        return re.findall(r'\w+', text.lower())
    
    def get_ngrams(tokens: List[str], n: int) -> set:
        """Get n-grams from tokens."""
        if len(tokens) < n:
            return set()
        return set(tuple(tokens[i:i+n]) for i in range(len(tokens) - n + 1))
    
    def lcs_length(seq1: List[str], seq2: List[str]) -> int:
        """Compute longest common subsequence length."""
        m, n = len(seq1), len(seq2)
        dp = [[0] * (n + 1) for _ in range(m + 1)]
        
        for i in range(1, m + 1):
            for j in range(1, n + 1):
                if seq1[i-1] == seq2[j-1]:
                    dp[i][j] = dp[i-1][j-1] + 1
                else:
                    dp[i][j] = max(dp[i-1][j], dp[i][j-1])
        
        return dp[m][n]
    
    rouge_scores = {}
    
    for rouge_type in rouge_types:
        total_precision = 0.0
        total_recall = 0.0
        total_f1 = 0.0
        
        for pred, ref in zip(predictions, references):
            pred_tokens = tokenize(pred)
            ref_tokens = tokenize(ref)
            
            if rouge_type == 'rouge1':
                pred_ngrams = get_ngrams(pred_tokens, 1)
                ref_ngrams = get_ngrams(ref_tokens, 1)
            elif rouge_type == 'rouge2':
                pred_ngrams = get_ngrams(pred_tokens, 2)
                ref_ngrams = get_ngrams(ref_tokens, 2)
            elif rouge_type == 'rougeL':
                lcs_len = lcs_length(pred_tokens, ref_tokens)
                precision = lcs_len / len(pred_tokens) if pred_tokens else 0.0
                recall = lcs_len / len(ref_tokens) if ref_tokens else 0.0
                f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
                
                total_precision += precision
                total_recall += recall
                total_f1 += f1
                continue
            else:
                continue
            
            # For n-gram based ROUGE
            overlap = len(pred_ngrams & ref_ngrams)
            precision = overlap / len(pred_ngrams) if pred_ngrams else 0.0
            recall = overlap / len(ref_ngrams) if ref_ngrams else 0.0
            f1 = 2 * precision * recall / (precision + recall) if (precision + recall) > 0 else 0.0
            
            total_precision += precision
            total_recall += recall
            total_f1 += f1
        
        n_samples = len(predictions)
        rouge_scores[f'{rouge_type}_precision'] = total_precision / n_samples
        rouge_scores[f'{rouge_type}_recall'] = total_recall / n_samples
        rouge_scores[f'{rouge_type}_f1'] = total_f1 / n_samples
    
    return rouge_scores

def compute_accuracy(predictions: List[str], 
                    references: List[str],
                    exact_match: bool = True) -> Dict[str, float]:
    """Compute accuracy metrics.
    
    Args:
        predictions: List of predicted strings
        references: List of reference strings
        exact_match: Whether to use exact string matching
        
    Returns:
        Dictionary containing accuracy metrics
    """
    if len(predictions) != len(references):
        raise ValueError("Number of predictions and references must match")
    
    if exact_match:
        matches = sum(1 for pred, ref in zip(predictions, references) if pred.strip() == ref.strip())
    else:
        # Token-level accuracy
        def tokenize(text: str) -> List[str]:
            return re.findall(r'\w+', text.lower())
        
        total_tokens = 0
        correct_tokens = 0
        
        for pred, ref in zip(predictions, references):
            pred_tokens = tokenize(pred)
            ref_tokens = tokenize(ref)
            
            # Align tokens and count matches
            min_len = min(len(pred_tokens), len(ref_tokens))
            total_tokens += max(len(pred_tokens), len(ref_tokens))
            correct_tokens += sum(1 for i in range(min_len) if pred_tokens[i] == ref_tokens[i])
        
        token_accuracy = correct_tokens / total_tokens if total_tokens > 0 else 0.0
        return {
            'token_accuracy': token_accuracy,
            'total_tokens': total_tokens,
            'correct_tokens': correct_tokens
        }
    
    accuracy = matches / len(predictions)
    return {
        'exact_match_accuracy': accuracy,
        'total_samples': len(predictions),
        'correct_samples': matches
    }

def compute_loss_metrics(model: torch.nn.Module,
                        dataloader: DataLoader,
                        device: torch.device) -> Dict[str, float]:
    """Compute loss-based metrics.
    
    Args:
        model: The model to evaluate
        dataloader: DataLoader containing evaluation data
        device: Device to run evaluation on
        
    Returns:
        Dictionary containing loss metrics
    """
    model.eval()
    total_loss = 0.0
    total_samples = 0
    
    with torch.no_grad():
        for batch in dataloader:
            input_ids = batch['input_ids'].to(device)
            attention_mask = batch.get('attention_mask', None)
            labels = batch.get('labels', input_ids)
            
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            
            labels = labels.to(device)
            
            # Forward pass
            outputs = model(input_ids, attention_mask=attention_mask, labels=labels)
            loss = outputs.loss if hasattr(outputs, 'loss') else outputs[0]
            
            total_loss += loss.item() * input_ids.size(0)
            total_samples += input_ids.size(0)
    
    avg_loss = total_loss / total_samples if total_samples > 0 else float('inf')
    
    return {
        'eval_loss': avg_loss,
        'total_samples': total_samples
    }

def evaluate_generation(model: torch.nn.Module,
                       tokenizer,
                       prompts: List[str],
                       references: List[str],
                       device: torch.device,
                       max_length: int = 512,
                       num_beams: int = 1,
                       temperature: float = 1.0) -> Dict[str, Any]:
    """Evaluate text generation quality.
    
    Args:
        model: The generation model
        tokenizer: Tokenizer for the model
        prompts: List of input prompts
        references: List of reference outputs
        device: Device to run generation on
        max_length: Maximum generation length
        num_beams: Number of beams for beam search
        temperature: Sampling temperature
        
    Returns:
        Dictionary containing generation metrics
    """
    model.eval()
    predictions = []
    
    with torch.no_grad():
        for prompt in prompts:
            # Tokenize prompt
            inputs = tokenizer(
                prompt,
                return_tensors='pt',
                padding=True,
                truncation=True,
                max_length=max_length // 2
            ).to(device)
            
            # Generate
            outputs = model.generate(
                **inputs,
                max_length=max_length,
                num_beams=num_beams,
                temperature=temperature,
                do_sample=temperature > 0,
                pad_token_id=tokenizer.pad_token_id,
                eos_token_id=tokenizer.eos_token_id
            )
            
            # Decode generated text
            generated_text = tokenizer.decode(
                outputs[0][inputs['input_ids'].shape[1]:],
                skip_special_tokens=True
            )
            predictions.append(generated_text)
    
    # Compute metrics
    metrics = {}
    
    # BLEU scores
    bleu_scores = compute_bleu(predictions, references)
    metrics.update(bleu_scores)
    
    # ROUGE scores
    rouge_scores = compute_rouge(predictions, references)
    metrics.update(rouge_scores)
    
    # Accuracy
    accuracy_scores = compute_accuracy(predictions, references)
    metrics.update(accuracy_scores)
    
    # Add predictions for inspection
    metrics['predictions'] = predictions[:5]  # First 5 for inspection
    metrics['references'] = references[:5]
    
    return metrics

class MetricsCalculator:
    """Helper class for computing various evaluation metrics."""
    
    def __init__(self, tokenizer=None):
        self.tokenizer = tokenizer
        self.metrics_history = []
    
    def compute_all_metrics(self,
                          model: torch.nn.Module,
                          dataloader: DataLoader,
                          device: torch.device,
                          compute_perplexity_flag: bool = True,
                          compute_generation_metrics: bool = False,
                          generation_prompts: Optional[List[str]] = None,
                          generation_references: Optional[List[str]] = None) -> Dict[str, Any]:
        """Compute comprehensive evaluation metrics.
        
        Args:
            model: Model to evaluate
            dataloader: Evaluation data
            device: Device for computation
            compute_perplexity_flag: Whether to compute perplexity
            compute_generation_metrics: Whether to compute generation metrics
            generation_prompts: Prompts for generation evaluation
            generation_references: References for generation evaluation
            
        Returns:
            Dictionary containing all computed metrics
        """
        metrics = {}
        
        # Loss metrics
        loss_metrics = compute_loss_metrics(model, dataloader, device)
        metrics.update(loss_metrics)
        
        # Perplexity
        if compute_perplexity_flag:
            try:
                perplexity = compute_perplexity(model, dataloader, device)
                metrics['perplexity'] = perplexity
            except Exception as e:
                logger.warning(f"Failed to compute perplexity: {e}")
                metrics['perplexity'] = float('inf')
        
        # Generation metrics
        if compute_generation_metrics and generation_prompts and generation_references:
            if self.tokenizer is None:
                logger.warning("Tokenizer required for generation metrics")
            else:
                try:
                    gen_metrics = evaluate_generation(
                        model, self.tokenizer, generation_prompts, 
                        generation_references, device
                    )
                    metrics.update(gen_metrics)
                except Exception as e:
                    logger.warning(f"Failed to compute generation metrics: {e}")
        
        # Store metrics history
        self.metrics_history.append(metrics.copy())
        
        return metrics
    
    def get_metrics_summary(self) -> Dict[str, Any]:
        """Get summary of metrics over time."""
        if not self.metrics_history:
            return {}
        
        summary = {}
        
        # Get all metric keys
        all_keys = set()
        for metrics in self.metrics_history:
            all_keys.update(metrics.keys())
        
        # Compute statistics for numeric metrics
        for key in all_keys:
            values = []
            for metrics in self.metrics_history:
                if key in metrics and isinstance(metrics[key], (int, float)):
                    values.append(metrics[key])
            
            if values:
                summary[f'{key}_mean'] = sum(values) / len(values)
                summary[f'{key}_min'] = min(values)
                summary[f'{key}_max'] = max(values)
                summary[f'{key}_latest'] = values[-1]
        
        return summary