"""Data utilities for MindAI models.

This module provides utility functions for data loading, processing,
and management.
"""

import os
import json
import pickle
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any, Iterator, Tuple

import torch
from torch.utils.data import DataLoader, Dataset, random_split
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def load_dataset(file_path: Union[str, Path],
                file_format: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load dataset from various file formats.
    
    Args:
        file_path: Path to the dataset file
        file_format: File format ('json', 'jsonl', 'txt', 'csv'). Auto-detected if None
        
    Returns:
        List of examples as dictionaries
    """
    return load_dataset_from_file(file_path, file_format)


def load_dataset_from_file(file_path: Union[str, Path],
                          file_format: Optional[str] = None) -> List[Dict[str, Any]]:
    """Load dataset from various file formats.
    
    Args:
        file_path: Path to the dataset file
        file_format: File format ('json', 'jsonl', 'txt', 'csv'). Auto-detected if None
        
    Returns:
        List of examples as dictionaries
    """
    file_path = Path(file_path)
    
    if not file_path.exists():
        raise FileNotFoundError(f"Dataset file not found: {file_path}")
    
    # Auto-detect format if not specified
    if file_format is None:
        file_format = file_path.suffix.lower().lstrip('.')
    
    logger.info(f"Loading dataset from {file_path} (format: {file_format})")
    
    if file_format == 'json':
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            else:
                return [data]
    
    elif file_format == 'jsonl':
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            for line in f:
                line = line.strip()
                if line:
                    data.append(json.loads(line))
        return data
    
    elif file_format == 'txt':
        with open(file_path, 'r', encoding='utf-8') as f:
            lines = f.readlines()
        return [{'text': line.strip()} for line in lines if line.strip()]
    
    elif file_format == 'csv':
        import csv
        data = []
        with open(file_path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            for row in reader:
                data.append(dict(row))
        return data
    
    else:
        raise ValueError(f"Unsupported file format: {file_format}")


def save_dataset_to_file(data: List[Dict[str, Any]],
                        file_path: Union[str, Path],
                        file_format: Optional[str] = None) -> None:
    """Save dataset to file.
    
    Args:
        data: List of examples to save
        file_path: Path to save the dataset
        file_format: File format ('json', 'jsonl'). Auto-detected if None
    """
    file_path = Path(file_path)
    file_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Auto-detect format if not specified
    if file_format is None:
        file_format = file_path.suffix.lower().lstrip('.')
    
    logger.info(f"Saving dataset to {file_path} (format: {file_format})")
    
    if file_format == 'json':
        with open(file_path, 'w', encoding='utf-8') as f:
            json.dump(data, f, indent=2, ensure_ascii=False)
    
    elif file_format == 'jsonl':
        with open(file_path, 'w', encoding='utf-8') as f:
            for example in data:
                f.write(json.dumps(example, ensure_ascii=False) + '\n')
    
    else:
        raise ValueError(f"Unsupported file format: {file_format}")


def split_dataset(dataset: Union[Dataset, List[Dict[str, Any]]],
                 train_ratio: float = 0.8,
                 val_ratio: float = 0.1,
                 test_ratio: float = 0.1,
                 seed: int = 42) -> Tuple[Dataset, ...]:
    """Split dataset into train/validation/test sets.
    
    Args:
        dataset: Dataset to split
        train_ratio: Ratio for training set
        val_ratio: Ratio for validation set
        test_ratio: Ratio for test set
        seed: Random seed for reproducibility
        
    Returns:
        Tuple of (train_dataset, val_dataset, test_dataset)
    """
    if abs(train_ratio + val_ratio + test_ratio - 1.0) > 1e-6:
        raise ValueError("Split ratios must sum to 1.0")
    
    if isinstance(dataset, list):
        from .datasets import TextDataset
        dataset = TextDataset(dataset)
    
    total_size = len(dataset)
    train_size = int(train_ratio * total_size)
    val_size = int(val_ratio * total_size)
    test_size = total_size - train_size - val_size
    
    # Set seed for reproducibility
    torch.manual_seed(seed)
    
    train_dataset, val_dataset, test_dataset = random_split(
        dataset, [train_size, val_size, test_size]
    )
    
    logger.info(f"Split dataset: train={len(train_dataset)}, val={len(val_dataset)}, test={len(test_dataset)}")
    
    return train_dataset, val_dataset, test_dataset


def create_dataloader(dataset: Dataset,
                     batch_size: int = 32,
                     shuffle: bool = True,
                     num_workers: int = 0,
                     collate_fn: Optional[callable] = None,
                     pin_memory: bool = True,
                     drop_last: bool = False) -> DataLoader:
    """Create a DataLoader with common settings.
    
    Args:
        dataset: Dataset to load
        batch_size: Batch size
        shuffle: Whether to shuffle data
        num_workers: Number of worker processes
        collate_fn: Custom collate function
        pin_memory: Whether to pin memory
        drop_last: Whether to drop last incomplete batch
        
    Returns:
        DataLoader instance
    """
    return DataLoader(
        dataset=dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        collate_fn=collate_fn,
        pin_memory=pin_memory and torch.cuda.is_available(),
        drop_last=drop_last
    )


def get_dataset_info(dataset: Union[Dataset, List[Dict[str, Any]]],
                    tokenizer: Optional[PreTrainedTokenizer] = None,
                    text_column: str = "text") -> Dict[str, Any]:
    """Get information about a dataset.
    
    Args:
        dataset: Dataset to analyze
        tokenizer: Optional tokenizer for token-based stats
        text_column: Name of the text column
        
    Returns:
        Dictionary containing dataset information
    """
    return get_dataset_stats(dataset, tokenizer, text_column)


def get_dataset_stats(dataset: Union[Dataset, List[Dict[str, Any]]],
                     tokenizer: Optional[PreTrainedTokenizer] = None,
                     text_column: str = "text") -> Dict[str, Any]:
    """Get statistics about a dataset.
    
    Args:
        dataset: Dataset to analyze
        tokenizer: Optional tokenizer for token-based stats
        text_column: Name of the text column
        
    Returns:
        Dictionary containing dataset statistics
    """
    if isinstance(dataset, Dataset):
        # Convert to list for analysis
        data = [dataset[i] for i in range(len(dataset))]
    else:
        data = dataset
    
    stats = {
        'total_examples': len(data),
        'columns': list(data[0].keys()) if data else [],
    }
    
    if text_column in stats['columns']:
        texts = [example[text_column] for example in data]
        
        # Character-based stats
        char_lengths = [len(text) for text in texts]
        stats.update({
            'avg_char_length': sum(char_lengths) / len(char_lengths),
            'min_char_length': min(char_lengths),
            'max_char_length': max(char_lengths),
        })
        
        # Token-based stats if tokenizer provided
        if tokenizer is not None:
            token_lengths = [len(tokenizer.encode(text)) for text in texts]
            stats.update({
                'avg_token_length': sum(token_lengths) / len(token_lengths),
                'min_token_length': min(token_lengths),
                'max_token_length': max(token_lengths),
            })
    
    return stats


def cache_dataset(dataset: Union[Dataset, List[Dict[str, Any]]],
                 cache_path: Union[str, Path],
                 overwrite: bool = False) -> None:
    """Cache dataset to disk for faster loading.
    
    Args:
        dataset: Dataset to cache
        cache_path: Path to save the cache
        overwrite: Whether to overwrite existing cache
    """
    cache_path = Path(cache_path)
    
    if cache_path.exists() and not overwrite:
        logger.warning(f"Cache already exists at {cache_path}. Use overwrite=True to replace.")
        return
    
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    
    # Convert dataset to list if needed
    if isinstance(dataset, Dataset):
        data = [dataset[i] for i in range(len(dataset))]
    else:
        data = dataset
    
    with open(cache_path, 'wb') as f:
        pickle.dump(data, f)
    
    logger.info(f"Cached dataset to {cache_path}")


def load_cached_dataset(cache_path: Union[str, Path]) -> List[Dict[str, Any]]:
    """Load cached dataset from disk.
    
    Args:
        cache_path: Path to the cached dataset
        
    Returns:
        Loaded dataset
    """
    cache_path = Path(cache_path)
    
    if not cache_path.exists():
        raise FileNotFoundError(f"Cache file not found: {cache_path}")
    
    with open(cache_path, 'rb') as f:
        data = pickle.load(f)
    
    logger.info(f"Loaded cached dataset from {cache_path}")
    return data


def batch_iterator(data: List[Any], batch_size: int) -> Iterator[List[Any]]:
    """Create batches from a list of data.
    
    Args:
        data: List of data items
        batch_size: Size of each batch
        
    Yields:
        Batches of data
    """
    for i in range(0, len(data), batch_size):
        yield data[i:i + batch_size]


def merge_datasets(*datasets: Union[Dataset, List[Dict[str, Any]]]) -> List[Dict[str, Any]]:
    """Merge multiple datasets into one.
    
    Args:
        *datasets: Datasets to merge
        
    Returns:
        Merged dataset as list
    """
    merged_data = []
    
    for dataset in datasets:
        if isinstance(dataset, Dataset):
            data = [dataset[i] for i in range(len(dataset))]
        else:
            data = dataset
        
        merged_data.extend(data)
    
    logger.info(f"Merged {len(datasets)} datasets into {len(merged_data)} examples")
    return merged_data


def sample_dataset(dataset: Union[Dataset, List[Dict[str, Any]]],
                  n_samples: int,
                  seed: int = 42) -> List[Dict[str, Any]]:
    """Sample n examples from a dataset.
    
    Args:
        dataset: Dataset to sample from
        n_samples: Number of samples to take
        seed: Random seed for reproducibility
        
    Returns:
        Sampled examples
    """
    if isinstance(dataset, Dataset):
        data = [dataset[i] for i in range(len(dataset))]
    else:
        data = dataset
    
    if n_samples >= len(data):
        return data
    
    import random
    random.seed(seed)
    
    sampled_data = random.sample(data, n_samples)
    logger.info(f"Sampled {n_samples} examples from {len(data)} total examples")
    
    return sampled_data


def validate_dataset_format(data: List[Dict[str, Any]],
                          required_columns: List[str],
                          optional_columns: Optional[List[str]] = None) -> bool:
    """Validate dataset format.
    
    Args:
        data: Dataset to validate
        required_columns: List of required column names
        optional_columns: List of optional column names
        
    Returns:
        True if valid, raises ValueError if invalid
    """
    if not data:
        raise ValueError("Dataset is empty")
    
    # Check if all examples have required columns
    for i, example in enumerate(data):
        if not isinstance(example, dict):
            raise ValueError(f"Example {i} is not a dictionary")
        
        missing_columns = set(required_columns) - set(example.keys())
        if missing_columns:
            raise ValueError(f"Example {i} missing required columns: {missing_columns}")
    
    logger.info(f"Dataset validation passed for {len(data)} examples")
    return True