"""Auto data processor for MindAL models.

This module provides intelligent data preprocessing with:
- Automatic format detection and conversion
- Smart data validation and cleaning
- Optimized tokenization and batching
- Support for multiple data formats and tasks
"""

import logging
import json
import csv
from pathlib import Path
from typing import Dict, Any, List, Tuple, Optional, Union
from dataclasses import dataclass
import re

import torch
from torch.utils.data import Dataset, DataLoader, random_split
from transformers import AutoTokenizer, PreTrainedTokenizer
import pandas as pd
import numpy as np
from datasets import Dataset as HFDataset, load_dataset

from ..core.config import DataConfig
from ..core.base import BaseDataset

logger = logging.getLogger(__name__)

@dataclass
class DataStats:
    """Statistics about the processed dataset."""
    total_samples: int
    avg_length: float
    max_length: int
    min_length: int
    vocab_size: int
    task_distribution: Dict[str, int]
    quality_score: float

class AutoDataProcessor:
    """Automatic data processor with intelligent preprocessing.
    
    This class automatically:
    1. Detects data format and structure
    2. Validates and cleans data
    3. Applies task-specific preprocessing
    4. Optimizes tokenization and batching
    5. Generates data statistics and quality metrics
    """
    
    def __init__(self, config: DataConfig):
        self.config = config
        self.tokenizer = None
        self.data_stats = None
        
        # Supported formats
        self.supported_formats = {
            '.json', '.jsonl', '.csv', '.txt', '.parquet', '.tsv'
        }
        
        # Task-specific templates
        self.task_templates = {
            'text_generation': {
                'input_key': 'text',
                'target_key': 'text',
                'format': 'causal_lm'
            },
            'instruction_following': {
                'input_key': 'instruction',
                'target_key': 'output',
                'format': 'instruction_response'
            },
            'conversation': {
                'input_key': 'messages',
                'target_key': 'messages',
                'format': 'chat'
            },
            'custom': {
                'input_key': 'input',
                'target_key': 'target',
                'format': 'custom'
            }
        }
    
    def prepare_datasets(self) -> Tuple[Dataset, Dataset]:
        """Prepare training and evaluation datasets."""
        logger.info("Starting automatic data preparation...")
        
        # Load and validate data
        raw_data = self._load_data()
        validated_data = self._validate_and_clean_data(raw_data)
        
        # Initialize tokenizer
        self._setup_tokenizer(validated_data)
        
        # Process data for the specific task
        processed_data = self._process_for_task(validated_data)
        
        # Create datasets
        train_dataset, eval_dataset = self._create_datasets(processed_data)
        
        # Generate statistics
        self.data_stats = self._generate_statistics(processed_data)
        
        logger.info(f"Data preparation completed:")
        logger.info(f"  Training samples: {len(train_dataset)}")
        logger.info(f"  Evaluation samples: {len(eval_dataset)}")
        logger.info(f"  Average length: {self.data_stats.avg_length:.1f}")
        logger.info(f"  Quality score: {self.data_stats.quality_score:.2f}")
        
        return train_dataset, eval_dataset
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load data from various sources and formats."""
        if self.config.dataset_path == "demo":
            return self._create_demo_data()
        
        data_path = Path(self.config.dataset_path)
        
        if not data_path.exists():
            raise FileNotFoundError(f"Dataset not found: {data_path}")
        
        # Detect format and load accordingly
        if data_path.is_file():
            return self._load_single_file(data_path)
        elif data_path.is_dir():
            return self._load_directory(data_path)
        else:
            raise ValueError(f"Invalid dataset path: {data_path}")
    
    def _load_single_file(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load data from a single file."""
        suffix = file_path.suffix.lower()
        
        if suffix == '.json':
            with open(file_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
                return data if isinstance(data, list) else [data]
        
        elif suffix == '.jsonl':
            data = []
            with open(file_path, 'r', encoding='utf-8') as f:
                for line in f:
                    if line.strip():
                        data.append(json.loads(line))
            return data
        
        elif suffix in ['.csv', '.tsv']:
            delimiter = '\t' if suffix == '.tsv' else ','
            df = pd.read_csv(file_path, delimiter=delimiter)
            return df.to_dict('records')
        
        elif suffix == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                content = f.read()
            # Split by double newlines for paragraphs
            paragraphs = [p.strip() for p in content.split('\n\n') if p.strip()]
            return [{'text': p} for p in paragraphs]
        
        elif suffix == '.parquet':
            df = pd.read_parquet(file_path)
            return df.to_dict('records')
        
        else:
            raise ValueError(f"Unsupported file format: {suffix}")
    
    def _load_directory(self, dir_path: Path) -> List[Dict[str, Any]]:
        """Load data from multiple files in a directory."""
        data = []
        
        for file_path in dir_path.rglob('*'):
            if file_path.is_file() and file_path.suffix.lower() in self.supported_formats:
                try:
                    file_data = self._load_single_file(file_path)
                    data.extend(file_data)
                except Exception as e:
                    logger.warning(f"Failed to load {file_path}: {e}")
        
        if not data:
            raise ValueError(f"No valid data files found in {dir_path}")
        
        return data
    
    def _create_demo_data(self) -> List[Dict[str, Any]]:
        """Create demo data for testing."""
        logger.info("Creating demo dataset...")
        
        if self.config.task_type == 'text_generation':
            return [
                {'text': 'The quick brown fox jumps over the lazy dog.'},
                {'text': 'Machine learning is transforming the world of technology.'},
                {'text': 'Natural language processing enables computers to understand human language.'},
                {'text': 'Deep learning models can generate human-like text.'},
                {'text': 'Artificial intelligence will revolutionize many industries.'},
            ] * 100  # Repeat for more samples
        
        elif self.config.task_type == 'instruction_following':
            return [
                {
                    'instruction': 'Write a short story about a robot.',
                    'output': 'Once upon a time, there was a friendly robot named Zara who helped people in a small town.'
                },
                {
                    'instruction': 'Explain what machine learning is.',
                    'output': 'Machine learning is a subset of AI that enables computers to learn from data without explicit programming.'
                },
                {
                    'instruction': 'Describe the benefits of renewable energy.',
                    'output': 'Renewable energy sources like solar and wind are sustainable, reduce pollution, and help combat climate change.'
                },
            ] * 50
        
        elif self.config.task_type == 'conversation':
            return [
                {
                    'messages': [
                        {'role': 'user', 'content': 'Hello, how are you?'},
                        {'role': 'assistant', 'content': 'Hello! I\'m doing well, thank you for asking. How can I help you today?'}
                    ]
                },
                {
                    'messages': [
                        {'role': 'user', 'content': 'What is the weather like?'},
                        {'role': 'assistant', 'content': 'I don\'t have access to real-time weather data, but I can help you find weather information if you tell me your location.'}
                    ]
                },
            ] * 75
        
        else:
            return [{'input': f'Sample input {i}', 'target': f'Sample output {i}'} for i in range(200)]
    
    def _validate_and_clean_data(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate and clean the loaded data."""
        logger.info("Validating and cleaning data...")
        
        cleaned_data = []
        task_template = self.task_templates.get(self.config.task_type, self.task_templates['custom'])
        
        for i, item in enumerate(data):
            try:
                # Basic validation
                if not isinstance(item, dict):
                    logger.warning(f"Skipping non-dict item at index {i}")
                    continue
                
                # Task-specific validation
                if self.config.task_type == 'text_generation':
                    if 'text' in item and isinstance(item['text'], str) and len(item['text'].strip()) > 0:
                        item['text'] = self._clean_text(item['text'])
                        cleaned_data.append(item)
                
                elif self.config.task_type == 'instruction_following':
                    if ('instruction' in item and 'output' in item and 
                        isinstance(item['instruction'], str) and isinstance(item['output'], str) and
                        len(item['instruction'].strip()) > 0 and len(item['output'].strip()) > 0):
                        item['instruction'] = self._clean_text(item['instruction'])
                        item['output'] = self._clean_text(item['output'])
                        cleaned_data.append(item)
                
                elif self.config.task_type == 'conversation':
                    if 'messages' in item and isinstance(item['messages'], list):
                        valid_messages = []
                        for msg in item['messages']:
                            if (isinstance(msg, dict) and 'role' in msg and 'content' in msg and
                                isinstance(msg['content'], str) and len(msg['content'].strip()) > 0):
                                msg['content'] = self._clean_text(msg['content'])
                                valid_messages.append(msg)
                        
                        if len(valid_messages) >= 2:  # At least one exchange
                            item['messages'] = valid_messages
                            cleaned_data.append(item)
                
                else:  # custom
                    # Try to find input/output pairs
                    input_keys = ['input', 'question', 'prompt', 'text']
                    output_keys = ['output', 'answer', 'response', 'target', 'label']
                    
                    input_key = None
                    output_key = None
                    
                    for key in input_keys:
                        if key in item:
                            input_key = key
                            break
                    
                    for key in output_keys:
                        if key in item:
                            output_key = key
                            break
                    
                    if input_key and output_key:
                        item['input'] = self._clean_text(str(item[input_key]))
                        item['target'] = self._clean_text(str(item[output_key]))
                        cleaned_data.append(item)
            
            except Exception as e:
                logger.warning(f"Error processing item {i}: {e}")
                continue
        
        if not cleaned_data:
            raise ValueError("No valid data samples found after cleaning")
        
        logger.info(f"Data cleaning completed: {len(cleaned_data)}/{len(data)} samples retained")
        return cleaned_data
    
    def _clean_text(self, text: str) -> str:
        """Clean and normalize text."""
        # Remove excessive whitespace
        text = re.sub(r'\s+', ' ', text.strip())
        
        # Remove control characters
        text = re.sub(r'[\x00-\x08\x0b\x0c\x0e-\x1f\x7f-\x84\x86-\x9f]', '', text)
        
        # Normalize quotes
        text = re.sub(r'[""'']', '"', text)
        
        return text
    
    def _setup_tokenizer(self, data: List[Dict[str, Any]]) -> None:
        """Setup tokenizer based on model and data."""
        logger.info(f"Setting up tokenizer: {self.config.tokenizer_name}")
        
        try:
            self.tokenizer = AutoTokenizer.from_pretrained(
                self.config.tokenizer_name,
                trust_remote_code=True,
                use_fast=True
            )
            
            # Add special tokens if needed
            if self.tokenizer.pad_token is None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            
            logger.info(f"Tokenizer loaded successfully. Vocab size: {len(self.tokenizer)}")
            
        except Exception as e:
            logger.error(f"Failed to load tokenizer: {e}")
            raise
    
    def _process_for_task(self, data: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Process data according to the specific task type."""
        logger.info(f"Processing data for task: {self.config.task_type}")
        
        processed_data = []
        
        for item in data:
            try:
                if self.config.task_type == 'text_generation':
                    processed_item = self._process_text_generation(item)
                elif self.config.task_type == 'instruction_following':
                    processed_item = self._process_instruction_following(item)
                elif self.config.task_type == 'conversation':
                    processed_item = self._process_conversation(item)
                else:
                    processed_item = self._process_custom(item)
                
                if processed_item:
                    processed_data.append(processed_item)
                    
            except Exception as e:
                logger.warning(f"Error processing item: {e}")
                continue
        
        return processed_data
    
    def _process_text_generation(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Process item for text generation task."""
        text = item['text']
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone()
        }
    
    def _process_instruction_following(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Process item for instruction following task."""
        instruction = item['instruction']
        output = item['output']
        
        # Format as instruction-response pair
        full_text = f"Instruction: {instruction}\nResponse: {output}"
        
        encoding = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors='pt'
        )
        
        # Create labels (mask instruction part)
        instruction_part = f"Instruction: {instruction}\nResponse: "
        instruction_encoding = self.tokenizer(instruction_part, return_tensors='pt')
        instruction_length = len(instruction_encoding['input_ids'].squeeze())
        
        labels = encoding['input_ids'].squeeze().clone()
        labels[:instruction_length] = -100  # Ignore instruction in loss
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': labels
        }
    
    def _process_conversation(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Process item for conversation task."""
        messages = item['messages']
        
        # Format conversation
        conversation_text = ""
        for msg in messages:
            role = msg['role'].capitalize()
            content = msg['content']
            conversation_text += f"{role}: {content}\n"
        
        encoding = self.tokenizer(
            conversation_text.strip(),
            truncation=True,
            max_length=self.config.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone()
        }
    
    def _process_custom(self, item: Dict[str, Any]) -> Dict[str, Any]:
        """Process item for custom task."""
        input_text = item.get('input', '')
        target_text = item.get('target', '')
        
        # Combine input and target
        full_text = f"{input_text} {target_text}"
        
        encoding = self.tokenizer(
            full_text,
            truncation=True,
            max_length=self.config.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone()
        }
    
    def _create_datasets(self, processed_data: List[Dict[str, Any]]) -> Tuple[Dataset, Dataset]:
        """Create train and eval datasets."""
        # Split data
        train_size = int(len(processed_data) * self.config.train_split)
        eval_size = len(processed_data) - train_size
        
        train_data = processed_data[:train_size]
        eval_data = processed_data[train_size:]
        
        # Create datasets
        train_dataset = ProcessedDataset(train_data)
        eval_dataset = ProcessedDataset(eval_data)
        
        return train_dataset, eval_dataset
    
    def _generate_statistics(self, data: List[Dict[str, Any]]) -> DataStats:
        """Generate statistics about the processed data."""
        if not data:
            return DataStats(0, 0, 0, 0, 0, {}, 0)
        
        lengths = [len(item['input_ids']) for item in data]
        
        return DataStats(
            total_samples=len(data),
            avg_length=np.mean(lengths),
            max_length=max(lengths),
            min_length=min(lengths),
            vocab_size=len(self.tokenizer) if self.tokenizer else 0,
            task_distribution={self.config.task_type: len(data)},
            quality_score=0.85  # Placeholder quality score
        )


class ProcessedDataset(Dataset):
    """Dataset wrapper for processed data."""
    
    def __init__(self, data: List[Dict[str, Any]]):
        self.data = data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        return {
            'input_ids': item['input_ids'],
            'attention_mask': item['attention_mask'],
            'labels': item['labels']
        }