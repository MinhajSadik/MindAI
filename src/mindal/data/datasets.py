"""Dataset implementations for MindAI models.

This module provides various dataset classes for different training tasks
including text generation, conversation, and instruction following.
"""

import json
import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import torch
from torch.utils.data import Dataset
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class TextDataset(Dataset):
    """Basic text dataset for language modeling."""
    
    def __init__(self,
                 data_path: Union[str, Path],
                 tokenizer: PreTrainedTokenizer,
                 max_length: int = 512,
                 text_column: str = "text"):
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.text_column = text_column
        
        self.data = self._load_data()
        logger.info(f"Loaded {len(self.data)} examples from {self.data_path}")
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load data from file."""
        data = []
        
        if self.data_path.suffix == '.jsonl':
            with open(self.data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data.append(json.loads(line.strip()))
        elif self.data_path.suffix == '.json':
            with open(self.data_path, 'r', encoding='utf-8') as f:
                data = json.load(f)
        elif self.data_path.suffix == '.txt':
            with open(self.data_path, 'r', encoding='utf-8') as f:
                for line in f:
                    data.append({self.text_column: line.strip()})
        else:
            raise ValueError(f"Unsupported file format: {self.data_path.suffix}")
        
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        text = item[self.text_column]
        
        # Tokenize text
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone()
        }


class ConversationDataset(Dataset):
    """Dataset for conversation/chat data."""
    
    def __init__(self,
                 data_path: Union[str, Path],
                 tokenizer: PreTrainedTokenizer,
                 max_length: int = 512,
                 system_message: Optional[str] = None):
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.system_message = system_message
        
        self.data = self._load_data()
        logger.info(f"Loaded {len(self.data)} conversations from {self.data_path}")
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load conversation data."""
        with open(self.data_path, 'r', encoding='utf-8') as f:
            if self.data_path.suffix == '.jsonl':
                data = [json.loads(line.strip()) for line in f]
            else:
                data = json.load(f)
        
        return data
    
    def _format_conversation(self, conversation: List[Dict[str, str]]) -> str:
        """Format conversation into a single string."""
        formatted = ""
        
        if self.system_message:
            formatted += f"System: {self.system_message}\n"
        
        for turn in conversation:
            role = turn.get('role', 'user')
            content = turn.get('content', '')
            formatted += f"{role.capitalize()}: {content}\n"
        
        return formatted.strip()
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        if 'conversation' in item:
            text = self._format_conversation(item['conversation'])
        elif 'messages' in item:
            text = self._format_conversation(item['messages'])
        else:
            text = item.get('text', '')
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone()
        }


class InstructionDataset(Dataset):
    """Dataset for instruction-following tasks."""
    
    def __init__(self,
                 data_path: Union[str, Path],
                 tokenizer: PreTrainedTokenizer,
                 max_length: int = 512,
                 instruction_template: str = "Instruction: {instruction}\nResponse: {response}"):
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.instruction_template = instruction_template
        
        self.data = self._load_data()
        logger.info(f"Loaded {len(self.data)} instruction examples from {self.data_path}")
    
    def _load_data(self) -> List[Dict[str, Any]]:
        """Load instruction data."""
        with open(self.data_path, 'r', encoding='utf-8') as f:
            if self.data_path.suffix == '.jsonl':
                data = [json.loads(line.strip()) for line in f]
            else:
                data = json.load(f)
        
        return data
    
    def __len__(self) -> int:
        return len(self.data)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        item = self.data[idx]
        
        instruction = item.get('instruction', '')
        response = item.get('response', item.get('output', ''))
        
        # Format using template
        text = self.instruction_template.format(
            instruction=instruction,
            response=response
        )
        
        # Tokenize
        encoding = self.tokenizer(
            text,
            truncation=True,
            padding='max_length',
            max_length=self.max_length,
            return_tensors='pt'
        )
        
        return {
            'input_ids': encoding['input_ids'].squeeze(),
            'attention_mask': encoding['attention_mask'].squeeze(),
            'labels': encoding['input_ids'].squeeze().clone()
        }


class PretrainingDataset(Dataset):
    """Dataset for pretraining on large text corpora."""
    
    def __init__(self,
                 data_path: Union[str, Path],
                 tokenizer: PreTrainedTokenizer,
                 max_length: int = 512,
                 stride: int = 256):
        self.data_path = Path(data_path)
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.stride = stride
        
        self.examples = self._prepare_examples()
        logger.info(f"Prepared {len(self.examples)} training examples")
    
    def _prepare_examples(self) -> List[torch.Tensor]:
        """Prepare tokenized examples with sliding window."""
        examples = []
        
        # Read all text
        with open(self.data_path, 'r', encoding='utf-8') as f:
            if self.data_path.suffix == '.txt':
                text = f.read()
            else:
                # Assume JSONL with text field
                texts = []
                for line in f:
                    data = json.loads(line.strip())
                    texts.append(data.get('text', ''))
                text = '\n'.join(texts)
        
        # Tokenize entire text
        tokens = self.tokenizer(text, return_tensors='pt')['input_ids'].squeeze()
        
        # Create sliding window examples
        for i in range(0, len(tokens) - self.max_length + 1, self.stride):
            example = tokens[i:i + self.max_length]
            examples.append(example)
        
        return examples
    
    def __len__(self) -> int:
        return len(self.examples)
    
    def __getitem__(self, idx: int) -> Dict[str, torch.Tensor]:
        input_ids = self.examples[idx]
        
        return {
            'input_ids': input_ids,
            'attention_mask': torch.ones_like(input_ids),
            'labels': input_ids.clone()
        }