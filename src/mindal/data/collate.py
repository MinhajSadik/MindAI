"""Data collation functions for MindAI models.

This module provides custom collate functions for different types of
training data including language modeling, conversation, and instruction data.
"""

import logging
from typing import Dict, List, Optional, Union, Any

import torch
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


class DataCollatorForLanguageModeling:
    """Data collator for causal language modeling.
    
    This collator handles batching and padding for language modeling tasks.
    """
    
    def __init__(self,
                 tokenizer: PreTrainedTokenizer,
                 mlm: bool = False,
                 mlm_probability: float = 0.15,
                 pad_to_multiple_of: Optional[int] = None,
                 return_tensors: str = "pt"):
        
        self.tokenizer = tokenizer
        self.mlm = mlm
        self.mlm_probability = mlm_probability
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors
    
    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        # Handle different input formats
        if isinstance(examples[0], dict):
            batch = self._collate_dict_examples(examples)
        else:
            batch = self._collate_tensor_examples(examples)
        
        # Apply MLM if specified
        if self.mlm:
            batch = self._apply_mlm(batch)
        
        return batch
    
    def _collate_dict_examples(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        """Collate examples that are dictionaries."""
        batch = {}
        
        # Get all keys from first example
        keys = examples[0].keys()
        
        for key in keys:
            if key in ['input_ids', 'attention_mask', 'labels']:
                # Stack tensors
                tensors = [example[key] for example in examples]
                
                # Pad sequences
                if key == 'input_ids' or key == 'labels':
                    batch[key] = self._pad_sequences(tensors, self.tokenizer.pad_token_id)
                else:  # attention_mask
                    batch[key] = self._pad_sequences(tensors, 0)
            else:
                # Keep other fields as lists
                batch[key] = [example[key] for example in examples]
        
        return batch
    
    def _collate_tensor_examples(self, examples: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Collate examples that are tensors."""
        # Pad sequences
        input_ids = self._pad_sequences(examples, self.tokenizer.pad_token_id)
        
        # Create attention mask
        attention_mask = (input_ids != self.tokenizer.pad_token_id).long()
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': input_ids.clone()
        }
    
    def _pad_sequences(self, sequences: List[torch.Tensor], pad_value: int) -> torch.Tensor:
        """Pad sequences to the same length."""
        # Find max length
        max_length = max(len(seq) for seq in sequences)
        
        # Adjust for pad_to_multiple_of
        if self.pad_to_multiple_of is not None:
            max_length = ((max_length + self.pad_to_multiple_of - 1) // 
                         self.pad_to_multiple_of * self.pad_to_multiple_of)
        
        # Pad sequences
        padded_sequences = []
        for seq in sequences:
            if len(seq) < max_length:
                padding = torch.full((max_length - len(seq),), pad_value, dtype=seq.dtype)
                padded_seq = torch.cat([seq, padding])
            else:
                padded_seq = seq[:max_length]
            padded_sequences.append(padded_seq)
        
        return torch.stack(padded_sequences)
    
    def _apply_mlm(self, batch: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        """Apply masked language modeling."""
        input_ids = batch['input_ids'].clone()
        labels = batch['input_ids'].clone()
        
        # Create random mask
        probability_matrix = torch.full(input_ids.shape, self.mlm_probability)
        
        # Don't mask special tokens
        special_tokens_mask = (
            (input_ids == self.tokenizer.pad_token_id) |
            (input_ids == self.tokenizer.cls_token_id) |
            (input_ids == self.tokenizer.sep_token_id)
        )
        probability_matrix.masked_fill_(special_tokens_mask, value=0.0)
        
        masked_indices = torch.bernoulli(probability_matrix).bool()
        labels[~masked_indices] = -100  # Only compute loss on masked tokens
        
        # 80% of the time, replace with [MASK]
        indices_replaced = torch.bernoulli(torch.full(input_ids.shape, 0.8)).bool() & masked_indices
        input_ids[indices_replaced] = self.tokenizer.mask_token_id
        
        # 10% of the time, replace with random token
        indices_random = torch.bernoulli(torch.full(input_ids.shape, 0.5)).bool() & masked_indices & ~indices_replaced
        random_words = torch.randint(len(self.tokenizer), input_ids.shape, dtype=torch.long)
        input_ids[indices_random] = random_words[indices_random]
        
        batch['input_ids'] = input_ids
        batch['labels'] = labels
        
        return batch


class DataCollatorForConversation:
    """Data collator for conversation data."""
    
    def __init__(self,
                 tokenizer: PreTrainedTokenizer,
                 pad_to_multiple_of: Optional[int] = None,
                 return_tensors: str = "pt"):
        
        self.tokenizer = tokenizer
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors
    
    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = {}
        
        # Get all keys from first example
        keys = examples[0].keys()
        
        for key in keys:
            if key in ['input_ids', 'attention_mask', 'labels']:
                tensors = [example[key] for example in examples]
                
                if key == 'input_ids' or key == 'labels':
                    batch[key] = self._pad_sequences(tensors, self.tokenizer.pad_token_id)
                else:  # attention_mask
                    batch[key] = self._pad_sequences(tensors, 0)
            else:
                batch[key] = [example[key] for example in examples]
        
        return batch
    
    def _pad_sequences(self, sequences: List[torch.Tensor], pad_value: int) -> torch.Tensor:
        """Pad sequences to the same length."""
        max_length = max(len(seq) for seq in sequences)
        
        if self.pad_to_multiple_of is not None:
            max_length = ((max_length + self.pad_to_multiple_of - 1) // 
                         self.pad_to_multiple_of * self.pad_to_multiple_of)
        
        padded_sequences = []
        for seq in sequences:
            if len(seq) < max_length:
                padding = torch.full((max_length - len(seq),), pad_value, dtype=seq.dtype)
                padded_seq = torch.cat([seq, padding])
            else:
                padded_seq = seq[:max_length]
            padded_sequences.append(padded_seq)
        
        return torch.stack(padded_sequences)


class DataCollatorForInstruction:
    """Data collator for instruction-following data."""
    
    def __init__(self,
                 tokenizer: PreTrainedTokenizer,
                 ignore_instruction_loss: bool = True,
                 instruction_template: str = "Instruction: {instruction}\nResponse: {response}",
                 pad_to_multiple_of: Optional[int] = None,
                 return_tensors: str = "pt"):
        
        self.tokenizer = tokenizer
        self.ignore_instruction_loss = ignore_instruction_loss
        self.instruction_template = instruction_template
        self.pad_to_multiple_of = pad_to_multiple_of
        self.return_tensors = return_tensors
    
    def __call__(self, examples: List[Dict[str, Any]]) -> Dict[str, torch.Tensor]:
        batch = {}
        
        # Process examples
        processed_examples = []
        for example in examples:
            if 'instruction' in example and 'response' in example:
                processed_example = self._process_instruction_example(example)
            else:
                processed_example = example
            processed_examples.append(processed_example)
        
        # Collate processed examples
        keys = processed_examples[0].keys()
        
        for key in keys:
            if key in ['input_ids', 'attention_mask', 'labels']:
                tensors = [example[key] for example in processed_examples]
                
                if key == 'input_ids' or key == 'labels':
                    batch[key] = self._pad_sequences(tensors, self.tokenizer.pad_token_id)
                else:  # attention_mask
                    batch[key] = self._pad_sequences(tensors, 0)
            else:
                batch[key] = [example[key] for example in processed_examples]
        
        return batch
    
    def _process_instruction_example(self, example: Dict[str, Any]) -> Dict[str, torch.Tensor]:
        """Process instruction example to create proper labels."""
        instruction = example['instruction']
        response = example['response']
        
        # Format full text
        full_text = self.instruction_template.format(
            instruction=instruction,
            response=response
        )
        
        # Tokenize full text
        encoding = self.tokenizer(
            full_text,
            truncation=True,
            return_tensors='pt'
        )
        
        input_ids = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()
        
        # Create labels
        labels = input_ids.clone()
        
        if self.ignore_instruction_loss:
            # Find where response starts
            instruction_part = self.instruction_template.split('{response}')[0].format(instruction=instruction)
            instruction_encoding = self.tokenizer(instruction_part, return_tensors='pt')
            instruction_length = len(instruction_encoding['input_ids'].squeeze())
            
            # Mask instruction part in labels
            labels[:instruction_length] = -100
        
        return {
            'input_ids': input_ids,
            'attention_mask': attention_mask,
            'labels': labels
        }
    
    def _pad_sequences(self, sequences: List[torch.Tensor], pad_value: int) -> torch.Tensor:
        """Pad sequences to the same length."""
        max_length = max(len(seq) for seq in sequences)
        
        if self.pad_to_multiple_of is not None:
            max_length = ((max_length + self.pad_to_multiple_of - 1) // 
                         self.pad_to_multiple_of * self.pad_to_multiple_of)
        
        padded_sequences = []
        for seq in sequences:
            if len(seq) < max_length:
                if pad_value == -100:  # For labels
                    padding = torch.full((max_length - len(seq),), -100, dtype=seq.dtype)
                else:
                    padding = torch.full((max_length - len(seq),), pad_value, dtype=seq.dtype)
                padded_seq = torch.cat([seq, padding])
            else:
                padded_seq = seq[:max_length]
            padded_sequences.append(padded_seq)
        
        return torch.stack(padded_sequences)