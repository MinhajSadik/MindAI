"""Data preprocessing utilities for MindAI models.

This module provides functions for preprocessing different types of text data
including cleaning, tokenization, and formatting.
"""

import re
import logging
from typing import Dict, List, Optional, Union, Any, Callable

import torch
from transformers import PreTrainedTokenizer

logger = logging.getLogger(__name__)


def preprocess_text(text: str,
                   lowercase: bool = False,
                   remove_extra_whitespace: bool = True,
                   remove_special_chars: bool = False,
                   custom_filters: Optional[List[Callable[[str], str]]] = None) -> str:
    """Preprocess text with various cleaning options.
    
    Args:
        text: Input text to preprocess
        lowercase: Whether to convert to lowercase
        remove_extra_whitespace: Whether to remove extra whitespace
        remove_special_chars: Whether to remove special characters
        custom_filters: List of custom filter functions
        
    Returns:
        Preprocessed text
    """
    if not isinstance(text, str):
        return str(text)
    
    # Remove extra whitespace
    if remove_extra_whitespace:
        text = re.sub(r'\s+', ' ', text).strip()
    
    # Convert to lowercase
    if lowercase:
        text = text.lower()
    
    # Remove special characters (keep alphanumeric and basic punctuation)
    if remove_special_chars:
        text = re.sub(r'[^a-zA-Z0-9\s.,!?;:"\'-]', '', text)
    
    # Apply custom filters
    if custom_filters:
        for filter_func in custom_filters:
            text = filter_func(text)
    
    return text


def tokenize_function(examples: Dict[str, List[str]],
                     tokenizer: PreTrainedTokenizer,
                     text_column: str = "text",
                     max_length: int = 512,
                     truncation: bool = True,
                     padding: Union[bool, str] = False) -> Dict[str, List[List[int]]]:
    """Tokenize examples for training.
    
    Args:
        examples: Dictionary containing text examples
        tokenizer: Tokenizer to use
        text_column: Name of the text column
        max_length: Maximum sequence length
        truncation: Whether to truncate sequences
        padding: Padding strategy
        
    Returns:
        Dictionary containing tokenized examples
    """
    texts = examples[text_column]
    
    # Preprocess texts
    processed_texts = [preprocess_text(text) for text in texts]
    
    # Tokenize
    tokenized = tokenizer(
        processed_texts,
        truncation=truncation,
        padding=padding,
        max_length=max_length,
        return_tensors=None  # Return lists, not tensors
    )
    
    return tokenized


def prepare_conversation_data(examples: Dict[str, List[Any]],
                            tokenizer: PreTrainedTokenizer,
                            max_length: int = 512,
                            system_message: Optional[str] = None,
                            conversation_template: str = "{role}: {content}\n") -> Dict[str, List[torch.Tensor]]:
    """Prepare conversation data for training.
    
    Args:
        examples: Dictionary containing conversation examples
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        system_message: Optional system message to prepend
        conversation_template: Template for formatting conversation turns
        
    Returns:
        Dictionary containing prepared conversation data
    """
    input_ids = []
    attention_masks = []
    labels = []
    
    for conversation in examples.get('conversation', examples.get('messages', [])):
        # Format conversation
        formatted_text = ""
        
        if system_message:
            formatted_text += f"System: {system_message}\n"
        
        if isinstance(conversation, list):
            for turn in conversation:
                role = turn.get('role', 'user')
                content = turn.get('content', '')
                formatted_text += conversation_template.format(role=role.capitalize(), content=content)
        else:
            # Single turn conversation
            formatted_text = str(conversation)
        
        # Tokenize
        encoding = tokenizer(
            formatted_text.strip(),
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        
        input_ids.append(encoding['input_ids'].squeeze())
        attention_masks.append(encoding['attention_mask'].squeeze())
        labels.append(encoding['input_ids'].squeeze().clone())
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'labels': labels
    }


def prepare_instruction_data(examples: Dict[str, List[str]],
                           tokenizer: PreTrainedTokenizer,
                           max_length: int = 512,
                           instruction_template: str = "Instruction: {instruction}\nResponse: {response}",
                           ignore_instruction_loss: bool = True) -> Dict[str, List[torch.Tensor]]:
    """Prepare instruction-following data for training.
    
    Args:
        examples: Dictionary containing instruction examples
        tokenizer: Tokenizer to use
        max_length: Maximum sequence length
        instruction_template: Template for formatting instructions
        ignore_instruction_loss: Whether to ignore loss on instruction part
        
    Returns:
        Dictionary containing prepared instruction data
    """
    input_ids = []
    attention_masks = []
    labels = []
    
    instructions = examples.get('instruction', [])
    responses = examples.get('response', examples.get('output', []))
    
    for instruction, response in zip(instructions, responses):
        # Format instruction and response
        full_text = instruction_template.format(
            instruction=instruction,
            response=response
        )
        
        # Tokenize full text
        encoding = tokenizer(
            full_text,
            truncation=True,
            padding='max_length',
            max_length=max_length,
            return_tensors='pt'
        )
        
        input_id = encoding['input_ids'].squeeze()
        attention_mask = encoding['attention_mask'].squeeze()
        label = input_id.clone()
        
        # Mask instruction part if specified
        if ignore_instruction_loss:
            instruction_part = instruction_template.split('{response}')[0].format(instruction=instruction)
            instruction_encoding = tokenizer(instruction_part, return_tensors='pt')
            instruction_length = len(instruction_encoding['input_ids'].squeeze())
            
            # Set instruction tokens to -100 (ignored in loss)
            label[:instruction_length] = -100
        
        input_ids.append(input_id)
        attention_masks.append(attention_mask)
        labels.append(label)
    
    return {
        'input_ids': input_ids,
        'attention_mask': attention_masks,
        'labels': labels
    }


def chunk_text(text: str,
               chunk_size: int = 512,
               overlap: int = 50,
               tokenizer: Optional[PreTrainedTokenizer] = None) -> List[str]:
    """Chunk long text into smaller pieces.
    
    Args:
        text: Input text to chunk
        chunk_size: Size of each chunk (in tokens if tokenizer provided, else characters)
        overlap: Overlap between chunks
        tokenizer: Optional tokenizer for token-based chunking
        
    Returns:
        List of text chunks
    """
    if tokenizer is not None:
        # Token-based chunking
        tokens = tokenizer.encode(text)
        chunks = []
        
        for i in range(0, len(tokens), chunk_size - overlap):
            chunk_tokens = tokens[i:i + chunk_size]
            chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)
            chunks.append(chunk_text)
            
            if i + chunk_size >= len(tokens):
                break
    else:
        # Character-based chunking
        chunks = []
        
        for i in range(0, len(text), chunk_size - overlap):
            chunk = text[i:i + chunk_size]
            chunks.append(chunk)
            
            if i + chunk_size >= len(text):
                break
    
    return chunks


def filter_examples_by_length(examples: Dict[str, List[Any]],
                             tokenizer: PreTrainedTokenizer,
                             text_column: str = "text",
                             min_length: int = 10,
                             max_length: int = 512) -> Dict[str, List[Any]]:
    """Filter examples by text length.
    
    Args:
        examples: Dictionary containing examples
        tokenizer: Tokenizer to use for length calculation
        text_column: Name of the text column
        min_length: Minimum length in tokens
        max_length: Maximum length in tokens
        
    Returns:
        Filtered examples
    """
    filtered_examples = {key: [] for key in examples.keys()}
    
    texts = examples[text_column]
    
    for i, text in enumerate(texts):
        # Calculate token length
        token_length = len(tokenizer.encode(text))
        
        # Filter by length
        if min_length <= token_length <= max_length:
            for key in examples.keys():
                filtered_examples[key].append(examples[key][i])
    
    logger.info(f"Filtered {len(texts)} examples to {len(filtered_examples[text_column])} examples")
    
    return filtered_examples


def deduplicate_examples(examples: Dict[str, List[Any]],
                        text_column: str = "text") -> Dict[str, List[Any]]:
    """Remove duplicate examples based on text content.
    
    Args:
        examples: Dictionary containing examples
        text_column: Name of the text column
        
    Returns:
        Deduplicated examples
    """
    seen_texts = set()
    deduplicated_examples = {key: [] for key in examples.keys()}
    
    texts = examples[text_column]
    
    for i, text in enumerate(texts):
        if text not in seen_texts:
            seen_texts.add(text)
            for key in examples.keys():
                deduplicated_examples[key].append(examples[key][i])
    
    logger.info(f"Deduplicated {len(texts)} examples to {len(deduplicated_examples[text_column])} examples")
    
    return deduplicated_examples