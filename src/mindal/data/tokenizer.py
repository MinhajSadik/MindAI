"""Tokenizer utilities for MindAI models.

This module provides tokenizer implementations and utilities
for text processing in MindAI models.
"""

import logging
from pathlib import Path
from typing import Dict, List, Optional, Union, Any

import torch
from transformers import (
    AutoTokenizer,
    PreTrainedTokenizer,
    PreTrainedTokenizerFast
)

logger = logging.getLogger(__name__)


class MindAITokenizer:
    """Wrapper class for MindAI tokenizers.
    
    This class provides a unified interface for different tokenizer types
    and includes MindAI-specific functionality.
    """
    
    def __init__(self,
                 tokenizer_name_or_path: str,
                 max_length: int = 512,
                 padding_side: str = "right",
                 truncation_side: str = "right",
                 add_special_tokens: bool = True,
                 **kwargs):
        
        self.tokenizer_name_or_path = tokenizer_name_or_path
        self.max_length = max_length
        self.padding_side = padding_side
        self.truncation_side = truncation_side
        self.add_special_tokens = add_special_tokens
        
        # Load tokenizer
        self.tokenizer = self._load_tokenizer(**kwargs)
        
        # Configure tokenizer
        self._configure_tokenizer()
        
        logger.info(f"Loaded tokenizer: {tokenizer_name_or_path}")
        logger.info(f"Vocabulary size: {len(self.tokenizer)}")
    
    def _load_tokenizer(self, **kwargs) -> PreTrainedTokenizer:
        """Load tokenizer from name or path."""
        try:
            tokenizer = AutoTokenizer.from_pretrained(
                self.tokenizer_name_or_path,
                **kwargs
            )
        except Exception as e:
            logger.error(f"Failed to load tokenizer {self.tokenizer_name_or_path}: {e}")
            # Fallback to a default tokenizer
            logger.info("Falling back to GPT-2 tokenizer")
            tokenizer = AutoTokenizer.from_pretrained("gpt2")
        
        return tokenizer
    
    def _configure_tokenizer(self):
        """Configure tokenizer settings."""
        # Set padding side
        self.tokenizer.padding_side = self.padding_side
        
        # Set truncation side
        if hasattr(self.tokenizer, 'truncation_side'):
            self.tokenizer.truncation_side = self.truncation_side
        
        # Add pad token if missing
        if self.tokenizer.pad_token is None:
            if self.tokenizer.eos_token is not None:
                self.tokenizer.pad_token = self.tokenizer.eos_token
            else:
                self.tokenizer.add_special_tokens({'pad_token': '[PAD]'})
        
        # Add special tokens if needed
        special_tokens = {}
        
        if self.tokenizer.bos_token is None:
            special_tokens['bos_token'] = '<|startoftext|>'
        
        if self.tokenizer.eos_token is None:
            special_tokens['eos_token'] = '<|endoftext|>'
        
        if self.tokenizer.unk_token is None:
            special_tokens['unk_token'] = '<|unknown|>'
        
        if special_tokens:
            self.tokenizer.add_special_tokens(special_tokens)
    
    def encode(self,
               text: Union[str, List[str]],
               add_special_tokens: Optional[bool] = None,
               max_length: Optional[int] = None,
               padding: Union[bool, str] = False,
               truncation: Union[bool, str] = False,
               return_tensors: Optional[str] = None,
               **kwargs) -> Union[List[int], torch.Tensor, Dict[str, torch.Tensor]]:
        """Encode text to token IDs."""
        if add_special_tokens is None:
            add_special_tokens = self.add_special_tokens
        
        if max_length is None:
            max_length = self.max_length
        
        return self.tokenizer(
            text,
            add_special_tokens=add_special_tokens,
            max_length=max_length,
            padding=padding,
            truncation=truncation,
            return_tensors=return_tensors,
            **kwargs
        )
    
    def decode(self,
               token_ids: Union[List[int], torch.Tensor],
               skip_special_tokens: bool = True,
               clean_up_tokenization_spaces: bool = True,
               **kwargs) -> str:
        """Decode token IDs to text."""
        return self.tokenizer.decode(
            token_ids,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs
        )
    
    def batch_decode(self,
                     sequences: Union[List[List[int]], torch.Tensor],
                     skip_special_tokens: bool = True,
                     clean_up_tokenization_spaces: bool = True,
                     **kwargs) -> List[str]:
        """Decode batch of token sequences to text."""
        return self.tokenizer.batch_decode(
            sequences,
            skip_special_tokens=skip_special_tokens,
            clean_up_tokenization_spaces=clean_up_tokenization_spaces,
            **kwargs
        )
    
    def tokenize(self, text: str, **kwargs) -> List[str]:
        """Tokenize text into tokens."""
        return self.tokenizer.tokenize(text, **kwargs)
    
    def convert_tokens_to_ids(self, tokens: Union[str, List[str]]) -> Union[int, List[int]]:
        """Convert tokens to IDs."""
        return self.tokenizer.convert_tokens_to_ids(tokens)
    
    def convert_ids_to_tokens(self, ids: Union[int, List[int]]) -> Union[str, List[str]]:
        """Convert IDs to tokens."""
        return self.tokenizer.convert_ids_to_tokens(ids)
    
    def save_pretrained(self, save_directory: Union[str, Path]):
        """Save tokenizer to directory."""
        self.tokenizer.save_pretrained(save_directory)
        logger.info(f"Tokenizer saved to {save_directory}")
    
    @property
    def vocab_size(self) -> int:
        """Get vocabulary size."""
        return len(self.tokenizer)
    
    @property
    def pad_token_id(self) -> int:
        """Get pad token ID."""
        return self.tokenizer.pad_token_id
    
    @property
    def eos_token_id(self) -> int:
        """Get end-of-sequence token ID."""
        return self.tokenizer.eos_token_id
    
    @property
    def bos_token_id(self) -> int:
        """Get beginning-of-sequence token ID."""
        return self.tokenizer.bos_token_id
    
    @property
    def unk_token_id(self) -> int:
        """Get unknown token ID."""
        return self.tokenizer.unk_token_id
    
    def __len__(self) -> int:
        """Get vocabulary size."""
        return len(self.tokenizer)
    
    def __call__(self, *args, **kwargs):
        """Make tokenizer callable."""
        return self.tokenizer(*args, **kwargs)


def get_tokenizer(tokenizer_name_or_path: str, **kwargs) -> MindAITokenizer:
    """Get a MindAI tokenizer.
    
    Args:
        tokenizer_name_or_path: Name or path of the tokenizer
        **kwargs: Additional arguments for tokenizer initialization
        
    Returns:
        MindAITokenizer instance
    """
    return MindAITokenizer(tokenizer_name_or_path, **kwargs)


def create_tokenizer_from_config(config: Dict[str, Any]) -> MindAITokenizer:
    """Create tokenizer from configuration.
    
    Args:
        config: Tokenizer configuration dictionary
        
    Returns:
        MindAITokenizer instance
    """
    tokenizer_name = config.get('tokenizer_name', 'gpt2')
    return MindAITokenizer(tokenizer_name, **config)