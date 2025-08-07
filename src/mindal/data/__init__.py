"""Data module for MindAI models.

This module provides comprehensive data handling capabilities including:
- Dataset implementations for various tasks
- Data preprocessing and tokenization
- Data loading utilities
- Custom collate functions
- Data augmentation techniques
"""

from mindal.data.datasets import (
    TextDataset,
    ConversationDataset,
    InstructionDataset,
    PretrainingDataset
)
from mindal.data.tokenizer import MindAITokenizer
from mindal.data.collate import (
    DataCollatorForLanguageModeling,
    DataCollatorForConversation,
    DataCollatorForInstruction
)
from mindal.data.preprocessing import (
    preprocess_text,
    tokenize_function,
    prepare_conversation_data,
    prepare_instruction_data
)
from mindal.data.utils import (
    load_dataset,
    create_dataloader,
    split_dataset,
    get_dataset_info
)

__all__ = [
    "TextDataset",
    "ConversationDataset",
    "InstructionDataset",
    "PretrainingDataset",
    "MindAITokenizer",
    "DataCollatorForLanguageModeling",
    "DataCollatorForConversation",
    "DataCollatorForInstruction",
    "preprocess_text",
    "tokenize_function",
    "prepare_conversation_data",
    "prepare_instruction_data",
    "load_dataset",
    "create_dataloader",
    "split_dataset",
    "get_dataset_info",
]