"""
agent-context-manager: Lightweight context window management for AI agents.

Prevents context overflow, reduces token costs, and maintains conversation coherence.
"""

from .manager import ContextManager
from .strategies import (
    CompressionStrategy,
    SlidingWindowStrategy,
    ImportanceStrategy,
    DeduplicationStrategy,
    HybridStrategy,
)
from .blocks import MemoryBlock
from .policies import OverflowPolicy
from .tokenizers import get_tokenizer, Tokenizer

__version__ = "0.1.0"
__all__ = [
    "ContextManager",
    "CompressionStrategy",
    "SlidingWindowStrategy",
    "ImportanceStrategy",
    "DeduplicationStrategy",
    "HybridStrategy",
    "MemoryBlock",
    "OverflowPolicy",
    "get_tokenizer",
    "Tokenizer",
]
