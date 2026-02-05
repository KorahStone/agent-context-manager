"""Main context manager implementation."""

import warnings
from typing import List, Dict, Any, Optional, Union
from dataclasses import dataclass, field

from .strategies import CompressionStrategy, SlidingWindowStrategy
from .blocks import MemoryBlock
from .policies import OverflowPolicy
from .tokenizers import Tokenizer, get_tokenizer


@dataclass
class ContextManager:
    """Manage LLM context window with intelligent compression.
    
    The ContextManager tracks messages, counts tokens, and automatically
    compresses context when approaching the limit.
    
    Attributes:
        max_tokens: Maximum tokens allowed in context.
        strategy: Compression strategy to use.
        overflow_policy: How to handle overflow.
        overflow_threshold: Percentage (0.0-1.0) at which to trigger compression.
        model: Model name for tokenizer selection.
        tokenizer: Custom tokenizer (overrides model-based selection).
    """
    
    max_tokens: int = 8000
    strategy: Optional[CompressionStrategy] = None
    overflow_policy: OverflowPolicy = OverflowPolicy.COMPRESS
    overflow_threshold: float = 0.9
    model: Optional[str] = None
    tokenizer: Optional[Tokenizer] = None
    
    # Internal state
    _messages: List[Dict[str, Any]] = field(default_factory=list, repr=False)
    _blocks: Dict[str, MemoryBlock] = field(default_factory=dict, repr=False)
    _token_count: int = field(default=0, repr=False)
    
    def __post_init__(self):
        """Initialize tokenizer and strategy if not provided."""
        if self.tokenizer is None:
            self.tokenizer = get_tokenizer(self.model)
        
        if self.strategy is None:
            self.strategy = SlidingWindowStrategy()
        
        self._messages = []
        self._blocks = {}
        self._token_count = 0
    
    @property
    def token_count(self) -> int:
        """Current token count of all messages and blocks."""
        return self._token_count
    
    @property
    def usage_percent(self) -> float:
        """Percentage of context window used."""
        return (self._token_count / self.max_tokens) * 100 if self.max_tokens > 0 else 0
    
    @property
    def messages(self) -> List[Dict[str, Any]]:
        """Get a copy of all messages."""
        return list(self._messages)
    
    @property
    def blocks(self) -> Dict[str, MemoryBlock]:
        """Get all memory blocks."""
        return dict(self._blocks)
    
    def add_message(self, message: Dict[str, Any]) -> None:
        """Add a message to the context.
        
        Args:
            message: A chat message dict with 'role' and 'content'.
        """
        self._messages.append(message)
        self._update_token_count()
        self._check_overflow()
    
    def add_messages(self, messages: List[Dict[str, Any]]) -> None:
        """Add multiple messages to the context.
        
        Args:
            messages: List of chat message dicts.
        """
        self._messages.extend(messages)
        self._update_token_count()
        self._check_overflow()
    
    def add_block(self, block: MemoryBlock) -> None:
        """Add a memory block to the context.
        
        Args:
            block: A MemoryBlock to add.
        """
        self._blocks[block.name] = block
        self._update_token_count()
        self._check_overflow()
    
    def update_block(self, name: str, content: str) -> None:
        """Update a memory block's content.
        
        Args:
            name: Name of the block to update.
            content: New content for the block.
            
        Raises:
            KeyError: If block doesn't exist.
            ValueError: If block is read-only.
        """
        if name not in self._blocks:
            raise KeyError(f"Block not found: {name}")
        
        self._blocks[name].update(content)
        self._update_token_count()
        self._check_overflow()
    
    def get_block(self, name: str) -> Optional[MemoryBlock]:
        """Get a memory block by name.
        
        Args:
            name: Name of the block.
            
        Returns:
            The MemoryBlock or None if not found.
        """
        return self._blocks.get(name)
    
    def remove_block(self, name: str) -> None:
        """Remove a memory block.
        
        Args:
            name: Name of the block to remove.
        """
        if name in self._blocks:
            del self._blocks[name]
            self._update_token_count()
    
    def _update_token_count(self) -> None:
        """Recalculate the total token count."""
        # Count message tokens
        message_tokens = self.tokenizer.count_messages_tokens(self._messages)
        
        # Count block tokens
        block_tokens = 0
        for block in self._blocks.values():
            block._token_count = self.tokenizer.count_tokens(block.content)
            block_tokens += block._token_count
        
        self._token_count = message_tokens + block_tokens
    
    def _check_overflow(self) -> None:
        """Check for overflow and handle according to policy."""
        threshold_tokens = int(self.max_tokens * self.overflow_threshold)
        
        if self._token_count <= threshold_tokens:
            return
        
        if self.overflow_policy == OverflowPolicy.COMPRESS:
            self.compress()
        elif self.overflow_policy == OverflowPolicy.WARN:
            warnings.warn(
                f"Context usage at {self.usage_percent:.1f}% "
                f"({self._token_count}/{self.max_tokens} tokens)"
            )
        elif self.overflow_policy == OverflowPolicy.ERROR:
            raise OverflowError(
                f"Context overflow: {self._token_count} tokens exceeds "
                f"threshold of {threshold_tokens} tokens"
            )
        elif self.overflow_policy == OverflowPolicy.TRUNCATE:
            self._truncate()
    
    def _truncate(self) -> None:
        """Simple truncation - remove oldest non-system messages."""
        while self._token_count > self.max_tokens and self._messages:
            # Find first non-system message
            for i, msg in enumerate(self._messages):
                if msg.get("role") != "system":
                    self._messages.pop(i)
                    self._update_token_count()
                    break
            else:
                # Only system messages left
                break
    
    def compress(self) -> None:
        """Manually trigger compression.
        
        Applies the compression strategy to reduce token count
        below the overflow threshold.
        """
        target_tokens = int(self.max_tokens * self.overflow_threshold * 0.8)  # Aim for 80% of threshold
        
        # Calculate tokens reserved for blocks
        block_tokens = sum(b._token_count for b in self._blocks.values())
        message_target = target_tokens - block_tokens
        
        if message_target <= 0:
            # Blocks alone exceed target, can't compress messages
            return
        
        # Apply strategy to messages
        self._messages = self.strategy.compress(
            self._messages,
            message_target,
            self.tokenizer
        )
        
        self._update_token_count()
    
    def is_near_overflow(self, threshold: Optional[float] = None) -> bool:
        """Check if context is approaching overflow.
        
        Args:
            threshold: Custom threshold (0.0-1.0). Uses overflow_threshold if None.
            
        Returns:
            True if token count exceeds the threshold percentage.
        """
        if threshold is None:
            threshold = self.overflow_threshold
        
        return self._token_count >= (self.max_tokens * threshold)
    
    def get_context(self) -> List[Dict[str, Any]]:
        """Get the current context as a list of messages.
        
        This includes both regular messages and memory blocks
        (converted to messages).
        
        Returns:
            List of chat messages ready for LLM consumption.
        """
        result = []
        
        # Add blocks as system messages at the start
        for name, block in sorted(self._blocks.items(), key=lambda x: -x[1].priority):
            if block.content:
                result.append({
                    "role": "system",
                    "content": f"[{block.name}]\n{block.content}"
                })
        
        # Add conversation messages
        result.extend(self._messages)
        
        return result
    
    def get_messages(self) -> List[Dict[str, Any]]:
        """Get just the conversation messages (without blocks).
        
        Returns:
            List of conversation messages.
        """
        return list(self._messages)
    
    def clear(self) -> None:
        """Clear all messages (keeps blocks)."""
        self._messages = []
        self._update_token_count()
    
    def clear_all(self) -> None:
        """Clear all messages and blocks."""
        self._messages = []
        self._blocks = {}
        self._token_count = 0
    
    def pop_message(self, index: int = -1) -> Dict[str, Any]:
        """Remove and return a message.
        
        Args:
            index: Index of message to remove. Default -1 (last).
            
        Returns:
            The removed message.
        """
        msg = self._messages.pop(index)
        self._update_token_count()
        return msg
    
    def __len__(self) -> int:
        """Return number of messages."""
        return len(self._messages)
    
    def __repr__(self) -> str:
        """String representation."""
        return (
            f"ContextManager("
            f"messages={len(self._messages)}, "
            f"blocks={len(self._blocks)}, "
            f"tokens={self._token_count}/{self.max_tokens})"
        )
