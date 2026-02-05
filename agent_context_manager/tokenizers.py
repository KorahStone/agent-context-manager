"""Token counting utilities for various LLM providers."""

from abc import ABC, abstractmethod
from typing import Optional, Union, List, Dict, Any
import re


class Tokenizer(ABC):
    """Abstract base class for tokenizers."""
    
    @abstractmethod
    def count_tokens(self, text: str) -> int:
        """Count the number of tokens in the given text."""
        pass
    
    def count_message_tokens(self, message: Dict[str, Any]) -> int:
        """Count tokens in a chat message.
        
        Default implementation counts content tokens plus overhead.
        Override for provider-specific token counting.
        """
        content = message.get("content", "")
        if content is None:
            content = ""
        
        # Base token count from content
        tokens = self.count_tokens(str(content))
        
        # Add overhead for message structure (role, etc.)
        tokens += 4  # Approximate overhead per message
        
        # Add tokens for tool calls if present
        if "tool_calls" in message:
            for tool_call in message.get("tool_calls", []):
                if "function" in tool_call:
                    func = tool_call["function"]
                    tokens += self.count_tokens(func.get("name", ""))
                    tokens += self.count_tokens(func.get("arguments", ""))
        
        return tokens
    
    def count_messages_tokens(self, messages: List[Dict[str, Any]]) -> int:
        """Count total tokens across all messages."""
        total = 0
        for msg in messages:
            total += self.count_message_tokens(msg)
        # Add conversation overhead
        total += 3  # Every conversation has some base overhead
        return total


class SimpleTokenizer(Tokenizer):
    """Simple word-based tokenizer for estimation.
    
    Uses the approximation that 1 token ≈ 4 characters for English text.
    This is a rough estimate but works well enough for most cases.
    """
    
    def __init__(self, chars_per_token: float = 4.0):
        """Initialize with characters per token ratio.
        
        Args:
            chars_per_token: Average characters per token. Default 4.0 for English.
        """
        self.chars_per_token = chars_per_token
    
    def count_tokens(self, text: str) -> int:
        """Estimate token count based on character count."""
        if not text:
            return 0
        return max(1, int(len(text) / self.chars_per_token))


class TiktokenTokenizer(Tokenizer):
    """Tokenizer using OpenAI's tiktoken library.
    
    Provides accurate token counts for GPT models.
    Falls back to SimpleTokenizer if tiktoken is not installed.
    """
    
    def __init__(self, model: str = "gpt-4"):
        """Initialize with a specific model's encoding.
        
        Args:
            model: Model name for encoding selection.
        """
        self.model = model
        self._encoding = None
        self._fallback = SimpleTokenizer()
        
        try:
            import tiktoken
            try:
                self._encoding = tiktoken.encoding_for_model(model)
            except KeyError:
                # Fall back to cl100k_base for unknown models
                self._encoding = tiktoken.get_encoding("cl100k_base")
        except ImportError:
            pass  # Will use fallback
    
    def count_tokens(self, text: str) -> int:
        """Count tokens using tiktoken or fallback."""
        if not text:
            return 0
        
        if self._encoding is not None:
            return len(self._encoding.encode(text))
        return self._fallback.count_tokens(text)


class ClaudeTokenizer(Tokenizer):
    """Tokenizer for Anthropic Claude models.
    
    Uses anthropic's token counting if available, otherwise estimates.
    Claude uses roughly similar tokenization to GPT-4.
    """
    
    def __init__(self, model: str = "claude-3"):
        """Initialize with model name.
        
        Args:
            model: Claude model name.
        """
        self.model = model
        self._fallback = SimpleTokenizer(chars_per_token=3.5)  # Claude tends to have more tokens
    
    def count_tokens(self, text: str) -> int:
        """Count tokens (currently uses estimation)."""
        if not text:
            return 0
        
        # Try to use anthropic's count_tokens if available
        try:
            from anthropic import Anthropic
            client = Anthropic()
            return client.count_tokens(text)
        except (ImportError, Exception):
            pass
        
        return self._fallback.count_tokens(text)


def get_tokenizer(model: Optional[str] = None) -> Tokenizer:
    """Get an appropriate tokenizer for the given model.
    
    Args:
        model: Model name (e.g., "gpt-4", "claude-3", "llama-2").
               If None, returns a simple estimator.
    
    Returns:
        A Tokenizer instance appropriate for the model.
    """
    if model is None:
        return SimpleTokenizer()
    
    model_lower = model.lower()
    
    # OpenAI models
    if any(x in model_lower for x in ["gpt", "text-davinci", "text-embedding"]):
        return TiktokenTokenizer(model)
    
    # Anthropic models
    if any(x in model_lower for x in ["claude"]):
        return ClaudeTokenizer(model)
    
    # Default to simple tokenizer for unknown models
    return SimpleTokenizer()
