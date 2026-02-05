"""Compression strategies for context management."""

from abc import ABC, abstractmethod
from dataclasses import dataclass
from typing import List, Dict, Any, Optional, Set
import re
from collections import Counter


class CompressionStrategy(ABC):
    """Abstract base class for compression strategies."""
    
    @abstractmethod
    def compress(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        tokenizer: Any
    ) -> List[Dict[str, Any]]:
        """Compress messages to fit within target token count.
        
        Args:
            messages: List of chat messages to compress.
            target_tokens: Target maximum token count.
            tokenizer: Tokenizer to use for counting.
            
        Returns:
            Compressed list of messages.
        """
        pass


@dataclass
class SlidingWindowStrategy(CompressionStrategy):
    """Keep the most recent N messages, optionally preserving system messages.
    
    This is the simplest and most predictable compression strategy.
    Good for chatbots and simple agents where recency is most important.
    
    Attributes:
        keep_system: Always keep system messages.
        keep_recent: Number of recent messages to keep.
        keep_first_user: Keep the first user message (often the original request).
    """
    
    keep_system: bool = True
    keep_recent: int = 20
    keep_first_user: bool = True
    
    def compress(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        tokenizer: Any
    ) -> List[Dict[str, Any]]:
        """Apply sliding window compression."""
        if not messages:
            return []
        
        result = []
        preserved_indices: Set[int] = set()
        
        # First pass: identify messages to preserve
        first_user_found = False
        for i, msg in enumerate(messages):
            role = msg.get("role", "")
            
            # Always keep system messages
            if self.keep_system and role == "system":
                preserved_indices.add(i)
            
            # Keep first user message
            if self.keep_first_user and role == "user" and not first_user_found:
                preserved_indices.add(i)
                first_user_found = True
        
        # Add preserved messages first
        for i in sorted(preserved_indices):
            result.append(messages[i])
        
        # Calculate how many recent messages we can add
        remaining_indices = [i for i in range(len(messages)) if i not in preserved_indices]
        
        # Take the most recent ones
        recent_indices = remaining_indices[-self.keep_recent:] if remaining_indices else []
        
        # Add recent messages, checking token count
        for i in recent_indices:
            result.append(messages[i])
            
            # Check if we're within target
            current_tokens = tokenizer.count_messages_tokens(result)
            if current_tokens > target_tokens:
                # Remove the last added message and stop
                result.pop()
                break
        
        # Sort by original order
        msg_to_index = {id(msg): i for i, msg in enumerate(messages)}
        result.sort(key=lambda m: msg_to_index.get(id(m), len(messages)))
        
        return result


@dataclass
class ImportanceStrategy(CompressionStrategy):
    """Score messages by importance and keep the most important ones.
    
    Uses multiple factors to determine importance:
    - Role weight (system > user > assistant > tool)
    - Recency (newer messages score higher)
    - Content length (very short messages may be less important)
    
    Attributes:
        system_weight: Weight for system messages.
        user_weight: Weight for user messages.
        assistant_weight: Weight for assistant messages.
        tool_weight: Weight for tool result messages.
        recency_decay: Decay factor for older messages (0.0-1.0).
        min_score: Minimum score to keep a message.
    """
    
    system_weight: float = 1.0
    user_weight: float = 0.8
    assistant_weight: float = 0.6
    tool_weight: float = 0.4
    recency_decay: float = 0.95
    min_score: float = 0.1
    
    def _score_message(self, msg: Dict[str, Any], index: int, total: int) -> float:
        """Calculate importance score for a message."""
        role = msg.get("role", "")
        
        # Base weight by role
        role_weights = {
            "system": self.system_weight,
            "user": self.user_weight,
            "assistant": self.assistant_weight,
            "tool": self.tool_weight,
        }
        base_score = role_weights.get(role, 0.5)
        
        # Recency factor (newer = higher)
        position = index / max(total - 1, 1)  # 0.0 to 1.0
        recency_score = self.recency_decay ** ((1 - position) * 10)
        
        # Content factor (penalize empty or very short content)
        content = msg.get("content", "") or ""
        content_len = len(str(content))
        if content_len < 10:
            content_factor = 0.5
        elif content_len < 50:
            content_factor = 0.8
        else:
            content_factor = 1.0
        
        # Boost messages with tool calls
        if msg.get("tool_calls"):
            content_factor *= 1.2
        
        return base_score * recency_score * content_factor
    
    def compress(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        tokenizer: Any
    ) -> List[Dict[str, Any]]:
        """Compress by keeping highest-scoring messages."""
        if not messages:
            return []
        
        # Score all messages
        scored = []
        for i, msg in enumerate(messages):
            score = self._score_message(msg, i, len(messages))
            scored.append((i, msg, score))
        
        # Sort by score descending
        scored.sort(key=lambda x: x[2], reverse=True)
        
        # Greedily add messages until we hit the token limit
        result_indices = []
        current_tokens = 0
        
        for i, msg, score in scored:
            if score < self.min_score:
                continue
            
            msg_tokens = tokenizer.count_message_tokens(msg)
            if current_tokens + msg_tokens <= target_tokens:
                result_indices.append(i)
                current_tokens += msg_tokens
        
        # Sort by original order and return
        result_indices.sort()
        return [messages[i] for i in result_indices]


@dataclass  
class DeduplicationStrategy(CompressionStrategy):
    """Remove near-duplicate messages to reduce redundancy.
    
    Useful when agents repeat similar responses or when
    tool results contain redundant information.
    
    Attributes:
        similarity_threshold: Similarity ratio (0.0-1.0) above which messages are duplicates.
        keep_latest: If True, keep the latest of duplicates; otherwise keep first.
        compare_roles: Only compare messages with the same role.
    """
    
    similarity_threshold: float = 0.85
    keep_latest: bool = True
    compare_roles: bool = True
    
    def _get_text(self, msg: Dict[str, Any]) -> str:
        """Extract text content from a message."""
        content = msg.get("content", "")
        if content is None:
            content = ""
        return str(content).lower().strip()
    
    def _similarity(self, text1: str, text2: str) -> float:
        """Calculate Jaccard similarity between two texts."""
        if not text1 or not text2:
            return 0.0
        
        # Tokenize into words
        words1 = set(re.findall(r'\w+', text1))
        words2 = set(re.findall(r'\w+', text2))
        
        if not words1 or not words2:
            return 0.0
        
        intersection = len(words1 & words2)
        union = len(words1 | words2)
        
        return intersection / union if union > 0 else 0.0
    
    def compress(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        tokenizer: Any
    ) -> List[Dict[str, Any]]:
        """Remove duplicate messages."""
        if not messages:
            return []
        
        # Group by role if needed
        keep_indices: Set[int] = set(range(len(messages)))
        
        for i in range(len(messages)):
            if i not in keep_indices:
                continue
            
            for j in range(i + 1, len(messages)):
                if j not in keep_indices:
                    continue
                
                msg_i = messages[i]
                msg_j = messages[j]
                
                # Skip if comparing different roles
                if self.compare_roles and msg_i.get("role") != msg_j.get("role"):
                    continue
                
                # Calculate similarity
                text_i = self._get_text(msg_i)
                text_j = self._get_text(msg_j)
                
                if self._similarity(text_i, text_j) >= self.similarity_threshold:
                    # Remove one of them
                    if self.keep_latest:
                        keep_indices.discard(i)
                    else:
                        keep_indices.discard(j)
        
        result = [messages[i] for i in sorted(keep_indices)]
        
        # Check if we're within token limit, if not apply simple truncation
        current_tokens = tokenizer.count_messages_tokens(result)
        while result and current_tokens > target_tokens:
            # Remove oldest non-system message
            for i, msg in enumerate(result):
                if msg.get("role") != "system":
                    result.pop(i)
                    current_tokens = tokenizer.count_messages_tokens(result)
                    break
            else:
                # Only system messages left, can't compress more
                break
        
        return result


@dataclass
class HybridStrategy(CompressionStrategy):
    """Combine multiple strategies in sequence.
    
    Applies strategies in order, passing the output of each
    to the next. Good for production systems that need
    multiple compression techniques.
    
    Attributes:
        strategies: List of strategies to apply in order.
    """
    
    strategies: List[CompressionStrategy]
    
    def __init__(self, strategies: List[CompressionStrategy]):
        """Initialize with a list of strategies."""
        self.strategies = strategies
    
    def compress(
        self,
        messages: List[Dict[str, Any]],
        target_tokens: int,
        tokenizer: Any
    ) -> List[Dict[str, Any]]:
        """Apply all strategies in sequence."""
        result = messages
        
        for strategy in self.strategies:
            result = strategy.compress(result, target_tokens, tokenizer)
            
            # Early exit if we're already at target
            if tokenizer.count_messages_tokens(result) <= target_tokens:
                break
        
        return result
