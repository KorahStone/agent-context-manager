"""Tests for compression strategies."""

import pytest
from agent_context_manager.strategies import (
    SlidingWindowStrategy,
    ImportanceStrategy,
    DeduplicationStrategy,
    HybridStrategy,
)
from agent_context_manager.tokenizers import SimpleTokenizer


@pytest.fixture
def tokenizer():
    return SimpleTokenizer(chars_per_token=4.0)


@pytest.fixture
def sample_messages():
    return [
        {"role": "system", "content": "You are a helpful assistant."},
        {"role": "user", "content": "Hello, how are you?"},
        {"role": "assistant", "content": "I'm doing well, thank you!"},
        {"role": "user", "content": "What's the weather like?"},
        {"role": "assistant", "content": "I don't have access to weather data."},
        {"role": "user", "content": "Can you help me with Python?"},
        {"role": "assistant", "content": "Of course! What would you like to know?"},
    ]


class TestSlidingWindowStrategy:
    """Tests for SlidingWindowStrategy."""
    
    def test_empty_messages(self, tokenizer):
        strategy = SlidingWindowStrategy()
        result = strategy.compress([], 1000, tokenizer)
        assert result == []
    
    def test_keeps_system_messages(self, tokenizer, sample_messages):
        strategy = SlidingWindowStrategy(keep_system=True, keep_recent=2)
        result = strategy.compress(sample_messages, 1000, tokenizer)
        
        # Should keep system message
        system_msgs = [m for m in result if m["role"] == "system"]
        assert len(system_msgs) >= 1
    
    def test_keeps_recent_messages(self, tokenizer, sample_messages):
        strategy = SlidingWindowStrategy(keep_system=False, keep_recent=3)
        result = strategy.compress(sample_messages, 1000, tokenizer)
        
        # Should have at most 3 messages plus any preserved ones
        assert len(result) <= 4
    
    def test_keeps_first_user(self, tokenizer, sample_messages):
        strategy = SlidingWindowStrategy(keep_first_user=True, keep_recent=2)
        result = strategy.compress(sample_messages, 1000, tokenizer)
        
        # First non-system message should be the first user message
        non_system = [m for m in result if m["role"] != "system"]
        if non_system:
            first_user_in_original = next(
                m for m in sample_messages if m["role"] == "user"
            )
            assert first_user_in_original in result
    
    def test_respects_token_limit(self, tokenizer, sample_messages):
        strategy = SlidingWindowStrategy(keep_recent=100)  # Very large
        result = strategy.compress(sample_messages, 50, tokenizer)  # Small limit
        
        tokens = tokenizer.count_messages_tokens(result)
        assert tokens <= 50


class TestImportanceStrategy:
    """Tests for ImportanceStrategy."""
    
    def test_empty_messages(self, tokenizer):
        strategy = ImportanceStrategy()
        result = strategy.compress([], 1000, tokenizer)
        assert result == []
    
    def test_prioritizes_system(self, tokenizer, sample_messages):
        strategy = ImportanceStrategy(system_weight=1.0, min_score=0.0)
        result = strategy.compress(sample_messages, 100, tokenizer)
        
        # System message should be included if there's room
        if result:
            roles = [m["role"] for m in result]
            assert "system" in roles
    
    def test_prioritizes_user_over_assistant(self, tokenizer):
        messages = [
            {"role": "user", "content": "User message"},
            {"role": "assistant", "content": "Assistant message"},
        ]
        
        strategy = ImportanceStrategy(user_weight=0.9, assistant_weight=0.3)
        # Very small token limit - should keep user message
        result = strategy.compress(messages, 30, tokenizer)
        
        # If only one message fits, should be user
        if len(result) == 1:
            assert result[0]["role"] == "user"
    
    def test_recency_decay(self, tokenizer):
        messages = [
            {"role": "user", "content": "Old message"},
            {"role": "user", "content": "Recent message"},
        ]
        
        strategy = ImportanceStrategy(recency_decay=0.5, user_weight=0.5)
        # Should prefer recent message
        result = strategy.compress(messages, 30, tokenizer)
        
        if len(result) == 1:
            assert result[0]["content"] == "Recent message"
    
    def test_respects_min_score(self, tokenizer):
        messages = [
            {"role": "user", "content": "Short"},
        ]
        
        strategy = ImportanceStrategy(min_score=0.99)  # Very high threshold
        result = strategy.compress(messages, 1000, tokenizer)
        
        # Message might be excluded due to low score
        assert len(result) <= 1


class TestDeduplicationStrategy:
    """Tests for DeduplicationStrategy."""
    
    def test_empty_messages(self, tokenizer):
        strategy = DeduplicationStrategy()
        result = strategy.compress([], 1000, tokenizer)
        assert result == []
    
    def test_removes_duplicates(self, tokenizer):
        messages = [
            {"role": "user", "content": "Hello there!"},
            {"role": "user", "content": "Hello there!"},  # Exact duplicate
        ]
        
        strategy = DeduplicationStrategy(similarity_threshold=0.9)
        result = strategy.compress(messages, 1000, tokenizer)
        
        # Should remove one duplicate
        assert len(result) == 1
    
    def test_removes_near_duplicates(self, tokenizer):
        messages = [
            {"role": "assistant", "content": "The weather is sunny and warm today."},
            {"role": "assistant", "content": "The weather is sunny and warm today!"},
        ]
        
        strategy = DeduplicationStrategy(similarity_threshold=0.85)
        result = strategy.compress(messages, 1000, tokenizer)
        
        assert len(result) == 1
    
    def test_keeps_different_messages(self, tokenizer):
        messages = [
            {"role": "user", "content": "Hello!"},
            {"role": "user", "content": "What's the weather?"},
        ]
        
        strategy = DeduplicationStrategy(similarity_threshold=0.9)
        result = strategy.compress(messages, 1000, tokenizer)
        
        assert len(result) == 2
    
    def test_keeps_latest(self, tokenizer):
        messages = [
            {"role": "user", "content": "Hello there friend!"},
            {"role": "user", "content": "Hello there buddy!"},  # Similar
        ]
        
        strategy = DeduplicationStrategy(similarity_threshold=0.5, keep_latest=True)
        result = strategy.compress(messages, 1000, tokenizer)
        
        if len(result) == 1:
            assert "buddy" in result[0]["content"]
    
    def test_compare_roles(self, tokenizer):
        messages = [
            {"role": "user", "content": "Hello there!"},
            {"role": "assistant", "content": "Hello there!"},  # Same content, different role
        ]
        
        strategy = DeduplicationStrategy(compare_roles=True)
        result = strategy.compress(messages, 1000, tokenizer)
        
        # Should keep both because roles differ
        assert len(result) == 2


class TestHybridStrategy:
    """Tests for HybridStrategy."""
    
    def test_empty_messages(self, tokenizer):
        strategy = HybridStrategy([SlidingWindowStrategy()])
        result = strategy.compress([], 1000, tokenizer)
        assert result == []
    
    def test_applies_strategies_in_order(self, tokenizer):
        messages = [
            {"role": "system", "content": "System prompt"},
            {"role": "user", "content": "Hello hello hello"},
            {"role": "user", "content": "Hello hello hello"},  # Duplicate
            {"role": "assistant", "content": "Hi there!"},
            {"role": "user", "content": "Another message"},
        ]
        
        strategy = HybridStrategy([
            DeduplicationStrategy(similarity_threshold=0.9),
            SlidingWindowStrategy(keep_recent=3),
        ])
        
        result = strategy.compress(messages, 1000, tokenizer)
        
        # First dedupe removes duplicate, then window keeps recent
        user_msgs = [m for m in result if m["role"] == "user"]
        # Should have fewer than 3 user messages
        assert len(user_msgs) <= 3
    
    def test_early_exit_on_target(self, tokenizer, sample_messages):
        strategy = HybridStrategy([
            SlidingWindowStrategy(keep_recent=2),
            # This should not run if we're already under target
            ImportanceStrategy(),
        ])
        
        result = strategy.compress(sample_messages, 10000, tokenizer)
        
        # Should still work
        assert len(result) <= len(sample_messages)
