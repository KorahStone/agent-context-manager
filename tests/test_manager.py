"""Tests for ContextManager."""

import pytest
import warnings
from agent_context_manager import (
    ContextManager,
    SlidingWindowStrategy,
    ImportanceStrategy,
    MemoryBlock,
    OverflowPolicy,
)


class TestContextManagerBasics:
    """Basic functionality tests."""
    
    def test_create_default(self):
        manager = ContextManager()
        assert manager.max_tokens == 8000
        assert manager.token_count == 0
        assert len(manager) == 0
    
    def test_create_custom_tokens(self):
        manager = ContextManager(max_tokens=4000)
        assert manager.max_tokens == 4000
    
    def test_add_message(self):
        manager = ContextManager()
        manager.add_message({"role": "user", "content": "Hello"})
        assert len(manager) == 1
        assert manager.token_count > 0
    
    def test_add_messages(self):
        manager = ContextManager()
        manager.add_messages([
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi!"},
        ])
        assert len(manager) == 2
    
    def test_get_messages(self):
        manager = ContextManager()
        manager.add_message({"role": "user", "content": "Hello"})
        messages = manager.get_messages()
        assert len(messages) == 1
        assert messages[0]["content"] == "Hello"
    
    def test_clear(self):
        manager = ContextManager()
        manager.add_message({"role": "user", "content": "Hello"})
        manager.clear()
        assert len(manager) == 0
    
    def test_pop_message(self):
        manager = ContextManager()
        manager.add_message({"role": "user", "content": "First"})
        manager.add_message({"role": "user", "content": "Second"})
        
        popped = manager.pop_message()
        assert popped["content"] == "Second"
        assert len(manager) == 1
    
    def test_usage_percent(self):
        manager = ContextManager(max_tokens=1000)
        manager.add_message({"role": "user", "content": "x" * 400})  # ~100 tokens
        
        assert manager.usage_percent > 0
        assert manager.usage_percent < 100


class TestContextManagerWithModel:
    """Tests with model-specific tokenizers."""
    
    def test_gpt4_model(self):
        manager = ContextManager(max_tokens=8000, model="gpt-4")
        manager.add_message({"role": "user", "content": "Hello"})
        assert manager.token_count > 0
    
    def test_claude_model(self):
        manager = ContextManager(max_tokens=100000, model="claude-3")
        manager.add_message({"role": "user", "content": "Hello"})
        assert manager.token_count > 0


class TestMemoryBlocks:
    """Tests for memory block functionality."""
    
    def test_add_block(self):
        manager = ContextManager()
        block = MemoryBlock(name="system", content="You are helpful.")
        manager.add_block(block)
        
        assert "system" in manager.blocks
        assert manager.token_count > 0
    
    def test_update_block(self):
        manager = ContextManager()
        block = MemoryBlock(name="user_info", content="Initial")
        manager.add_block(block)
        
        manager.update_block("user_info", "Updated content")
        assert manager.blocks["user_info"].content == "Updated content"
    
    def test_update_nonexistent_block(self):
        manager = ContextManager()
        
        with pytest.raises(KeyError):
            manager.update_block("nonexistent", "content")
    
    def test_get_block(self):
        manager = ContextManager()
        block = MemoryBlock(name="test", content="Test content")
        manager.add_block(block)
        
        retrieved = manager.get_block("test")
        assert retrieved.content == "Test content"
    
    def test_get_nonexistent_block(self):
        manager = ContextManager()
        assert manager.get_block("nonexistent") is None
    
    def test_remove_block(self):
        manager = ContextManager()
        block = MemoryBlock(name="test", content="Test content")
        manager.add_block(block)
        
        manager.remove_block("test")
        assert "test" not in manager.blocks
    
    def test_block_in_context(self):
        manager = ContextManager()
        block = MemoryBlock(name="system", content="You are helpful.")
        manager.add_block(block)
        manager.add_message({"role": "user", "content": "Hello"})
        
        context = manager.get_context()
        # Block should appear first
        assert "[system]" in context[0]["content"]


class TestOverflowPolicies:
    """Tests for overflow handling."""
    
    def test_compress_policy(self):
        manager = ContextManager(
            max_tokens=100,
            overflow_policy=OverflowPolicy.COMPRESS,
            overflow_threshold=0.5
        )
        
        # Add enough messages to trigger compression
        for i in range(20):
            manager.add_message({"role": "user", "content": f"Message {i} with some content"})
        
        # Should have compressed
        assert manager.token_count <= 100
    
    def test_warn_policy(self):
        manager = ContextManager(
            max_tokens=100,
            overflow_policy=OverflowPolicy.WARN,
            overflow_threshold=0.5
        )
        
        with warnings.catch_warnings(record=True) as w:
            warnings.simplefilter("always")
            for i in range(20):
                manager.add_message({"role": "user", "content": f"Message {i}"})
            
            # Should have emitted warnings
            assert len(w) > 0
    
    def test_error_policy(self):
        manager = ContextManager(
            max_tokens=100,
            overflow_policy=OverflowPolicy.ERROR,
            overflow_threshold=0.5
        )
        
        with pytest.raises(OverflowError):
            for i in range(50):
                manager.add_message({"role": "user", "content": f"Message {i} with content"})
    
    def test_truncate_policy(self):
        manager = ContextManager(
            max_tokens=100,
            overflow_policy=OverflowPolicy.TRUNCATE,
            overflow_threshold=0.5
        )
        
        for i in range(20):
            manager.add_message({"role": "user", "content": f"Message {i}"})
        
        # Should have truncated
        assert manager.token_count <= 100


class TestIsNearOverflow:
    """Tests for overflow detection."""
    
    def test_not_near_overflow(self):
        manager = ContextManager(max_tokens=10000)
        manager.add_message({"role": "user", "content": "Hello"})
        
        assert not manager.is_near_overflow()
    
    def test_near_overflow(self):
        manager = ContextManager(max_tokens=50, overflow_threshold=0.5)
        manager._messages = [{"role": "user", "content": "x" * 100}]
        manager._update_token_count()
        
        assert manager.is_near_overflow()
    
    def test_custom_threshold(self):
        manager = ContextManager(max_tokens=100)
        manager.add_message({"role": "user", "content": "x" * 200})
        
        assert manager.is_near_overflow(threshold=0.1)
        assert not manager.is_near_overflow(threshold=0.99)


class TestCompression:
    """Tests for manual compression."""
    
    def test_manual_compress(self):
        manager = ContextManager(
            max_tokens=1000,
            strategy=SlidingWindowStrategy(keep_recent=5),
            overflow_policy=OverflowPolicy.WARN  # Don't auto-compress
        )
        
        for i in range(20):
            manager.add_message({"role": "user", "content": f"Message {i}"})
        
        original_count = len(manager)
        manager.compress()
        
        assert len(manager) < original_count
    
    def test_compress_with_blocks(self):
        manager = ContextManager(
            max_tokens=500,
            strategy=SlidingWindowStrategy(keep_recent=3),
            overflow_policy=OverflowPolicy.WARN
        )
        
        block = MemoryBlock(name="system", content="System prompt " * 10)
        manager.add_block(block)
        
        for i in range(10):
            manager.add_message({"role": "user", "content": f"Message {i}"})
        
        manager.compress()
        
        # Block should still be there
        assert "system" in manager.blocks


class TestRepr:
    """Tests for string representation."""
    
    def test_repr(self):
        manager = ContextManager(max_tokens=8000)
        manager.add_message({"role": "user", "content": "Hello"})
        
        repr_str = repr(manager)
        assert "ContextManager" in repr_str
        assert "messages=1" in repr_str


class TestClearAll:
    """Tests for clear_all method."""
    
    def test_clear_all(self):
        manager = ContextManager()
        manager.add_message({"role": "user", "content": "Hello"})
        manager.add_block(MemoryBlock(name="test", content="Block"))
        
        manager.clear_all()
        
        assert len(manager) == 0
        assert len(manager.blocks) == 0
        assert manager.token_count == 0
