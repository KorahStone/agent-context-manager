"""Tests for MemoryBlock."""

import pytest
from agent_context_manager import MemoryBlock


class TestMemoryBlock:
    """Tests for MemoryBlock functionality."""
    
    def test_create_block(self):
        block = MemoryBlock(name="test", content="Hello")
        assert block.name == "test"
        assert block.content == "Hello"
    
    def test_default_values(self):
        block = MemoryBlock(name="test")
        assert block.content == ""
        assert block.max_tokens is None
        assert block.priority == 0.5
        assert not block.read_only
    
    def test_update(self):
        block = MemoryBlock(name="test", content="Initial")
        block.update("Updated")
        assert block.content == "Updated"
    
    def test_update_readonly(self):
        block = MemoryBlock(name="test", content="Initial", read_only=True)
        
        with pytest.raises(ValueError):
            block.update("Updated")
    
    def test_append(self):
        block = MemoryBlock(name="test", content="First")
        block.append("Second")
        assert block.content == "First\nSecond"
    
    def test_append_custom_separator(self):
        block = MemoryBlock(name="test", content="First")
        block.append("Second", separator=" | ")
        assert block.content == "First | Second"
    
    def test_append_to_empty(self):
        block = MemoryBlock(name="test")
        block.append("Content")
        assert block.content == "Content"
    
    def test_append_readonly(self):
        block = MemoryBlock(name="test", content="Initial", read_only=True)
        
        with pytest.raises(ValueError):
            block.append("More")
    
    def test_clear(self):
        block = MemoryBlock(name="test", content="Content")
        block.clear()
        assert block.content == ""
    
    def test_clear_readonly(self):
        block = MemoryBlock(name="test", content="Content", read_only=True)
        
        with pytest.raises(ValueError):
            block.clear()
    
    def test_to_message(self):
        block = MemoryBlock(name="test", content="Hello")
        msg = block.to_message()
        
        assert msg["role"] == "system"
        assert msg["content"] == "Hello"
    
    def test_to_message_custom_role(self):
        block = MemoryBlock(name="test", content="Hello")
        msg = block.to_message(role="user")
        
        assert msg["role"] == "user"
    
    def test_len(self):
        block = MemoryBlock(name="test", content="Hello")
        assert len(block) == 5
    
    def test_priority(self):
        high = MemoryBlock(name="high", priority=1.0)
        low = MemoryBlock(name="low", priority=0.1)
        
        assert high.priority > low.priority
    
    def test_description(self):
        block = MemoryBlock(
            name="user_profile",
            content="...",
            description="Stores user preferences and info"
        )
        assert block.description == "Stores user preferences and info"
