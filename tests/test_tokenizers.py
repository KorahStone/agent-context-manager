"""Tests for tokenizer implementations."""

import pytest
from agent_context_manager.tokenizers import (
    SimpleTokenizer,
    TiktokenTokenizer,
    ClaudeTokenizer,
    get_tokenizer,
    Tokenizer,
)


class TestSimpleTokenizer:
    """Tests for SimpleTokenizer."""
    
    def test_empty_string(self):
        tokenizer = SimpleTokenizer()
        assert tokenizer.count_tokens("") == 0
    
    def test_basic_counting(self):
        tokenizer = SimpleTokenizer(chars_per_token=4.0)
        # 19 chars / 4 = 4 tokens (int truncation)
        assert tokenizer.count_tokens("Hello, how are you?") == 4
    
    def test_long_text(self):
        tokenizer = SimpleTokenizer(chars_per_token=4.0)
        text = "a" * 100
        assert tokenizer.count_tokens(text) == 25
    
    def test_custom_ratio(self):
        tokenizer = SimpleTokenizer(chars_per_token=2.0)
        # 19 chars / 2 = 9 tokens (int truncation)
        assert tokenizer.count_tokens("Hello, how are you?") == 9
    
    def test_minimum_one_token(self):
        tokenizer = SimpleTokenizer()
        # Even a single char should count as 1 token
        assert tokenizer.count_tokens("a") == 1


class TestTiktokenTokenizer:
    """Tests for TiktokenTokenizer."""
    
    def test_empty_string(self):
        tokenizer = TiktokenTokenizer()
        assert tokenizer.count_tokens("") == 0
    
    def test_basic_text(self):
        tokenizer = TiktokenTokenizer()
        # Should return a reasonable count (will use fallback if tiktoken not installed)
        count = tokenizer.count_tokens("Hello, how are you?")
        assert count > 0
    
    def test_different_models(self):
        gpt4 = TiktokenTokenizer("gpt-4")
        gpt35 = TiktokenTokenizer("gpt-3.5-turbo")
        # Both should work
        assert gpt4.count_tokens("test") > 0
        assert gpt35.count_tokens("test") > 0


class TestClaudeTokenizer:
    """Tests for ClaudeTokenizer."""
    
    def test_empty_string(self):
        tokenizer = ClaudeTokenizer()
        assert tokenizer.count_tokens("") == 0
    
    def test_basic_text(self):
        tokenizer = ClaudeTokenizer()
        count = tokenizer.count_tokens("Hello, how are you?")
        assert count > 0


class TestGetTokenizer:
    """Tests for get_tokenizer factory function."""
    
    def test_none_returns_simple(self):
        tokenizer = get_tokenizer(None)
        assert isinstance(tokenizer, SimpleTokenizer)
    
    def test_gpt_returns_tiktoken(self):
        tokenizer = get_tokenizer("gpt-4")
        assert isinstance(tokenizer, TiktokenTokenizer)
    
    def test_claude_returns_claude(self):
        tokenizer = get_tokenizer("claude-3")
        assert isinstance(tokenizer, ClaudeTokenizer)
    
    def test_unknown_returns_simple(self):
        tokenizer = get_tokenizer("unknown-model")
        assert isinstance(tokenizer, SimpleTokenizer)


class TestTokenizerMessageCounting:
    """Tests for message token counting."""
    
    def test_count_message_tokens(self):
        tokenizer = SimpleTokenizer()
        msg = {"role": "user", "content": "Hello world"}
        count = tokenizer.count_message_tokens(msg)
        # Should include content tokens plus overhead
        assert count > 0
    
    def test_count_empty_content(self):
        tokenizer = SimpleTokenizer()
        msg = {"role": "user", "content": ""}
        count = tokenizer.count_message_tokens(msg)
        # Should still have overhead tokens
        assert count >= 4
    
    def test_count_none_content(self):
        tokenizer = SimpleTokenizer()
        msg = {"role": "user", "content": None}
        count = tokenizer.count_message_tokens(msg)
        assert count >= 4
    
    def test_count_messages_tokens(self):
        tokenizer = SimpleTokenizer()
        messages = [
            {"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hi"},
            {"role": "assistant", "content": "Hello!"},
        ]
        count = tokenizer.count_messages_tokens(messages)
        assert count > 0
    
    def test_count_message_with_tool_calls(self):
        tokenizer = SimpleTokenizer()
        msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {
                    "function": {
                        "name": "get_weather",
                        "arguments": '{"location": "NYC"}'
                    }
                }
            ]
        }
        count = tokenizer.count_message_tokens(msg)
        # Should include tool call tokens
        assert count > 4
