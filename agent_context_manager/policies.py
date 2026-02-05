"""Overflow handling policies for context management."""

from enum import Enum, auto


class OverflowPolicy(Enum):
    """Policy for handling context overflow.
    
    Attributes:
        COMPRESS: Automatically compress when threshold is reached.
        WARN: Emit a warning but don't auto-compress.
        ERROR: Raise an exception when overflow occurs.
        TRUNCATE: Simply drop oldest messages without smart compression.
    """
    COMPRESS = auto()
    WARN = auto()
    ERROR = auto()
    TRUNCATE = auto()
