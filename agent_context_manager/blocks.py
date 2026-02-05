"""Memory blocks for structured context management."""

from dataclasses import dataclass, field
from typing import Optional, TYPE_CHECKING

if TYPE_CHECKING:
    from .strategies import CompressionStrategy


@dataclass
class MemoryBlock:
    """A structured unit of context with size limits and priority.
    
    Memory blocks allow you to organize context into logical sections,
    each with its own size limit and compression behavior.
    
    Attributes:
        name: Unique identifier for this block.
        content: The text content of this block.
        max_tokens: Maximum tokens this block can use.
        priority: Priority for compression (1.0 = never compress, 0.0 = compress first).
        strategy: Optional compression strategy specific to this block.
        read_only: If True, only the developer can modify this block.
        description: Optional description of the block's purpose.
    """
    
    name: str
    content: str = ""
    max_tokens: Optional[int] = None
    priority: float = 0.5
    strategy: Optional["CompressionStrategy"] = None
    read_only: bool = False
    description: str = ""
    
    # Internal tracking
    _token_count: int = field(default=0, repr=False)
    
    def update(self, content: str) -> None:
        """Update the block's content.
        
        Args:
            content: New content for the block.
            
        Raises:
            ValueError: If block is read-only.
        """
        if self.read_only:
            raise ValueError(f"Cannot modify read-only block: {self.name}")
        self.content = content
    
    def append(self, content: str, separator: str = "\n") -> None:
        """Append content to the block.
        
        Args:
            content: Content to append.
            separator: Separator between existing and new content.
            
        Raises:
            ValueError: If block is read-only.
        """
        if self.read_only:
            raise ValueError(f"Cannot modify read-only block: {self.name}")
        
        if self.content:
            self.content = f"{self.content}{separator}{content}"
        else:
            self.content = content
    
    def clear(self) -> None:
        """Clear the block's content.
        
        Raises:
            ValueError: If block is read-only.
        """
        if self.read_only:
            raise ValueError(f"Cannot modify read-only block: {self.name}")
        self.content = ""
        self._token_count = 0
    
    def to_message(self, role: str = "system") -> dict:
        """Convert block to a chat message format.
        
        Args:
            role: The role for the message.
            
        Returns:
            A message dict with role and content.
        """
        return {"role": role, "content": self.content}
    
    def __len__(self) -> int:
        """Return the character length of the content."""
        return len(self.content)
