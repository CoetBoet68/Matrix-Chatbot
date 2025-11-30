from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Literal, Any, Dict, Optional

Role = Literal["system", "user", "assistant", "tool"]


@dataclass
class ChatMessage:
    role: Role
    content: str
    metadata: Optional[Dict[str, Any]] = None


@dataclass
class MessageHistory:
    messages: List[ChatMessage] = field(default_factory=list)

    def add(
        self,
        role: Role,
        content: str,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> None:
        self.messages.append(ChatMessage(role=role, content=content, metadata=metadata))

    def last_n(self, n: int = 6) -> List[ChatMessage]:
        if n <= 0:
            return []
        return self.messages[-n:]
