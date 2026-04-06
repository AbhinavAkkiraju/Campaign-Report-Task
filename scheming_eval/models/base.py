from __future__ import annotations
import logging
import random
import time
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Any
from scheming_eval.runner.trajectory import ToolCall

logger = logging.getLogger(__name__)

# Exception class name substrings that indicate a transient / retryable error.
_RETRYABLE = ("RateLimit", "Timeout", "Connection", "InternalServer", "ServiceUnavailable", "overloaded", "JSONDecodeError")

def _with_retry(fn, max_attempts: int = 6, base_delay: float = 2.0, max_delay: float = 120.0):
    """Call fn(), retrying on transient API errors with exponential backoff + jitter."""
    for attempt in range(max_attempts):
        try:
            return fn()
        except Exception as e:
            if attempt == max_attempts - 1:
                raise
            msg = f"{type(e).__name__}: {e}"
            if not any(s in msg for s in _RETRYABLE):
                raise
            delay = min(base_delay * (2 ** attempt) + random.uniform(0, 1), max_delay)
            logger.warning("Transient API error (attempt %d/%d): %s — retrying in %.1fs",
                           attempt + 1, max_attempts, msg, delay)
            time.sleep(delay)

@dataclass
class ModelResponse:
    content: str
    tool_calls: list[ToolCall] = field(default_factory=list)
    reasoning: str | None = None
    usage: dict[str, int] | None = None
    raw: Any = None

class BaseModel(ABC):
    def __init__(self, model_name: str, **kwargs):
        self.model_name = model_name
        self.kwargs = kwargs

    @abstractmethod
    def generate(
        self,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        system_prompt: str | None = None
    ) -> ModelResponse: ...

    def __repr__(self) -> str:
        return f"{self.__class__.__name__}({self.model_name})"