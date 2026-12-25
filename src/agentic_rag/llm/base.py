"""What the rest of the code may assume about a language model.

A provider takes a system prompt, a user prompt and a Pydantic model, and returns an instance
of that model with token counts and timing. Nothing outside this package knows which provider
answered.
"""

from dataclasses import dataclass
from typing import Generic, Protocol, TypeVar

from pydantic import BaseModel

T = TypeVar("T", bound=BaseModel)


class LLMError(RuntimeError):
    """The provider gave no usable answer. `retryable` says whether asking again could help.

    `raw` is the text the model did return, if any, for debugging. `wait` is how many seconds
    the provider asked for before the next try.
    """

    def __init__(self, message: str, retryable: bool = False, raw: str = "", wait: float = 0):
        super().__init__(message)
        self.retryable, self.raw, self.wait = retryable, raw, wait


class QuotaExhausted(LLMError):
    """The daily allowance is used up, so every further question today would fail as well."""


@dataclass
class Reply(Generic[T]):
    output: T
    model: str  # the model that answered, which can differ from the one asked for
    input_tokens: int
    output_tokens: int
    seconds: float


class LLM(Protocol):
    name: str  # "provider:model"

    def generate(self, system: str, user: str, schema: type[T]) -> Reply[T]: ...


def strict_schema(schema: type[BaseModel]) -> dict:
    """JSON Schema in the form every provider accepts: all fields required, nothing extra."""

    def tighten(node):
        if isinstance(node, dict):
            node = {k: tighten(v) for k, v in node.items() if k != "default"}
            if node.get("type") == "object":
                node["required"] = list(node.get("properties", {}))
                node["additionalProperties"] = False
        elif isinstance(node, list):
            node = [tighten(v) for v in node]
        return node

    return tighten(schema.model_json_schema())
