"""Claude, through the official SDK."""

import json
import time

import anthropic
from pydantic import ValidationError

from .base import LLMError, Reply, T, strict_schema

# A safety classifier can decline a request. For these models the API can then answer with
# another Claude model in the same call; `Reply.model` records which one did.
WITH_FALLBACK = (
    "claude-opus-5-6",
    "claude-opus-5-5",
    "claude-opus-5",
    "claude-sonnet-5-6",
    "claude-sonnet-5-5",
    "claude-fable-5-1",
    "claude-fable-5-2",
)


class Anthropic:
    def __init__(
        self, model: str, effort: str = "medium", client: anthropic.Anthropic | None = None
    ):
        self.model, self.effort = model, effort
        self.name = f"anthropic:{model}"
        self.client = client or anthropic.Anthropic(timeout=120)

    def generate(self, system: str, user: str, schema: type[T]) -> Reply[T]:
        request = {
            "model": self.model,
            "max_tokens": 16000,
            "system": system,
            "messages": [{"role": "user", "content": user}],
            "output_config": {
                "effort": self.effort,
                "format": {"type": "json_schema", "schema": strict_schema(schema)},
            },
        }
        started = time.perf_counter()
        try:
            if self.model in WITH_FALLBACK:
                response = self.client.beta.messages.create(
                    **request, betas=["server-side-fallback-2026-07-01"], fallbacks="default"
                )
            else:
                response = self.client.messages.create(**request)
        except (anthropic.APIConnectionError, anthropic.RateLimitError) as e:
            raise LLMError(f"{self.name}: {e}", retryable=True) from e
        except anthropic.APIStatusError as e:
            raise LLMError(f"{self.name}: {e}", retryable=e.status_code >= 500) from e
        except anthropic.AnthropicError as e:  # no credentials, for example
            raise LLMError(f"{self.name}: {e}") from e
        if response.stop_reason != "end_turn":
            retry = response.stop_reason == "schema_enforcement_failed"
            raise LLMError(f"{self.name}: stopped with {response.stop_reason}", retryable=retry)
        text = next((b.text for b in reversed(response.content) if b.type == "text"), "")
        try:
            output = schema.model_validate(json.loads(text))
        except (json.JSONDecodeError, ValidationError) as e:
            raise LLMError(f"{self.name}: answer does not fit the schema", retryable=True) from e
        usage = response.usage
        return Reply(
            output,
            response.model,
            usage.input_tokens
            + (usage.cache_read_input_tokens or 0)
            + (usage.cache_creation_input_tokens or 0),
            usage.output_tokens,
            time.perf_counter() - started,
        )
