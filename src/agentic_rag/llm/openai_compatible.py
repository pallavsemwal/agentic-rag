"""Any service that speaks the OpenAI chat completions format, hosted or local."""

import json
import time

import httpx
from pydantic import ValidationError

from .base import LLMError, Reply, T, strict_schema


class OpenAICompatible:
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key: str = "",
        settings: dict | None = None,
        timeout: float = 120,
        transport: httpx.BaseTransport | None = None,
    ):
        self.name, self.model, self.settings = name, model, settings or {}
        headers = {"Authorization": f"Bearer {api_key}"} if api_key else {}
        self.http = httpx.Client(
            base_url=base_url, headers=headers, timeout=timeout, transport=transport
        )

    def generate(self, system: str, user: str, schema: type[T]) -> Reply[T]:
        request = {
            "model": self.model,
            "messages": [
                {"role": "system", "content": system},
                {"role": "user", "content": user},
            ],
            "response_format": {
                "type": "json_schema",
                "json_schema": {
                    "name": schema.__name__,
                    "strict": True,
                    "schema": strict_schema(schema),
                },
            },
            **self.settings,
        }
        started = time.perf_counter()
        try:
            response = self.http.post("chat/completions", json=request)
        except httpx.TransportError as e:
            raise LLMError(f"{self.name}: {type(e).__name__}", retryable=True) from e
        if response.is_error:
            retry = response.status_code == 429 or response.status_code >= 500
            message = f"{self.name}: HTTP {response.status_code} {response.text[:300]}"
            raise LLMError(message, retry, response.text)
        try:
            body = response.json()
            choice = body["choices"][0]
            text = choice["message"].get("content") or ""
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            raise LLMError(f"{self.name}: unexpected response format") from e
        if choice.get("finish_reason") != "stop":
            raise LLMError(f"{self.name}: stopped with {choice.get('finish_reason')}", raw=text)
        try:
            output = schema.model_validate_json(text)
        except ValidationError as e:
            raise LLMError(f"{self.name}: answer does not fit the schema", True, text) from e
        usage = body.get("usage") or {}
        return Reply(
            output,
            body.get("model") or self.model,
            usage.get("prompt_tokens", 0),
            usage.get("completion_tokens", 0),
            time.perf_counter() - started,
        )
