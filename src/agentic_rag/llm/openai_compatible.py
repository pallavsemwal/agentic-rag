"""Any service that speaks the OpenAI chat completions format, hosted or local."""

import json
import re
import time

import httpx
from pydantic import ValidationError

from .base import LLMError, QuotaExhausted, Reply, T, strict_schema

# Gemini names the quota and the pause inside the error body rather than in headers.
PER_DAY = re.compile(r'"quotaId":\s*"[^"]*PerDay')
RETRY_DELAY = re.compile(r'"retryDelay":\s*"([\d.]+)s"')


class OpenAICompatible:
    def __init__(
        self,
        name: str,
        model: str,
        base_url: str,
        api_key: str = "",
        settings: dict | None = None,
        timeout: float = 120,
        per_minute: float = 0,
        transport: httpx.BaseTransport | None = None,
    ):
        self.name, self.model, self.settings = name, model, settings or {}
        self.gap = 60 / per_minute if per_minute else 0
        self.next_start = 0.0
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
        # Pacing happens before the clock starts, so it does not count as model latency.
        time.sleep(max(0, self.next_start - time.monotonic()))
        self.next_start = time.monotonic() + self.gap
        started = time.perf_counter()
        try:
            response = self.http.post("chat/completions", json=request)
        except httpx.TransportError as e:
            raise LLMError(f"{self.name}: {type(e).__name__}", retryable=True) from e
        if response.is_error:
            message = f"{self.name}: HTTP {response.status_code} {response.text[:300]}"
            used_up = response.status_code == 429 and PER_DAY.search(response.text)
            if used_up or response.status_code == 402:  # 402: no prepaid credit left
                raise QuotaExhausted(message, raw=response.text)
            delay = RETRY_DELAY.search(response.text)
            raise LLMError(
                message,
                retryable=response.status_code == 429 or response.status_code >= 500,
                raw=response.text,
                wait=float(delay[1]) if delay else 0,
            )
        try:
            body = response.json()
            choice = body["choices"][0]
            text = choice["message"].get("content") or ""
        except (json.JSONDecodeError, KeyError, IndexError) as e:
            raise LLMError(f"{self.name}: unexpected response format") from e
        if choice.get("finish_reason") != "stop":
            reason = choice.get("finish_reason")
            # A reply that repeats itself until the limit is a matter of chance; asking again helps.
            raise LLMError(f"{self.name}: stopped with {reason}", reason == "length", text)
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
