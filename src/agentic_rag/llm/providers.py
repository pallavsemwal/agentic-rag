"""Which providers exist, and how to reach each one.

A model is named "provider:model", for example "anthropic:claude-opus-5-6", "gemini:<model>" or
"local:qwen3-4b". Adding an OpenAI-compatible service is one more row in PROVIDERS. Keys come
from the environment and are never logged.
"""

import os
import time
from dataclasses import dataclass, field

from .anthropic import Anthropic
from .base import LLM, LLMError, Reply, T
from .openai_compatible import OpenAICompatible


@dataclass(frozen=True)
class Service:
    base_url: str
    key: str = ""  # environment variable that holds the key; empty for local servers
    url: str = ""  # environment variable that overrides base_url
    settings: dict = field(default_factory=dict)
    per_minute: float = 0  # requests per minute; 0 means no pacing
    attempts: int = 3
    timeout: float = 120


# Local models run greedily, so that a repeated experiment gives the same answers.
GREEDY = {"temperature": 0, "seed": 0, "max_tokens": 600}
PROVIDERS = {
    "openai": Service("https://api.openai.com/v1/", "OPENAI_API_KEY"),
    # The free tier allows 5 requests a minute, and answers can queue for a minute or fail with
    # "high demand" for several. GEMINI_PER_MINUTE=0 turns the pacing off on a paid key.
    "gemini": Service(
        "https://generativelanguage.googleapis.com/v1beta/openai/",
        "GEMINI_API_KEY",
        settings={"max_tokens": 8000},  # one reply once ran to 40,000 tokens
        per_minute=5,
        attempts=8,
        timeout=300,
    ),
    "groq": Service("https://api.groq.com/openai/v1/", "GROQ_API_KEY"),
    "ollama": Service("http://localhost:11434/v1/", url="OLLAMA_URL", settings=GREEDY),
    "local": Service("http://localhost:8080/v1/", url="LOCAL_LLM_URL", settings=GREEDY),
}


class Retrying:
    """Ask again after a failure that can pass, with a growing pause."""

    def __init__(self, llm: LLM, attempts: int = 3, pause: float = 1.0):
        self.llm, self.attempts, self.pause = llm, attempts, pause
        self.name = llm.name

    def generate(self, system: str, user: str, schema: type[T]) -> Reply[T]:
        for attempt in range(1, self.attempts + 1):
            try:
                return self.llm.generate(system, user, schema)
            except LLMError as e:
                if not e.retryable or attempt == self.attempts:
                    raise
                time.sleep(max(e.wait, self.pause * 2 ** (attempt - 1)))
        raise AssertionError("unreachable")


def connect(name: str) -> LLM:
    provider, _, model = name.partition(":")
    if not model:
        raise ValueError(f"name a model as provider:model, not {name!r}")
    if provider == "anthropic":
        return Retrying(Anthropic(model))
    if provider not in PROVIDERS:
        known = ", ".join(["anthropic", *PROVIDERS])
        raise ValueError(f"unknown provider {provider!r}; known: {known}")
    service = PROVIDERS[provider]
    key = os.environ.get(service.key, "") if service.key else ""
    if service.key and not key:
        raise ValueError(f"{provider} needs the environment variable {service.key}")
    base_url = os.environ.get(service.url, "") if service.url else ""
    per_minute = float(os.environ.get(f"{provider.upper()}_PER_MINUTE", service.per_minute))
    llm = OpenAICompatible(
        name,
        model,
        base_url or service.base_url,
        key,
        service.settings,
        service.timeout,
        per_minute=per_minute,
    )
    return Retrying(llm, service.attempts)
