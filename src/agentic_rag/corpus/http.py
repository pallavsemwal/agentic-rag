"""HTTP client that respects the rate limit the server reports."""

import time
from collections.abc import Callable

import httpx

RETRY_STATUS = {429, 500, 502, 503, 504}


def wait_from_headers(headers: httpx.Headers, now: float, reserve: int = 5) -> float:
    """Seconds to pause before the next request, from X-RateLimit-* headers."""
    try:
        remaining = int(headers["x-ratelimit-remaining"])
        reset = float(headers["x-ratelimit-reset"])
    except (KeyError, ValueError):
        return 0.0
    return max(0.0, reset - now + 1) if remaining <= reserve else 0.0


class PoliteClient:
    """Sequential client with a minimum gap, header-based pauses and bounded retries."""

    def __init__(
        self,
        client: httpx.Client | None = None,
        min_gap: float = 0.3,
        retries: int = 3,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.time,
    ):
        self._client = client or httpx.Client(
            timeout=120, headers={"User-Agent": "agentic-rag-corpus/0.1"}
        )
        self._min_gap, self._retries = min_gap, retries
        self._sleep, self._clock = sleep, clock
        self._not_before = 0.0

    def get(self, url: str) -> httpx.Response:
        """GET, following redirects by hand so that rate headers on the first hop are seen."""
        for attempt in range(self._retries + 1):
            delay = self._not_before - self._clock()
            if delay > 0:
                self._sleep(delay)
            try:
                response = self._client.get(url, follow_redirects=False)
                self._note_limits(response)
                hops = 0
                while response.next_request is not None and hops < 5:
                    response = self._client.send(response.next_request, follow_redirects=False)
                    hops += 1
            except httpx.TransportError:
                if attempt == self._retries:
                    raise
                self._sleep(2**attempt)
                continue
            if response.status_code not in RETRY_STATUS or attempt == self._retries:
                return response
            self._sleep(_retry_after(response) or 2**attempt)
        raise AssertionError("unreachable")

    def _note_limits(self, response: httpx.Response) -> None:
        now = self._clock()
        pause = wait_from_headers(response.headers, now)
        self._not_before = now + max(self._min_gap, pause)


def _retry_after(response: httpx.Response) -> float | None:
    value = response.headers.get("retry-after", "")
    return min(float(value), 900.0) if value.isdigit() else None
