"""An HTTP client that waits between requests to the same host and retries transient errors.

arXiv publishes its limits (API terms: 1 request / 3 s; arxiv.org robots.txt: Crawl-delay 15)
and blocks clients that ignore them, so rate limiting is part of correctness here.
"""

import time
from collections.abc import Callable
from types import TracebackType
from typing import Self
from urllib.parse import urlsplit

import httpx

USER_AGENT = "PaperPilot/0.1 (academic research project)"
RETRY_STATUSES = {429, 500, 502, 503, 504}


class PoliteClient:
    def __init__(
        self,
        delays: dict[str, float],
        default_delay: float = 3.0,
        max_retries: int = 3,
        *,
        transport: httpx.BaseTransport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self._delays = delays
        self._default_delay = default_delay
        self._max_retries = max_retries
        self._sleep = sleep
        self._clock = clock
        self._last_request: dict[str, float] = {}
        self._client = httpx.Client(
            headers={"User-Agent": USER_AGENT}, timeout=60.0, transport=transport
        )

    def get(self, url: str, *, follow_redirects: bool = False) -> httpx.Response:
        """GET `url`. Retries 429/5xx and network errors with exponential backoff.

        Redirects are off by default: following one could hit a different host
        without waiting for that host's delay.
        """
        host = urlsplit(url).hostname or ""
        for attempt in range(self._max_retries + 1):
            self._wait_turn(host)
            try:
                response = self._client.get(url, follow_redirects=follow_redirects)
            except httpx.TransportError:
                if attempt == self._max_retries:
                    raise
                self._sleep(5.0 * 2**attempt)
                continue
            if response.status_code in RETRY_STATUSES and attempt < self._max_retries:
                retry_after = response.headers.get("Retry-After", "")
                self._sleep(float(retry_after) if retry_after.isdigit() else 5.0 * 2**attempt)
                continue
            return response
        raise AssertionError("unreachable")

    def _wait_turn(self, host: str) -> None:
        delay = self._delays.get(host, self._default_delay)
        last = self._last_request.get(host)
        if last is not None:
            remaining = delay - (self._clock() - last)
            if remaining > 0:
                self._sleep(remaining)
        self._last_request[host] = self._clock()

    def close(self) -> None:
        self._client.close()

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc: BaseException | None,
        tb: TracebackType | None,
    ) -> None:
        self.close()
