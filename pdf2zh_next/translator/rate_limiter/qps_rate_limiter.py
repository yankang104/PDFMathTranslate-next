import threading
import time
from collections import deque
from urllib.parse import urlsplit

from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter


def quota_key(config):
    """Group aliases of a gateway within this job only. Never serialize this key."""
    if isinstance(config, OpenAISettings):
        url = urlsplit(config.openai_base_url or "https://api.openai.com/v1")
        port = url.port or (443 if url.scheme == "https" else 80)
        return url.scheme, url.hostname, port, config.openai_api_key
    return None


class RequestWindow:
    """One provider's rolling minute and cooldown, shared within a PDF job."""

    def __init__(self, rpm: int = 0):
        self.lock = threading.Lock()
        self.rpm = rpm
        self.starts = deque()
        self.cooldown_until = 0.0
        self.failure = None

    def defer(self, seconds: float):
        with self.lock:
            self.cooldown_until = max(self.cooldown_until, time.monotonic() + seconds)

    def stop(self, reason: str):
        with self.lock:
            self.failure = reason

    def ready_at(self, now: float) -> float:
        """Called under the owning scheduler's lock, including during pool selection."""
        if self.failure:
            raise RuntimeError(self.failure)
        while self.starts and self.starts[0] + 60 <= now:
            self.starts.popleft()
        if self.rpm and len(self.starts) >= self.rpm:
            return max(self.cooldown_until, self.starts[0] + 60)
        return self.cooldown_until

    def acquire(self, now: float, earliest: float = 0) -> float:
        """Caller holds the scheduling lock. Only charge a permit usable now."""
        ready = max(earliest, self.ready_at(now))
        if ready > now:
            return ready - now
        if self.rpm:
            self.starts.append(now)
        return 0.0


class QPSRateLimiter(BaseRateLimiter):
    """Pace requests by QPS while respecting the shared provider window."""

    def __init__(self, max_qps: int, window: RequestWindow | None = None, *, rpm: int = 0):
        self.window = window or RequestWindow(rpm)
        self.set_max_qps(max_qps)
        self.checkpoint = None
        self.next_request_time = time.monotonic()

    def with_shared_quota(self, max_qps: int):
        return QPSRateLimiter(max_qps, self.window)

    def stop_requests(self, reason: str):
        self.window.stop(reason)

    def defer_requests(self, seconds: float):
        self.window.defer(seconds)

    def wait(self, rate_limit_params: dict = None):
        budget = (rate_limit_params or {}).get("author_timeout")
        deadline = time.monotonic() + budget if budget else None
        self.wait_until_allowed(deadline)

    def wait_until_allowed(self, deadline=None):
        while True:
            if self.checkpoint:
                self.checkpoint()
            with self.window.lock:
                now = time.monotonic()
                if deadline is not None and now >= deadline:
                    raise TimeoutError("Author translation deadline")
                delay = self.window.acquire(now, self.next_request_time)
                if not delay:
                    self.next_request_time = now + self.min_interval
                    return deadline - now if deadline is not None else None
            if deadline is not None and now + delay >= deadline:
                raise TimeoutError("Author translation deadline")
            # Sleeping outside the lock lets peers publish a new cooldown immediately.
            time.sleep(min(delay, 0.2) if self.checkpoint else delay)

    def set_max_qps(self, max_qps: int):
        if max_qps <= 0:
            raise ValueError("max_qps must be a positive number")
        with self.window.lock:
            self.max_qps = max_qps
            self.min_interval = 1.0 / max_qps
