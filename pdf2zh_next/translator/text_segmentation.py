"""Bounded text requests with one cache entry per complete translation."""

import logging
from collections.abc import Iterator
from contextvars import ContextVar

import requests
from tenacity import before_sleep_log
from tenacity import retry
from tenacity import retry_if_exception
from tenacity import stop_after_attempt
from tenacity import wait_exponential

logger = logging.getLogger(__name__)


def iter_text_chunks(text: str, max_length: int) -> Iterator[str]:
    """Keep whitespace at split points separate from text a service may trim."""
    if max_length < 1:
        raise ValueError("max_length must be positive")
    start = 0
    while start < len(text):
        end = min(start + max_length, len(text))
        if text[start].isspace():
            end = start + 1
            while end < len(text) and text[end].isspace():
                end += 1
        else:
            if end < len(text) and not text[end].isspace():
                boundary = end
                while boundary > start and not text[boundary - 1].isspace():
                    boundary -= 1
                if boundary > start:
                    end = boundary
            while text[end - 1].isspace():
                end -= 1
        yield text[start:end]
        start = end


class _PacedAdapter:
    """Wrap a requests transport so redirects and retries each acquire a permit."""

    def __init__(self, adapter, wait):
        self.adapter = adapter
        self.wait = wait

    def send(self, request, **kwargs):
        self.wait(_limit_params.get())
        return self.adapter.send(request, **kwargs)

    def close(self):
        self.adapter.close()


_limit_params = ContextVar("limit_params", default=None)


class SegmentedRequests:
    """Charge the transport for each send instead of charging an entire text job."""

    def __init__(self, wait):
        self.session = requests.Session()
        for prefix, adapter in list(self.session.adapters.items()):
            self.session.mount(prefix, _PacedAdapter(adapter, wait))

    @staticmethod
    def passthrough(text):
        return text.isspace()

    @staticmethod
    def dispatch(translate, text, rate_limit_params):
        return translate(text, rate_limit_params)


def _retryable(error):
    if isinstance(error, requests.HTTPError) and error.response is not None:
        return (
            error.response.status_code in (408, 429)
            or error.response.status_code >= 500
        )
    return isinstance(error, (requests.RequestException, IndexError, KeyError))


@retry(
    retry=retry_if_exception(_retryable),
    stop=stop_after_attempt(5),
    wait=wait_exponential(multiplier=1, min=1, max=15),
    before_sleep=before_sleep_log(logger, logging.WARNING),
    reraise=True,
)
def _request_chunk(translate_chunk, text):
    return translate_chunk(text)


def translate_chunks(text, max_length, translate_chunk, rate_limit_params):
    token = _limit_params.set(rate_limit_params)
    try:
        result = []
        for chunk in iter_text_chunks(text, max_length):
            if chunk.isspace():
                result.append(chunk)
                continue
            translated = _request_chunk(translate_chunk, chunk)
            if not translated or not translated.strip():
                raise ValueError("Service returned no translation text for a segment")
            result.append(translated)
        return "".join(result)
    finally:
        _limit_params.reset(token)
