import logging
import math
import time
from email.utils import parsedate_to_datetime
from hashlib import sha256
from urllib.parse import urlsplit

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import ANTHROPIC_MESSAGES_PROTOCOL
from pdf2zh_next.config.translate_engine_model import OPENAI_RESPONSES_PROTOCOL
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from tenacity import RetryCallState
from tenacity import retry
from tenacity import retry_if_exception
from tenacity import stop_after_attempt
from tenacity import wait_exponential_jitter

logger = logging.getLogger(__name__)

_JSON_MODE_INSTRUCTION = "Return only valid JSON without Markdown code fences."
_BACKOFF = wait_exponential_jitter(initial=1, max=12, jitter=1)


def _retry_delay(error: BaseException) -> float | None:
    response = getattr(error, "response", None)
    if response is None:
        return None
    for header, divisor in (("retry-after-ms", 1000), ("retry-after", 1)):
        value = response.headers.get(header)
        if value is None:
            continue
        try:
            delay = float(value) / divisor
        except ValueError:
            if header != "retry-after":
                continue
            try:
                delay = parsedate_to_datetime(value).timestamp() - time.time()
            except (ValueError, TypeError, OverflowError, OSError):
                continue
        if math.isfinite(delay) and delay >= 0:
            return delay
    return None


def _should_retry_gateway_failure(error: BaseException) -> bool:
    if isinstance(error, (openai.APIConnectionError, httpx.TransportError)):
        return True
    if not isinstance(error, (openai.APIStatusError, httpx.HTTPStatusError)):
        return False
    response = error.response
    directive = response.headers.get("x-should-retry", "").strip().lower()
    if directive == "false" or (_retry_delay(error) or 0) > 60:
        return False
    return directive == "true" or response.status_code in (408, 409, 429) or response.status_code >= 500


def _wait_for_retry(state: RetryCallState) -> float:
    delay = _retry_delay(state.outcome.exception())
    return _BACKOFF(state) if delay is None else delay


def _log_gateway_retry(state: RetryCallState) -> None:
    logger.warning(
        "Translation request failed (%s). Retrying in %.1f seconds.",
        getattr(getattr(state.outcome.exception(), "response", None), "status_code", "connection"),
        state.next_action.sleep,
    )


class OpenAITranslator(BaseTranslator):
    # https://github.com/openai/openai-python
    name = "openai"

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
    ):
        super().__init__(settings, rate_limiter)
        engine = settings.translate_engine_settings
        self.timeout = engine.openai_timeout
        self.api_protocol = engine._openai_compatible_api_protocol
        base_url = engine.openai_base_url
        query = None
        if self.api_protocol:
            base_url, query = self._native_base_url(base_url)
            self.add_cache_impact_parameters("api_protocol", self.api_protocol)
        limits = httpx.Limits(max_connections=None, max_keepalive_connections=None)
        if self.api_protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            self.client = httpx.Client(
                base_url=base_url,
                params=query,
                headers={
                    "x-api-key": engine.openai_api_key,
                    "anthropic-version": "2023-06-01",
                },
                timeout=float(self.timeout) if self.timeout else openai.DEFAULT_TIMEOUT,
                limits=limits,
            )
        else:
            self.client = openai.OpenAI(
                max_retries=0,  # One retry budget across all protocols.
                base_url=base_url,
                api_key=engine.openai_api_key,
                timeout=float(self.timeout) if self.timeout else openai.NOT_GIVEN,
                http_client=httpx.Client(limits=limits, params=query),
            )
        endpoint = self.client.base_url.copy_with(fragment=None)
        if query:
            endpoint = endpoint.copy_merge_params(query)
        # Preserve gateway routing while keeping URL credentials out of SQLite.
        self.add_cache_impact_parameters(
            "endpoint_fingerprint", sha256(str(endpoint).encode("utf-8")).hexdigest()
        )

        self.options = {}
        self.temperature = engine.openai_temperature
        self.reasoning_effort = engine.openai_reasoning_effort
        self.send_temperature = engine.openai_send_temprature
        self.send_reasoning_effort = engine.openai_send_reasoning_effort
        self.extra_body = engine._openai_extra_body

        if self.send_temperature and self.temperature:
            self.add_cache_impact_parameters("temperature", self.temperature)
            self.options["temperature"] = float(self.temperature)
        if self.send_reasoning_effort and self.reasoning_effort:
            self.add_cache_impact_parameters("reasoning_effort", self.reasoning_effort)
            self.options["reasoning_effort"] = self.reasoning_effort
        if self.extra_body:
            self.add_cache_impact_parameters("extra_body", self.extra_body)
            self.options["extra_body"] = self.extra_body

        self.model = engine.openai_model
        self.add_cache_impact_parameters("model", self.model)
        self.add_cache_impact_parameters("prompt", self.prompt(""))
        self.token_count = AtomicInteger()
        self.prompt_token_count = AtomicInteger()
        self.completion_token_count = AtomicInteger()
        self.cache_hit_prompt_token_count = AtomicInteger()

        self.enable_json_mode = engine.openai_enable_json_mode
        if self.enable_json_mode:
            self.add_cache_impact_parameters("enable_json_mode", self.enable_json_mode)

    @staticmethod
    def _native_base_url(base_url: str) -> tuple[str, str]:
        """Keep a gateway's explicit prefix or default a bare host to /v1."""
        url = urlsplit(base_url)
        path = url.path.rstrip("/") or "/v1"
        for suffix in ("/chat/completions", "/responses", "/messages"):
            if path.endswith(suffix):
                path = path.removesuffix(suffix)
                break
        return url._replace(path=path, query="", fragment="").geturl(), url.query

    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        return self._request_translation(self.prompt(text), rate_limit_params)

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        if text is None:
            return None
        return self._request_translation(
            [{"role": "user", "content": text}], rate_limit_params
        )

    @retry(
        retry=retry_if_exception(_should_retry_gateway_failure),
        stop=stop_after_attempt(4),
        wait=_wait_for_retry,
        before_sleep=_log_gateway_retry,
        reraise=True,
    )
    def _request_translation(self, messages, rate_limit_params) -> str:
        options = self.options.copy()
        json_mode = (
            self.enable_json_mode
            and rate_limit_params
            and rate_limit_params.get("request_json_mode", False)
        )
        if self.api_protocol == OPENAI_RESPONSES_PROTOCOL:
            effort = options.pop("reasoning_effort", None)
            if effort:
                options["reasoning"] = {"effort": effort}
            if json_mode:
                options["text"] = {"format": {"type": "json_object"}}
                messages = [
                    {"role": "system", "content": _JSON_MODE_INSTRUCTION},
                    *messages,
                ]
            response = self.client.responses.create(
                model=self.model, input=messages, store=False, **options
            )
            status = getattr(response, "status", None)
            if status in ("incomplete", "failed"):
                raise ValueError(f"OpenAI Responses ended with status {status}")
            for item in response.output:
                if item.type == "message":
                    if getattr(item, "status", None) == "incomplete":
                        raise ValueError(
                            "OpenAI Responses returned an incomplete message"
                        )
                    if any(block.type == "refusal" for block in item.content):
                        raise ValueError("OpenAI Responses returned a refusal")
            content = response.output_text
            usage = getattr(response, "usage", None)
        elif self.api_protocol == ANTHROPIC_MESSAGES_PROTOCOL:
            response = self._create_anthropic_message(messages, json_mode, options)
            stop_reason = response.get("stop_reason")
            if stop_reason in ("max_tokens", "refusal"):
                raise ValueError(
                    f"Anthropic Messages ended with stop reason {stop_reason}"
                )
            content = "".join(
                block["text"]
                for block in response["content"]
                if block["type"] == "text"
            )
            usage = response.get("usage")
        else:
            if json_mode:
                options["response_format"] = {"type": "json_object"}
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, **options
            )
            if not response.choices:
                raise ValueError("Chat Completions returned no translation text")
            choice = response.choices[0]
            if getattr(choice, "finish_reason", None) == "length":
                raise ValueError(
                    "OpenAI Chat Completions ended with finish reason length"
                )
            content = choice.message.content
            usage = getattr(response, "usage", None)

        if usage:
            self._record_usage(usage)
        translation = self._remove_cot_content(content.strip()).strip() if isinstance(content, str) else ""
        if not translation:
            raise ValueError(f"{self.api_protocol or 'Chat Completions'} returned no translation text")
        return translation

    def _create_anthropic_message(self, messages, json_mode, options):
        effort = options.pop("reasoning_effort", None)
        if effort:
            options["thinking"] = {"type": "adaptive"}
            options["output_config"] = {"effort": effort}
        system = [
            message["content"] for message in messages if message["role"] == "system"
        ]
        if json_mode:
            system.append(_JSON_MODE_INSTRUCTION)
        if system:
            options["system"] = "\n\n".join(system)

        response = self.client.post(
            "messages",
            json={
                "model": self.model,
                "max_tokens": 8192,
                "messages": [msg for msg in messages if msg["role"] != "system"],
                **options,
            },
        )
        if response.status_code == httpx.codes.TOO_MANY_REQUESTS:
            raise openai.RateLimitError(
                "Anthropic Messages rate limit exceeded",
                response=response,
                body=response.text,
            )
        response.raise_for_status()
        return response.json()

    def _record_usage(self, usage):
        try:
            if self.api_protocol == OPENAI_RESPONSES_PROTOCOL:
                total = getattr(usage, "total_tokens", None)
                prompt = getattr(usage, "input_tokens", None)
                completion = getattr(usage, "output_tokens", None)
                details = getattr(usage, "input_tokens_details", None)
                cached = getattr(details, "cached_tokens", None)
            elif self.api_protocol == ANTHROPIC_MESSAGES_PROTOCOL:
                cached = usage.get("cache_read_input_tokens") or 0
                prompt = (
                    usage["input_tokens"]
                    + (usage.get("cache_creation_input_tokens") or 0)
                    + cached
                )
                completion = usage["output_tokens"]
                total = prompt + completion
            else:
                total = getattr(usage, "total_tokens", None)
                prompt = getattr(usage, "prompt_tokens", None)
                completion = getattr(usage, "completion_tokens", None)
                if hasattr(usage, "prompt_cache_hit_tokens"):
                    cached = usage.prompt_cache_hit_tokens
                else:
                    details = getattr(usage, "prompt_tokens_details", None)
                    cached = getattr(details, "cached_tokens", None)

            for counter, tokens in (
                (self.token_count, total),
                (self.prompt_token_count, prompt),
                (self.completion_token_count, completion),
                (self.cache_hit_prompt_token_count, cached),
            ):
                if tokens is not None:
                    counter.inc(tokens)
        except Exception as e:
            logger.error("Error getting token usage: %s", e)
