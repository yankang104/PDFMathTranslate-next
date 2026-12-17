"""Pool-only provider setup and single sends. The pool owns all retries."""

import math

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger

from pdf2zh_next.config.translate_engine_model import TRANSLATION_ENGINE_METADATA
from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.config.translate_engine_model import XinferenceSettings
from pdf2zh_next.pool_runtime import job_directory
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator
from pdf2zh_next.translator.translator_impl.openai import before_send
from pdf2zh_next.translator.translator_impl.openai import dispatch_permit
from pdf2zh_next.translator.xinference_response import decoder_cache_params
from pdf2zh_next.translator.xinference_response import xinference_content

TOKEN_COUNTERS = (
    "token_count",
    "prompt_token_count",
    "completion_token_count",
    "cache_hit_prompt_token_count",
)
_ENGINES = {
    m.cli_flag_name: m.setting_model_type
    for m in TRANSLATION_ENGINE_METADATA
    if m.support_llm and m.cli_flag_name != "siliconflowfree"
}


def provider_cache_params(config):
    if isinstance(config, XinferenceSettings):
        return decoder_cache_params()
    return {}


def provider_config(entry):
    engine, detail = entry["engine"], entry["detail"]
    config = _ENGINES[engine].model_validate(detail)
    config.validate_settings()
    if hasattr(config, "transform"):
        config = config.transform()
        config.validate_settings()
    if isinstance(config, OpenAISettings):
        if not config.openai_timeout or not any(
            key.endswith("_timeout") for key in detail
        ):
            config.openai_timeout = "90"
        if not math.isfinite(float(config.openai_timeout or 90)):
            raise ValueError("Invalid timeout")
    return config


class _LocalTranslator(BaseTranslator):
    """Single HTTP attempt with an explicit time budget for local providers."""

    def __init__(self, settings, engine):
        super().__init__(settings, BaseRateLimiter())
        self.config = engine
        self.client = httpx.Client(trust_env=job_directory() is None, timeout=90, event_hooks={"request": [before_send]})
        for key in TOKEN_COUNTERS:
            setattr(self, key, AtomicInteger())

    def do_translate(self, text, rate_limit_params=None):
        return self._send(self.prompt(text), rate_limit_params)

    def request_once(self, messages, params, *, permit):
        permit.reserve()
        with dispatch_permit(permit):
            return self._send(messages, params)

    def _send(self, messages, params):
        timeout = min(90, (params or {}).get("author_timeout", 90))
        if self.config.translate_engine_type == "Ollama":
            response = self.client.post(
                self.config.ollama_host.rstrip("/") + "/api/chat",
                timeout=timeout,
                json={
                    "model": self.config.ollama_model,
                    "messages": messages,
                    "stream": False,
                    "options": {
                        "temperature": 0,
                        "num_predict": max(
                            self.config.num_predict or 2000,
                            len(messages[-1]["content"]) * 5,
                        ),
                    },
                },
            )
            response.raise_for_status()
            data = response.json()
            self._record_usage(data.get("prompt_eval_count"), data.get("eval_count"))
            if data.get("done_reason") == "length" or data.get("done") is False:
                raise ValueError("Incomplete response")
            content = data["message"]["content"]
        else:
            response = self.client.post(
                self.config.xinference_host.rstrip("/") + "/v1/chat/completions",
                timeout=timeout,
                json={
                    "model": self.config.xinference_model,
                    "messages": messages,
                    "temperature": 0,
                },
            )
            response.raise_for_status()
            data = response.json()
            usage = data.get("usage") or {}
            self._record_usage(usage.get("prompt_tokens"), usage.get("completion_tokens"))
            choice = data["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("Incomplete response")
            content = xinference_content(choice)
        return self._remove_cot_content(content or "").strip()

    def _record_usage(self, prompt, completion):
        # Truncated replies still consume tokens, even when the pool switches.
        self.prompt_token_count.inc(prompt or 0)
        self.completion_token_count.inc(completion or 0)
        self.token_count.inc((prompt or 0) + (completion or 0))


class _PresetOpenAITranslator(OpenAITranslator):
    """Azure and SiliconFlow charge before SDK preparation, not at HTTP dispatch."""

    def request_once(self, messages, params, *, permit):
        permit.reserve()
        return super().request_once(messages, params, permit=permit)


def create_provider_attempt(settings, config):
    """Build a pool sender without running a standalone health check or retry loop."""
    kind = config.translate_engine_type
    if kind in ("Ollama", "Xinference"):
        return _LocalTranslator(settings, config)
    # Transformed OpenAI presets use the native transport hook. Select the
    # permit policy before adapting Azure and SiliconFlow to OpenAI settings.
    translator_class = (
        OpenAITranslator
        if isinstance(config, OpenAISettings)
        else _PresetOpenAITranslator
    )
    azure = None
    if kind == "AzureOpenAI":
        azure = openai.AzureOpenAI(
            azure_endpoint=config.azure_openai_base_url,
            azure_deployment=config.azure_openai_model,
            api_version=config.azure_openai_api_version,
            api_key=config.azure_openai_api_key,
            max_retries=0,
            timeout=90,
            http_client=httpx.Client(trust_env=job_directory() is None, event_hooks={"request": [before_send]}),
        )
        config = OpenAISettings(
            openai_model=config.azure_openai_model,
            openai_timeout="90",
            openai_temperature="0",
            openai_send_temprature=True,
        )
    elif kind == "SiliconFlow":
        silicon = config
        config = OpenAISettings(
            openai_model=silicon.siliconflow_model,
            openai_api_key=silicon.siliconflow_api_key,
            openai_base_url=silicon.siliconflow_base_url,
            openai_temperature="0",
            openai_send_temprature=True,
            openai_enable_json_mode=silicon.siliconflow_enable_json_mode,
            openai_timeout="90",
        )
        if silicon.siliconflow_send_enable_thinking_param:
            config._openai_extra_body = {
                "enable_thinking": silicon.siliconflow_enable_thinking
            }
    elif kind == "OpenAI" and not config.openai_base_url:
        # Never let an ambient SDK base URL redirect a preset's credentials.
        config.openai_base_url = "https://api.openai.com/v1"
    scoped = settings.model_copy(update={"translate_engine_settings": config})
    return translator_class(scoped, BaseRateLimiter(), client=azure)
