import logging
import time

from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.xinference_response import decoder_cache_params
from pdf2zh_next.translator.xinference_response import xinference_content
from xinference_client import RESTfulClient as Client

logger = logging.getLogger(__name__)


class XinferenceTranslator(BaseTranslator):
    name = "xinference"

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
    ):
        super().__init__(settings, rate_limiter)
        self.cache.update_params(decoder_cache_params())
        self.options = {
            "temperature": 0,
        }  # 随机采样可能会打断公式标记
        self.client = Client(
            base_url=settings.translate_engine_settings.xinference_host,
        )
        self.set_body_cache_endpoint(settings.translate_engine_settings.xinference_host)
        self.add_cache_impact_parameters("temperature", self.options["temperature"])
        self.model = settings.translate_engine_settings.xinference_model
        self.add_cache_impact_parameters("model", self.model)
        self.add_cache_impact_parameters("prompt", self.prompt(""))

    def _dispatch(self, translate, text, rate_limit_params):
        # Each model attempt acquires its own permit inside _chat.
        return translate(text, rate_limit_params)

    def do_translate(self, text, rate_limit_params: dict = None) -> str:
        return self._chat(self.prompt(text), rate_limit_params)

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        if text is None:
            return None
        return self._chat([{"role": "user", "content": text}], rate_limit_params)

    def _check_active(self, deadline):
        checkpoint = getattr(self.rate_limiter, "checkpoint", None)
        if checkpoint:
            checkpoint()
        if deadline is not None and time.monotonic() >= deadline:
            raise TimeoutError("Author translation deadline")

    def _chat(self, messages, rate_limit_params) -> str:
        budget = (rate_limit_params or {}).get("author_timeout")
        deadline = time.monotonic() + budget if budget is not None else None
        for model in self.model.split(";"):
            params = rate_limit_params
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    raise TimeoutError("Author translation deadline")
                params = {**rate_limit_params, "author_timeout": remaining}
            self.rate_limiter.wait(params)
            try:
                xf_model = self.client.get_model(model)
            except (InterruptedError, TimeoutError):
                raise
            except Exception as e:
                logger.error(e)
                continue
            # Lookup and chat are separate requests under one model permit.
            self._check_active(deadline)
            try:
                response = xf_model.chat(
                    generate_config=self.options,
                    messages=messages,
                )
                content = xinference_content(response["choices"][0])
            except (InterruptedError, TimeoutError):
                raise
            except Exception as e:
                logger.error(e)
                continue
            self._check_active(deadline)
            return content
        # The last failed attempt has no subsequent wait to surface cancellation.
        self._check_active(deadline)
        raise Exception("All models failed")
