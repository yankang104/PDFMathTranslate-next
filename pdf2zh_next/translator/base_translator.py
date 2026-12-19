import contextlib
import logging
import re
from abc import ABC
from abc import abstractmethod
from hashlib import sha256

from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.cache import BodyTranslationCache
from pdf2zh_next.translator.cache import TranslationCache

logger = logging.getLogger(__name__)


class BaseTranslator(ABC):
    # Due to cache limitations, name should be within 20 characters.
    # cache.py: translate_engine = CharField(max_length=20)
    """translator 的基类，所有的 translator 的实现都需要继承"""

    name = "base"
    lang_map = {}
    pdf2zh_next_recommended_qps: int | None = None
    pdf2zh_next_recommended_pool_max_workers: int | None = None

    def __init__(
        self,
        settings: SettingsModel,
        rate_limiter: BaseRateLimiter,
        *,
        text_policy=None,
    ):
        """
        translator class initialization
        :param settings: runtime setting and configuration
        :param rate_limiter: LLM request rate control
        :return: None
        """
        self.ignore_cache = settings.translation.ignore_cache
        lang_in = self.lang_map.get(
            settings.translation.lang_in.lower(), settings.translation.lang_in
        )
        lang_out = self.lang_map.get(
            settings.translation.lang_out.lower(), settings.translation.lang_out
        )
        self.lang_in = lang_in
        self.lang_out = lang_out
        self.rate_limiter = rate_limiter
        self._text_policy = text_policy
        self._body_cache_params = {}

        self.cache = TranslationCache(
            self.name,
            {
                "lang_in": lang_in,
                "lang_out": lang_out,
            },
        )

        self.translate_call_count = 0
        self.translate_cache_call_count = 0

    def __del__(self):
        with contextlib.suppress(Exception):
            logger.info(
                f"{self.name} translate call count: {self.translate_call_count}"
            )
            logger.info(
                f"{self.name} translate cache call count: {self.translate_cache_call_count}",
            )

    def bind_cancellation(self, checkpoint):
        self.rate_limiter.bind_cancellation(checkpoint)

    def get_token_usage(self) -> dict[str, int] | None:
        total = getattr(self, "token_count", None)
        if total is None:
            return None
        cached = getattr(self, "cache_hit_prompt_token_count", None)
        return {
            "total": total.value,
            "prompt": self.prompt_token_count.value,
            "completion": self.completion_token_count.value,
            "cache_hit_prompt": cached.value if cached is not None else 0,
        }

    def add_cache_impact_parameters(self, k: str, v):
        """
        Add parameters that affect the translation quality to distinguish the translation effects under different parameters.
        :param k: key
        :param v: value
        """
        self.cache.add_params(k, v)

    def translate(self, text, ignore_cache=False, rate_limit_params: dict = None):
        return self._execute(
            self.do_translate, text, ignore_cache, rate_limit_params, self._text_policy
        )

    def llm_translate(self, text, ignore_cache=False, rate_limit_params: dict = None):
        return self._execute(self.do_llm_translate, text, ignore_cache, rate_limit_params)

    def set_body_cache_endpoint(self, endpoint: str | None) -> None:
        # Gateway URLs can include credentials. Keep them out of the database.
        if endpoint is not None:
            self._body_cache_params["endpoint_fingerprint"] = sha256(endpoint.encode()).hexdigest()

    def get_body_cache(self) -> BodyTranslationCache | None:
        if self.ignore_cache:
            return None
        return BodyTranslationCache(self.cache, self._body_cache_params, self._record_cache_hit)

    def _record_cache_hit(self):
        self.translate_call_count += 1
        self.translate_cache_call_count += 1

    def _execute(self, translate, text, ignore_cache, rate_limit_params, policy=None):
        if policy is not None and policy.passthrough(text):
            return text
        use_cache = not (self.ignore_cache or ignore_cache)
        if use_cache:
            cached = self.cache.get(text)
            if cached and cached.strip():
                self._record_cache_hit()
                return cached
        self.translate_call_count += 1
        dispatch = policy.dispatch if policy is not None else self._dispatch
        translation = dispatch(translate, text, rate_limit_params)
        if text and (not translation or not translation.strip()):
            raise ValueError(f"{self.name} returned no translation text")
        if use_cache:
            self.cache.set(text, translation)
        return translation

    def _dispatch(self, translate, text, rate_limit_params):
        self.rate_limiter.wait(rate_limit_params)
        return translate(text, rate_limit_params)

    def do_llm_translate(self, text, rate_limit_params: dict = None):
        """Translate an LLM prompt, or probe support when text is None.

        Supported translators return None for the probe without accessing
        the model, cache or rate limiter. Unsupported translators raise
        NotImplementedError, including for the probe.
        """
        raise NotImplementedError

    @abstractmethod
    def do_translate(self, text, rate_limit_params: dict = None):
        """
        Actual translate text, override this method
        :param text: text to translate
        :return: translated text
        """
        logger.critical(
            f"Do not call BaseTranslator.do_translate. "
            f"Translator: {self}. "
            f"Text: {text}. ",
        )
        raise NotImplementedError

    def _remove_cot_content(self, content: str) -> str:
        """Remove text content with the thought chain from the chat response

        :param content: Non-streaming text content
        :return: Text without a thought chain
        """
        return re.sub(r"^<think>.*?</think>", "", content, count=1, flags=re.DOTALL)

    def __str__(self):
        """
        get translator's info
        """
        return f"{self.name} {self.lang_in} {self.lang_out} {self.model}"

    def get_formular_placeholder(self, placeholder_id: int):
        """
        get formular placeholder
        LLM translator use placeholder to skip the formular char
        :param placeholder_id: placeholder id
        :return formated placeholder and regex placeholder
        """
        return "{v" + str(placeholder_id) + "}", f"{{\\s*v\\s*{placeholder_id}\\s*}}"

    def get_rich_text_left_placeholder(self, placeholder_id: int):
        """
        get rich text placeholder
        :param placeholder_id: placeholder id
        :return the start label of rich text and regex start label
        """
        return (
            f"<style id='{placeholder_id}'>",
            f"<\\s*style\\s*id\\s*=\\s*'\\s*{placeholder_id}\\s*'\\s*>",
        )

    def get_rich_text_right_placeholder(self, placeholder_id: int):
        """
        get rich text placeholder
        :return the end label of rich text and regex end label
        """
        return "</style>", r"<\s*\/\s*style\s*>"

    def prompt(self, text):
        """
        concatent the prompt
        :param text: input text
        :return: the whole prompt for LLM translator
        """
        return [
            {
                "role": "user",
                "content": f"You are a professional,authentic machine translation engine.\n\n;; Treat next line as plain text input and translate it into {self.lang_out}, output translation ONLY. If translation is unnecessary (e.g. proper nouns, codes, {'{{1}}, etc. '}), return the original text. NO explanations. NO notes. Input:\n\n{text}",
            },
        ]
