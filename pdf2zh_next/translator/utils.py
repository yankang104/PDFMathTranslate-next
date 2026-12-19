import importlib
import logging

from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import (
    NOT_SUPPORTED_TRANSLATION_ENGINE_SETTING_TYPE,
)
from pdf2zh_next.config.translate_engine_model import TRANSLATION_ENGINE_METADATA
from pdf2zh_next.config.translate_engine_model import TranslateEngineSettingError
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import QPSRateLimiter
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import RequestWindow
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import quota_key

logger = logging.getLogger(__name__)


def get_rate_limiter(
    qps: int | None, window: RequestWindow | None = None, *, rpm: int = 0
) -> QPSRateLimiter | None:
    """Create rate limiter based on qps value."""
    if qps and qps > 0:
        return QPSRateLimiter(qps, window, rpm=rpm)
    return None


def _create_translator_instance(
    settings: SettingsModel,
    translator_config,
    rate_limiter: BaseRateLimiter | None,
    enforce_glossary_support: bool = True,
) -> BaseTranslator:
    """Create translator instance from translator_config.

    Args:
        settings: Global settings model.
        translator_config: Concrete translation engine settings instance.
        rate_limiter: Rate limiter for this translator.
        enforce_glossary_support: Whether to enforce glossary + LLM support check.
    """
    if isinstance(translator_config, NOT_SUPPORTED_TRANSLATION_ENGINE_SETTING_TYPE):
        raise TranslateEngineSettingError(
            f"{translator_config.translate_engine_type} is not supported, Please use other translator!"
        )

    for metadata in TRANSLATION_ENGINE_METADATA:
        if isinstance(translator_config, metadata.setting_model_type):
            translate_engine_type = metadata.translate_engine_type
            logger.info(f"Using {translate_engine_type} translator")
            model_name = f"pdf2zh_next.translator.translator_impl.{translate_engine_type.lower()}"
            module = importlib.import_module(model_name)

            if (
                enforce_glossary_support
                and settings.translation.glossaries
                and not metadata.support_llm
            ):
                raise TranslateEngineSettingError(
                    f"{translate_engine_type} does not support glossary. Please choose a different translator or remove the glossary."
                )
            engine_settings = settings.model_copy()
            engine_settings.translate_engine_settings = translator_config
            return getattr(module, f"{translate_engine_type}Translator")(
                engine_settings, rate_limiter
            )

    raise ValueError("No translator found")


def _probe_translator(translator: BaseTranslator, checkpoint):
    if checkpoint is not None:
        translator.bind_cancellation(checkpoint)
    translator.translate("Hello", ignore_cache=True)


def get_translator(settings: SettingsModel, *, checkpoint=None) -> BaseTranslator:
    rate_limiter = get_rate_limiter(settings.translation.qps, rpm=settings.translation.rpm)
    if settings.basic.llm_failover_file:
        from pdf2zh_next.translator.failover import FailoverTranslator

        translator = FailoverTranslator(settings, rate_limiter)
    else:
        translator = _create_translator_instance(
            settings, settings.translate_engine_settings, rate_limiter
        )
    _probe_translator(translator, checkpoint)
    if recommended_qps := translator.pdf2zh_next_recommended_qps:
        settings.translation.qps = recommended_qps
        logger.info(f"Updated qps to {recommended_qps}")
    if recommended_workers := translator.pdf2zh_next_recommended_pool_max_workers:
        settings.translation.pool_max_workers = recommended_workers
        logger.info(f"Updated pool max workers to {recommended_workers}")
    return translator


def _apply_term_recommendations(settings: SettingsModel, translator: BaseTranslator):
    if recommended_qps := translator.pdf2zh_next_recommended_qps:
        settings.translation.term_qps = recommended_qps
        logger.info(f"Updated term qps to {recommended_qps}")
    if recommended_workers := translator.pdf2zh_next_recommended_pool_max_workers:
        settings.translation.term_pool_max_workers = recommended_workers
        logger.info(f"Updated term pool max workers to {recommended_workers}")


def get_term_translator(
    settings: SettingsModel, main: BaseTranslator | None = None, *, checkpoint=None
) -> BaseTranslator | None:
    translator_config = settings.term_extraction_engine_settings
    if translator_config is None:
        return None

    term_qps = settings.translation.term_qps or settings.translation.qps
    key = quota_key(translator_config)
    if main is not None and key is not None and key == quota_key(settings.translate_engine_settings):
        rate_limiter = main.rate_limiter.with_shared_quota(term_qps)
    else:
        rate_limiter = get_rate_limiter(term_qps)
    translator = _create_translator_instance(
        settings, translator_config, rate_limiter, enforce_glossary_support=False
    )
    _probe_translator(translator, checkpoint)
    _apply_term_recommendations(settings, translator)
    return translator


def create_translators(settings: SettingsModel, *, checkpoint=None):
    main = get_translator(settings, checkpoint=checkpoint)
    if settings.translation.no_auto_extract_glossary:
        return main, main
    if settings.term_extraction_engine_settings == settings.translate_engine_settings and (
        settings.basic.llm_failover_file
        or settings.translation.term_qps in (None, settings.translation.qps)
    ):
        _apply_term_recommendations(settings, main)
        return main, main
    return main, get_term_translator(settings, main, checkpoint=checkpoint)


def collect_token_usage(
    main: BaseTranslator, term: BaseTranslator, term_extraction_usage: dict[str, int]
) -> dict[str, dict[str, int]]:
    usage = {}
    main_usage = main.get_token_usage()
    if main_usage is not None:
        usage["main"] = main_usage
    if term is not main:
        term_usage = term.get_token_usage()
        if term_usage is not None:
            usage["term"] = term_usage
            return usage
    if not term_extraction_usage:
        return usage
    term_usage = {
        name: term_extraction_usage[f"{name}_tokens"]
        for name in ("total", "prompt", "completion", "cache_hit_prompt")
    }
    if sum(term_usage.values()) == 0:
        return usage
    usage["term"] = term_usage
    if term is main and main_usage is not None:
        usage["main"] = {name: count - term_usage[name] for name, count in main_usage.items()}
    return usage
