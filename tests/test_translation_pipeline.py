import asyncio
from contextlib import nullcontext
from types import SimpleNamespace

import pytest
from babeldoc.docvision.base_doclayout import DocLayoutModel
from pdf2zh_next import high_level
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator


@pytest.mark.parametrize(
    "disabled,term_qps,separate_model,expected_checks",
    [(False, None, False, 1), (True, 2, True, 1), (False, 2, False, 2), (False, None, True, 2)],
)
def test_only_active_distinct_translators_are_probed(
    tmp_path, monkeypatch, disabled, term_qps, separate_model, expected_checks
):
    checks = []

    def offline_translation(self, text, rate_limit_params=None):
        checks.append((self.model, text))
        return "你好"

    monkeypatch.setattr(OpenAITranslator, "do_translate", offline_translation)
    monkeypatch.setattr(DocLayoutModel, "load_available", staticmethod(object))
    settings = SettingsModel(translate_engine_settings=OpenAISettings(openai_api_key="offline"))
    if separate_model:
        settings.term_extraction_engine_settings = OpenAISettings(openai_api_key="offline", openai_model="terms")
    settings.translation.no_auto_extract_glossary = disabled
    settings.translation.term_qps = term_qps
    settings.translation.output = str(tmp_path)
    settings.validate_settings()
    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")
    try:
        assert len(checks) == expected_checks
        assert (config.term_extraction_translator is config.translator) == (expected_checks == 1)
        assert config.auto_extract_glossary == (not disabled)
    finally:
        for translator in {config.translator, config.term_extraction_translator}:
            translator.client.close()
        config.cleanup_temp_files()


@pytest.mark.parametrize("enabled", [False, True])
def test_output_policies_reach_the_engine(tmp_path, monkeypatch, enabled):
    monkeypatch.setattr(high_level, "get_translator", lambda settings: object())
    monkeypatch.setattr(DocLayoutModel, "load_available", staticmethod(object))
    settings = SettingsModel(translate_engine_settings=None)
    settings.translation.save_auto_extracted_glossary = enabled
    settings.pdf.translate_table_text = enabled
    settings.translation.output = str(tmp_path)
    config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")
    try:
        assert config.save_auto_extracted_glossary is enabled
        assert config.translate_table_text is enabled
    finally:
        config.cleanup_temp_files()


@pytest.mark.parametrize("events,failures", [([], 1), (["progress"], 1), (["error"], 1), (["finish"], 0)])
def test_only_a_finish_event_completes_the_file(monkeypatch, events, failures):
    async def stream(settings, file):
        for event in events:
            yield {"type": event, "translate_result": SimpleNamespace(
                original_pdf_path=file, mono_pdf_path="translated.pdf", dual_pdf_path=None, total_seconds=1,
            )}

    monkeypatch.setattr(high_level, "do_translate_async_stream", stream)
    monkeypatch.setattr(high_level, "create_progress_handler", lambda config: (nullcontext(), lambda event: None))
    settings = SettingsModel(translate_engine_settings=None, basic={"input_files": {"paper.pdf"}})
    assert asyncio.run(high_level.do_translate_file_async(settings, ignore_error=True)) == failures
