import asyncio
import json
from contextlib import nullcontext
from importlib import import_module
from types import SimpleNamespace
from unittest.mock import Mock
from unittest.mock import patch

import httpx
import pytest
from babeldoc.docvision.base_doclayout import DocLayoutModel
from babeldoc.format.pdf.translation_config import TranslateResult
from babeldoc.format.pdf.translation_config import TranslationSummary
from babeldoc.rust_translation_service import RustTranslatorService
from pdf2zh_next import high_level
from pdf2zh_next.config import translate_engine_model
from pdf2zh_next.config.main import ConfigManager
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.translator import cache
from pdf2zh_next.translator import collect_token_usage
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator
from pdf2zh_next.translator.translator_impl.xinference import XinferenceTranslator
from peewee import SqliteDatabase


def test_managed_layout_reuses_model_outside_permit_and_closes(tmp_path, monkeypatch):
    import weakref
    from contextlib import contextmanager

    from babeldoc.rust_layout_service import LayoutService
    from pdf2zh_next import pool_runtime

    monkeypatch.setattr(pool_runtime, '_job_dir', tmp_path, raising=False)
    calls = []
    loaded = []

    class Model:
        def __init__(self):
            calls.append('load')
            loaded.append(weakref.ref(self))

        def handle_document(self, pages, *_):
            calls.append('predict')
            yield from ()

    @contextmanager
    def permit(_checkpoint):
        calls.append('lock')
        yield
        calls.append('unlock')

    monkeypatch.setattr(DocLayoutModel, 'load_available', staticmethod(Model))
    monkeypatch.setattr(OpenAITranslator, 'do_translate', lambda *_: '你好')
    settings = SettingsModel(translate_engine_settings=OpenAISettings(openai_api_key='offline'))
    settings.translation.output = str(tmp_path)
    settings.validate_settings()
    config = high_level.create_babeldoc_config(settings, tmp_path / 'paper.pdf')
    assert config.layout_permit is pool_runtime.layout_permit
    config.layout_permit = permit
    try:
        for _ in range(2):
            service = LayoutService(config, None)
            service.flag = SimpleNamespace(checkpoint=lambda: calls.append('check'))
            service.begin([])
            assert service.next_page() is None
            service.close()
        assert calls[0] == 'check'
        assert [v for v in calls if v != 'check'] == ['load', 'lock', 'predict', 'unlock', 'lock', 'predict', 'unlock']
        assert loaded[0]() is not None
    finally:
        config.translator.client.close()
        config.doc_layout_model.close()
        config.cleanup_temp_files()
    assert loaded[0]() is None


def _silent_worker(*_args):
    import time
    time.sleep(90)


def _crashing_worker(*_args):
    import os
    os._exit(23)


@pytest.mark.parametrize('worker', [_silent_worker, _crashing_worker])
def test_supervisor_reaps_stalled_and_crashed_workers(tmp_path, monkeypatch, worker):
    import multiprocessing

    from pdf2zh_next import pool_runtime
    monkeypatch.setattr(pool_runtime, '_job_dir', tmp_path)
    monkeypatch.setattr(high_level, '_translate_wrapper', worker)
    monkeypatch.delenv('ZOTERO_PDF2ZH_LAYOUT_LOCK', raising=False)
    original = high_level.asynchronize.AsyncCallback
    callbacks = []

    def shorter_wait(timeout):
        callbacks.append(timeout)
        return original(timeout=.2 if worker is _silent_worker else 30)

    monkeypatch.setattr(high_level.asynchronize, 'AsyncCallback', shorter_wait)
    before = set(multiprocessing.active_children())

    async def collect():
        async for event in high_level._translate_in_subprocess(None, tmp_path / 'paper.pdf'):
            pytest.fail(f'unexpected progress {event}')

    if worker is _silent_worker:
        with pytest.raises(high_level.SubprocessError, match='30 minutes'):
            asyncio.run(collect())
    else:
        with pytest.raises((high_level.IPCError, high_level.SubprocessCrashError)):
            asyncio.run(collect())
    assert callbacks == [1800]
    assert not (set(multiprocessing.active_children()) - before)


def test_pool_uses_supervised_worker_and_reports_missing_engine(tmp_path, monkeypatch):
    from pdf2zh_next import pool_runtime
    monkeypatch.setattr(pool_runtime, '_job_dir', tmp_path, raising=False)
    source = tmp_path / 'paper.pdf'
    source.touch()
    settings = SettingsModel(translate_engine_settings=OpenAISettings(openai_api_key='offline'))
    settings.basic.debug = True
    async def worker(*_args):
        yield {'type': 'finish', 'worker': True}
    monkeypatch.setattr(high_level, '_translate_in_subprocess', worker)
    monkeypatch.setattr(high_level, 'create_babeldoc_config', lambda *_: pytest.fail('unsupervised pool'))
    async def collect():
        return [e async for e in high_level.do_translate_async_stream(settings, source)]
    assert asyncio.run(collect()) == [{'type': 'finish', 'worker': True}]
    monkeypatch.setattr(high_level, '_babeldoc_parameters', lambda _: {'body_cache': None})
    async def first():
        return await anext(high_level.do_translate_async_stream(settings, source))
    error = asyncio.run(first())
    assert error['type'] == 'error' and 'BabelDOC' in error['error']


@pytest.mark.parametrize(
    "disabled,term_qps,separate_model,expected_checks",
    [(False, None, False, 1), (True, 2, True, 1), (False, 2, False, 2), (False, None, True, 2)],
)
def test_only_active_distinct_translators_are_probed(
    tmp_path, monkeypatch, disabled, term_qps, separate_model, expected_checks
):
    checks = []

    def offline_translation(self, text, _rate_limit_params=None):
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
    translator = SimpleNamespace(get_body_cache=lambda: None, bind_cancellation=Mock())
    monkeypatch.setattr(high_level, "create_translators", Mock(return_value=(translator, translator)))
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


@pytest.mark.parametrize(
    "events,requested,has_summary,failures",
    [
        ([], True, False, 1),
        (["progress"], True, False, 1),
        (["error"], True, False, 1),
        (["finish"], True, True, 0),
        (["finish"], False, True, 0),
        (["finish"], True, False, 0),
    ],
)
def test_only_a_finish_event_completes_the_file(
    tmp_path, monkeypatch, events, requested, has_summary, failures
):
    monkeypatch.chdir(tmp_path)
    report = tmp_path / "translation-report.json"

    async def stream(_settings, file):
        result = TranslateResult(tmp_path / "translated.pdf", None)
        result.original_pdf_path = file
        result.total_seconds = 1
        if has_summary:
            result.summary = TranslationSummary(8, 2, [2, 5])
        for event in events:
            yield {"type": event, "translate_result": result}

    monkeypatch.setattr(high_level, "do_translate_async_stream", stream)
    monkeypatch.setattr(high_level, "create_progress_handler", lambda _: (nullcontext(), Mock()))
    settings = SettingsModel(translate_engine_settings=None, basic={
        "input_files": {"paper.pdf"}, "translation_report": str(report) if requested else None,
    })
    assert asyncio.run(high_level.do_translate_file_async(settings, ignore_error=True)) == failures
    if requested and has_summary:
        assert json.loads(report.read_text(encoding="utf-8")) == {
            "outcome": "partial", "translated": 8, "unresolved": 2, "pages": [2, 5],
        }
    else:
        assert not list(tmp_path.glob("*.json"))


def test_report_option_requires_one_input(tmp_path, monkeypatch):
    report = str(tmp_path / "quality.json")
    monkeypatch.setattr(ConfigManager, "_instance", None)
    monkeypatch.setattr("sys.argv", ["pdf2zh_next", "--translation-report", report, "a.pdf", "b.pdf"])
    manager = ConfigManager()
    manager.parse_cli_args()
    assert manager.settings.basic.translation_report == report
    with pytest.raises(ValueError, match="--translation-report"):
        asyncio.run(high_level.do_translate_file_async(manager.settings))


@pytest.mark.parametrize("filename", ["source.pdf", "source.zh.mono.pdf", "source.zh.dual.PDF"])
def test_report_cannot_replace_an_input_or_output_pdf(tmp_path, monkeypatch, filename):
    source = tmp_path / "source.pdf"
    source.write_bytes(b"original")
    report = tmp_path / filename
    settings = SettingsModel(translate_engine_settings=None, basic={
        "input_files": {str(source)}, "translation_report": str(report),
    })
    stream = Mock()
    monkeypatch.setattr(high_level, "do_translate_async_stream", stream)
    with pytest.raises(ValueError, match="--translation-report"):
        asyncio.run(high_level.do_translate_file_async(settings))
    stream.assert_not_called()
    assert source.read_bytes() == b"original"


def test_report_cannot_overwrite_a_file_created_during_translation(tmp_path, monkeypatch):
    report = tmp_path / "other.json"

    async def stream(_settings, _file):
        report.write_text("belongs to another job", encoding="utf-8")
        result = TranslateResult(None, None)
        result.summary = TranslationSummary(2, 0, [])
        yield {"type": "finish", "translate_result": result}

    monkeypatch.setattr(high_level, "do_translate_async_stream", stream)
    settings = SettingsModel(translate_engine_settings=None, basic={
        "input_files": {"paper.pdf"}, "translation_report": str(report),
    })
    with pytest.raises(FileExistsError):
        asyncio.run(high_level.do_translate_file_async(settings))
    assert report.read_text(encoding="utf-8") == "belongs to another job"


def test_legacy_babeldoc_without_report_uses_legacy_options(tmp_path, monkeypatch):
    def legacy_config(**options):
        assert "body_cache" not in options
        assert "translate_table_text" not in options
        return SimpleNamespace(raise_if_cancelled=Mock(), **options)

    monkeypatch.setattr(high_level, "BabelDOCConfig", legacy_config)
    translator = SimpleNamespace(bind_cancellation=Mock())
    monkeypatch.setattr(high_level, "create_translators", Mock(return_value=(translator, translator)))
    settings = SettingsModel(translate_engine_settings=None)
    config = high_level.create_babeldoc_config(settings, tmp_path / "paper.pdf")
    assert config.translator is translator
    translator.bind_cancellation.assert_called_once_with(config.raise_if_cancelled)


def test_legacy_babeldoc_rejects_report_before_starting_translation(tmp_path, monkeypatch):
    monkeypatch.setattr(high_level, "BabelDOCConfig", lambda **_: None)
    stream = Mock()
    monkeypatch.setattr(high_level, "do_translate_async_stream", stream)
    settings = SettingsModel(translate_engine_settings=None, basic={
        "input_files": {"paper.pdf"}, "translation_report": str(tmp_path / "report.json"),
    })
    with pytest.raises(ValueError, match="--translation-report.*BabelDOC"):
        asyncio.run(high_level.do_translate_file_async(settings))
    stream.assert_not_called()


def test_xinference_probe_is_local():
    settings = SettingsModel(translate_engine_settings=translate_engine_model.XinferenceSettings(
        xinference_host="http://offline.invalid", xinference_model="local;backup",
    ))
    limiter = Mock()
    with patch("pdf2zh_next.translator.translator_impl.xinference.Client") as client_class:
        translator = XinferenceTranslator(settings, limiter)
    assert collect_token_usage(translator, translator, {}) == {}
    client = client_class.return_value
    chat = client.get_model.return_value.chat
    chat.return_value = {"choices": [{
        "message": {"content": " 译文<end_of_turn>"}, "stop_sequence": "<end_of_turn>",
    }]}

    with patch.object(translator, "cache") as cache_spy:
        assert translator.do_llm_translate(None) is None
        client.get_model.assert_not_called()
        limiter.wait.assert_not_called()
        cache_spy.get.assert_not_called()
        cache_spy.set.assert_not_called()

    assert translator.do_llm_translate("source") == "译文"
    client.get_model.assert_called_once_with("local")
    chat.assert_called_once_with(
        generate_config={"temperature": 0}, messages=[{"role": "user", "content": "source"}],
    )


def test_ordinary_adapter_preserves_whitespace_dispatch_counts_and_cancellation():
    sent = []

    class OfflineTranslator(BaseTranslator):
        def do_translate(self, text, rate_limit_params=None):
            sent.append(text)
            return "translated"

    limiter = Mock()
    translator = OfflineTranslator(SettingsModel(translate_engine_settings=None), limiter)
    source = " \t\n"
    assert translator.translate(source, ignore_cache=True) == "translated"
    assert translator.translate_call_count == 1
    limiter.wait.side_effect = asyncio.CancelledError
    with pytest.raises(asyncio.CancelledError):
        translator.translate(source, ignore_cache=True)
    assert translator.translate_call_count == 2
    assert limiter.wait.call_count == 2
    assert sent == [source]


def test_ordinary_adapter_takes_one_permit_before_dispatch():
    calls = []

    class OfflineTranslator(BaseTranslator):
        def do_translate(self, text, rate_limit_params=None):
            calls.append(("translate", text, rate_limit_params))
            return "译文"

    limiter = Mock()
    limiter.wait.side_effect = lambda params: calls.append(("permit", params))
    translator = OfflineTranslator(SettingsModel(translate_engine_settings=None), limiter)
    params = {"qps": 2}
    assert translator.translate("text", ignore_cache=True, rate_limit_params=params) == "译文"
    assert calls == [("permit", params), ("translate", "text", params)]


@pytest.fixture
def body_config(tmp_path, monkeypatch, request):
    database = SqliteDatabase(":memory:")
    monkeypatch.setattr(DocLayoutModel, "load_available", staticmethod(object))
    settings = SettingsModel(translate_engine_settings=OpenAISettings(openai_api_key="offline"))
    settings.translation.output = str(tmp_path)
    settings.translation.ignore_cache = request.param
    settings.translation.no_auto_extract_glossary = True
    settings.validate_settings()
    with database.bind_ctx([cache._TranslationCache]), database.connection_context():
        database.create_tables([cache._TranslationCache])
        with patch.object(OpenAITranslator, "do_translate", return_value="你好"):
            config = high_level.create_babeldoc_config(settings, tmp_path / "source.pdf")
        try:
            yield config
        finally:
            config.translator.client.close()
            config.cleanup_temp_files()


@pytest.mark.parametrize("body_config", [False], indirect=True)
def test_shared_translator_splits_recorded_term_usage_once(body_config):
    main = body_config.translator
    term = body_config.term_extraction_translator
    assert main is term
    main.token_count.inc(39)
    main.prompt_token_count.inc(25)
    main.completion_token_count.inc(14)
    main.cache_hit_prompt_token_count.inc(8)
    assert collect_token_usage(main, term, body_config.term_extraction_token_usage) == {
        "main": {"total": 39, "prompt": 25, "completion": 14, "cache_hit_prompt": 8},
    }
    body_config.record_term_extraction_usage(12, 7, 5, 3)
    assert collect_token_usage(main, term, body_config.term_extraction_token_usage) == {
        "main": {"total": 27, "prompt": 18, "completion": 9, "cache_hit_prompt": 5},
        "term": {"total": 12, "prompt": 7, "completion": 5, "cache_hit_prompt": 3},
    }
    assert main.get_token_usage()["total"] == 39


@pytest.mark.parametrize("body_config", [False], indirect=True)
def test_body_cache_hit_counts_one_logical_call_without_a_permit(body_config):
    translator = body_config.translator
    calls_before = translator.translate_call_count
    translator.rate_limiter = Mock()
    reply = SimpleNamespace(message=SimpleNamespace(content="你好"), finish_reason="stop")
    translator.client.chat.completions.create = Mock(return_value=SimpleNamespace(choices=[reply]))
    service = RustTranslatorService(translator, body_config)
    assert service.request_body("plain", "hello", {}) == ("你好", False)
    service.commit_body("plain", "hello", "你好")
    assert service.request_body("plain", "hello", {}) == ("你好", True)
    assert translator.translate_call_count - calls_before == 2
    assert translator.translate_cache_call_count == 1
    translator.rate_limiter.wait.assert_called_once_with({})


@pytest.mark.parametrize(
    "engine,field,key_field",
    [
        ("AzureOpenAI", "azure_openai_base_url", "azure_openai_api_key"),
        ("AzureOpenAI", "azure_openai_api_version", "azure_openai_api_key"),
        ("Ollama", "ollama_host", None),
        ("Xinference", "xinference_host", None),
        ("Azure", "azure_endpoint", "azure_api_key"),
        ("QwenMt", "qwenmt_base_url", "qwenmt_api_key"),
        ("SiliconFlow", "siliconflow_base_url", "siliconflow_api_key"),
        ("Dify", "dify_url", "dify_apikey"),
        ("AnythingLLM", "anythingllm_url", "anythingllm_apikey"),
    ],
)
def test_body_cache_distinguishes_endpoints_and_hides_credentials(engine, field, key_field):
    module = import_module(f"pdf2zh_next.translator.translator_impl.{engine.lower()}")
    translator_class = getattr(module, f"{engine}Translator")
    settings_class = getattr(translate_engine_model, f"{engine}Settings")

    def body_cache(route):
        params = {key_field: "private-key"} if key_field else {}
        if field == "azure_openai_api_version":
            params["azure_openai_base_url"] = "https://private-host.invalid/v1"
            params[field] = f"2024-0{route}-01"
        else:
            params[field] = f"https://private-host-{route}.invalid/v1?token=private-token"
        settings = SettingsModel(translate_engine_settings=settings_class(**params))
        translator = translator_class(settings, Mock())
        if engine in ("AzureOpenAI", "QwenMt", "SiliconFlow"):
            translator.client.close()
        return translator.get_body_cache()

    db = SqliteDatabase(":memory:")
    with (
        db.bind_ctx([cache._TranslationCache]), db.connection_context(),
        patch("pdf2zh_next.translator.translator_impl.xinference.Client"),
        patch("ollama.Client"),
        patch("pdf2zh_next.translator.translator_impl.azure.TextTranslationClient"),
    ):
        db.create_tables([cache._TranslationCache])
        body_cache(1).set("plain", "source", "translation")
        assert body_cache(1).get("plain", "source") == "translation"
        assert body_cache(2).get("plain", "source") is None
        row = cache._TranslationCache.get()
        assert "private-" not in row.translate_engine_params
        assert len(json.loads(row.translate_engine_params)["endpoint_fingerprint"]) == 64


@pytest.mark.parametrize("body_config", [False], indirect=True)
def test_body_cache_commits_only_accepted_replies(body_config, monkeypatch):
    translator = body_config.translator
    translator.cache.set("prompt", "legacy reply")
    valid = '[{"id":1,"output":"译文"}]'
    replies = iter(["bad json", valid])

    def send(_client, request, **_kwargs):
        return httpx.Response(200, request=request, json={
            "choices": [{"message": {"role": "assistant", "content": next(replies)}}],
        })

    monkeypatch.setattr(httpx.Client, "send", send)
    translator.rate_limiter = Mock()
    service = RustTranslatorService(translator, body_config)
    body = body_config.body_cache
    assert service.request_body("batch", "prompt", {}) == ("bad json", False)
    assert body.get("batch", "prompt") is None
    assert service.request_body("batch", "prompt", {}) == (valid, False)
    service.commit_body("batch", "prompt", valid)
    assert service.request_body("batch", "prompt", {}) == (valid, True)
    assert translator.http_request_count.value == translator.rate_limiter.wait.call_count == 2
    assert translator.cache.get("prompt") == "legacy reply"
    assert body.get("batch", "other prompt") is None
    assert body.get("llm-single", "prompt") is None
    body.set("llm-single", "prompt", "单段")
    assert body.get("plain", "prompt") is None
    assert body.get("batch", "prompt") == valid
    rows = list(cache._TranslationCache.select())
    assert len(rows) == 3
    for row in rows:
        if row.translation != "legacy reply":
            params = json.loads(row.translate_engine_params)
            assert params.items() >= translator.cache.params.items()
            assert "body-v2" in params.values()


@pytest.mark.parametrize("body_config", [True], indirect=True)
def test_ignored_body_cache_neither_reads_nor_writes(body_config):
    assert body_config.body_cache is None
    translator = body_config.translator
    translator.do_llm_translate = Mock(side_effect=["first", "second"])
    service = RustTranslatorService(translator, body_config)
    assert service.request_body("batch", "prompt", {}) == ("first", False)
    service.commit_body("batch", "prompt", "first")
    assert service.request_body("batch", "prompt", {}) == ("second", False)
    assert cache._TranslationCache.select().count() == 0

@pytest.mark.parametrize('body_config', [True], indirect=True)
def test_only_body_batches_are_marked_for_pool_dispatch(body_config, monkeypatch):
    observed = []
    def reply(**options):
        observed.append(options.get('extra_headers', {}))
        return SimpleNamespace(choices=[SimpleNamespace(message=SimpleNamespace(content='译文'), finish_reason='stop')])
    from pdf2zh_next import pool_runtime
    monkeypatch.setattr(pool_runtime, '_job_dir', 'private', raising=False)
    monkeypatch.setattr(body_config.translator.client.chat.completions, 'create', reply)
    service = RustTranslatorService(body_config.translator, body_config)
    params = {'request_json_mode': True}
    service.request_body('batch', 'body', params)
    service.llm_translate('term', params)
    service.request_body('llm-single', 'repair', {})
    assert observed == [{'X-PDF2zh-Batch': '1'}, {}, {}]
    assert params == {'request_json_mode': True}
