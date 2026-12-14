import asyncio
import html
import json
import threading
import time
from unittest.mock import Mock
from unittest.mock import patch
from urllib.parse import parse_qs
from urllib.parse import urlsplit

import pytest
import requests
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import BingSettings
from pdf2zh_next.config.translate_engine_model import GoogleSettings
from pdf2zh_next.config.translate_engine_model import XinferenceSettings
from pdf2zh_next.translator import cache
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import QPSRateLimiter
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import RequestWindow
from pdf2zh_next.translator.translator_impl.bing import BingTranslator
from pdf2zh_next.translator.translator_impl.google import GoogleTranslator
from pdf2zh_next.translator.translator_impl.xinference import XinferenceTranslator
from peewee import SqliteDatabase


@pytest.fixture
def web_service(monkeypatch):
    now = 0.0
    requests_sent = []
    segments = []
    replies = {}

    def advance(delay):
        nonlocal now
        now += delay

    def send(_adapter, request, **_kwargs):
        requests_sent.append((request.method, now))
        response = requests.Response()
        response.status_code = 200
        response.url = request.url
        response.encoding = "utf-8"
        if request.url.endswith("/translator"):
            body = '"ig":"ig" data-iid="iid" params_AbusePreventionHelper = [1,"token",'
        else:
            google = request.method == "GET"
            params = parse_qs(urlsplit(request.url).query if google else request.body)
            text = params["q" if google else "text"][0]
            segments.append(text)
            result = replies.get(len(segments), text.strip())
            if isinstance(result, int):
                response.status_code = result
                body = "request failed"
            elif google:
                body = f'<div class="result-container">{html.escape(result)}</div>'
            else:
                body = json.dumps([{"translations": [{"text": result}]}])
        response._content = body.encode()
        return response

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(time, "sleep", advance)
    monkeypatch.setattr(requests.adapters.HTTPAdapter, "send", send)
    database = SqliteDatabase(":memory:")
    with database.bind_ctx([cache._TranslationCache]), database.connection_context():
        database.create_tables([cache._TranslationCache])
        yield requests_sent, segments, replies


@pytest.fixture(
    params=[
        (BingTranslator, BingSettings, 1000),
        (GoogleTranslator, GoogleSettings, 5000),
    ]
)
def service(web_service, request):
    sent, segments, replies = web_service
    adapter, engine, limit = request.param
    settings = SettingsModel(translate_engine_settings=engine())
    return (
        adapter(settings, QPSRateLimiter(4, RequestWindow(2))),
        limit,
        sent,
        segments,
        replies,
    )


def test_long_translation_charges_each_http_dispatch_and_caches_whole_result(service):
    translator, limit, sent, segments, replies = service
    source = "a" * limit + "tail"
    replies.update({1: "first", 2: "second"})
    assert translator.translate(source) == "firstsecond"
    assert translator.translate(source) == "firstsecond"
    assert "".join(segments) == source
    assert all(len(part) <= limit for part in segments)
    if isinstance(translator, BingTranslator):
        assert sent == [("GET", 0), ("POST", 0.25), ("GET", 60), ("POST", 60.25)]
    else:
        assert sent == [("GET", 0), ("GET", 0.25)]


def test_transient_error_retries_only_failed_part_and_consumes_rpm(service):
    translator, limit, sent, segments, replies = service
    replies[2] = 503
    source = "a" * limit + "tail"
    assert translator.translate(source) == source
    assert segments == ["a" * limit, "tail", "tail"]
    assert sent[-1][1] == (120.25 if isinstance(translator, BingTranslator) else 60)


def test_chunk_boundaries_preserve_separator_even_if_service_trims(service):
    translator, limit, _, segments, _ = service
    source = "a" * (limit - 2) + " \r\n\t\u2003" + " " * limit + "tail"
    assert translator.translate(source) == source
    assert segments == ["a" * (limit - 2), "tail"]


def test_empty_translation_of_later_chunk_fails_without_caching_partial_result(service):
    translator, limit, _, _, replies = service
    replies[2] = "   "
    source = "a" * limit + "tail"
    with pytest.raises(ValueError, match="no translation"):
        translator.translate(source)
    assert translator.cache.get(source) is None


def test_google_http_400_is_raised_and_not_cached(web_service):
    _, segments, replies = web_service
    translator = GoogleTranslator(
        SettingsModel(translate_engine_settings=GoogleSettings()), Mock()
    )
    replies[2] = 400
    source = "a" * 5000 + "tail"
    with pytest.raises(requests.HTTPError) as exc:
        translator.translate(source)
    assert exc.value.response.status_code == 400
    assert segments == ["a" * 5000, "tail"]
    assert translator.cache.get(source) is None


def test_google_cleanup_preserves_unicode_format_characters(web_service):
    _, _, replies = web_service
    replies[1] = "A\u200cB\u2060C\x00"
    translator = GoogleTranslator(
        SettingsModel(translate_engine_settings=GoogleSettings()), Mock()
    )
    assert translator.translate("source") == "A\u200cB\u2060C"


@pytest.mark.parametrize("method", ["translate", "llm_translate"])
@pytest.mark.parametrize(
    "metadata,expected",
    [
        ({}, "body <end_of_turn> and <end_of_turn>"),
        ({"stop_sequence": "<end_of_turn>"}, "body <end_of_turn> and"),
    ],
)
def test_xinference_only_removes_explicit_stop_sequence(method, metadata, expected):
    settings = SettingsModel(
        translate_engine_settings=XinferenceSettings(
            xinference_host="http://offline.invalid", xinference_model="local"
        )
    )
    with patch(
        "pdf2zh_next.translator.translator_impl.xinference.Client"
    ) as client_class:
        translator = XinferenceTranslator(settings, Mock())
    client_class.return_value.get_model.return_value.chat.return_value = {
        "choices": [
            {
                "message": {"content": "body <end_of_turn> and <end_of_turn>"},
                "finish_reason": "stop",
                **metadata,
            }
        ]
    }
    assert getattr(translator, method)("source", ignore_cache=True) == expected


@pytest.fixture
def xinference_pair(web_service):
    requested, _, _ = web_service
    settings = SettingsModel(
        translate_engine_settings=XinferenceSettings(
            xinference_host="http://offline.invalid", xinference_model="first;backup"
        )
    )
    with patch("pdf2zh_next.translator.translator_impl.xinference.Client") as client:
        translator = XinferenceTranslator(settings, QPSRateLimiter(4, RequestWindow(2)))
    models = {"first": Mock(), "backup": Mock()}

    def get_model(name):
        requested.append((name, time.monotonic()))
        return models[name]

    client.return_value.get_model.side_effect = get_model
    models["backup"].chat.return_value = {
        "choices": [{"message": {"content": "backup ok"}}]
    }
    return translator, models, requested


@pytest.mark.parametrize("method", ["translate", "llm_translate"])
@pytest.mark.parametrize("empty", [None, "  \n", "<end_of_turn>  "])
def test_xinference_empty_choice_tries_backup_and_caches_its_reply(
    xinference_pair, method, empty
):
    translator, models, requested = xinference_pair
    models["first"].chat.return_value = {
        "choices": [{"message": {"content": empty}, "stop_sequence": "<end_of_turn>"}]
    }
    assert translator.do_llm_translate(None) is None
    assert requested == []
    translate = getattr(translator, method)
    assert translate("source") == "backup ok"
    assert translate("source") == "backup ok"
    assert requested == [("first", 0), ("backup", 0.25)]


@pytest.mark.parametrize("method", ["translate", "llm_translate"])
def test_xinference_all_empty_replies_fail_without_caching(xinference_pair, method):
    translator, models, requested = xinference_pair
    for model in models.values():
        model.chat.return_value = {"choices": [{"message": {"content": None}}]}
    with pytest.raises(Exception, match="All models failed"):
        getattr(translator, method)("source", rate_limit_params={"author_timeout": 0.6})
    assert requested == [("first", 0), ("backup", 0.25)]
    assert translator.cache.get("source") is None


@pytest.mark.parametrize("method", ["translate", "llm_translate"])
def test_xinference_cancellation_during_first_chat_stops_fallback(xinference_pair, method):
    translator, models, requested = xinference_pair
    cancelled = threading.Event()

    def checkpoint():
        if cancelled.is_set():
            raise asyncio.CancelledError

    def cancel(**_kwargs):
        cancelled.set()
        return {"choices": [{"message": {"content": None}}]}

    translator.rate_limiter.checkpoint = checkpoint
    models["first"].chat.side_effect = cancel
    with pytest.raises(asyncio.CancelledError):
        getattr(translator, method)("source")
    assert requested == [("first", 0)]
    assert translator.cache.get("source") is None


@pytest.mark.parametrize("method", ["translate", "llm_translate"])
def test_xinference_fallback_respects_remaining_author_time(xinference_pair, method):
    translator, models, requested = xinference_pair

    def slow_empty_reply(**_kwargs):
        time.sleep(0.3)
        return {"choices": [{"message": {"content": None}}]}

    models["first"].chat.side_effect = slow_empty_reply
    with pytest.raises(TimeoutError):
        getattr(translator, method)("source", rate_limit_params={"author_timeout": 0.2})
    assert requested == [("first", 0)]
    assert translator.cache.get("source") is None


@pytest.mark.parametrize("method", ["translate", "llm_translate"])
@pytest.mark.parametrize("error", [asyncio.CancelledError, TimeoutError])
@pytest.mark.parametrize(
    "phase", ["lookup", "lookup_error", "chat", "chat_error", "empty"]
)
def test_xinference_stops_during_backup_request(xinference_pair, method, error, phase):
    translator, models, requested = xinference_pair
    models["first"].chat.return_value = {"choices": [{"message": {"content": None}}]}
    cancelled = threading.Event()

    def checkpoint():
        if cancelled.is_set():
            raise asyncio.CancelledError

    def stop():
        if error is TimeoutError:
            time.sleep(0.7)
        else:
            cancelled.set()

    lookup = translator.client.get_model.side_effect

    def get_model(name):
        model = lookup(name)
        if name == "backup" and phase in ("lookup", "lookup_error"):
            stop()
            if phase == "lookup_error":
                raise RuntimeError("model lookup failed")
        return model

    def chat(**_kwargs):
        stop()
        if phase == "chat_error":
            raise RuntimeError("model chat failed")
        content = None if phase == "empty" else "late reply"
        return {"choices": [{"message": {"content": content}}]}

    translator.rate_limiter.checkpoint = checkpoint
    translator.client.get_model.side_effect = get_model
    models["backup"].chat.side_effect = chat
    with pytest.raises(error):
        getattr(translator, method)("source", rate_limit_params={"author_timeout": 0.6})
    assert requested == [("first", 0), ("backup", 0.25)]
    assert models["backup"].chat.call_count == (0 if phase.startswith("lookup") else 1)
    assert translator.cache.get("source") is None


def test_previous_single_request_cache_cannot_mask_full_translation(service):
    translator, limit, _, segments, _ = service
    old = cache.TranslationCache(
        translator.name,
        {
            "lang_in": translator.lang_in,
            "lang_out": translator.lang_out,
        },
    )
    source = "a" * limit + "tail"
    old.set(source, "a" * limit)
    assert translator.translate(source) == source
    assert "".join(segments) == source


def test_whitespace_needs_no_http_request(service):
    translator, _, requests_sent, _, _ = service
    source = " \n\t\u2003 " * 1001
    assert translator.translate(source) == source
    assert not requests_sent


def test_xinference_redecodes_old_direct_and_body_cache(tmp_path):
    from hashlib import sha256

    host = "http://offline.invalid"
    settings = SettingsModel(
        translate_engine_settings=XinferenceSettings(
            xinference_host=host,
            xinference_model="local",
        )
    )
    database = SqliteDatabase(str(tmp_path / "cache.db"))
    with database.bind_ctx([cache._TranslationCache]), database.connection_context():
        database.create_tables([cache._TranslationCache])
        with patch(
            "pdf2zh_next.translator.translator_impl.xinference.Client"
        ) as client:
            translator = XinferenceTranslator(settings, Mock())
        old = cache.TranslationCache(
            "xinference",
            {
                "lang_in": translator.lang_in,
                "lang_out": translator.lang_out,
                "temperature": 0,
                "model": "local",
                "prompt": translator.prompt(""),
            },
        )
        old.set("source", "body")
        previous_body = cache.BodyTranslationCache(
            old,
            {"endpoint_fingerprint": sha256(host.encode()).hexdigest()},
            lambda: None,
        )
        previous_body.set("plain", "source", "body")
        chat = client.return_value.get_model.return_value.chat
        chat.return_value = {
            "choices": [{"message": {"content": "body <end_of_turn>"}}]
        }
        body_cache = translator.get_body_cache()
        assert body_cache.get("plain", "source") is None
        assert translator.translate("source") == "body <end_of_turn>"
        assert translator.translate("source") == "body <end_of_turn>"
        chat.assert_called_once()
        body_cache.set("plain", "source", "body <end_of_turn>")
        assert (
            translator.get_body_cache().get("plain", "source") == "body <end_of_turn>"
        )
        assert old.get("source") == "body"


@pytest.mark.parametrize(
    "markup, expected",
    [
        ('<div class="result-container">first<br>tail</div>', "first\ntail"),
        ('<div class="t0 other">first<br/>tail</div>', "first\ntail"),
        (
            '<div class="t0">first <b>nested &amp; <i>escaped</i></b> tail</div>',
            "first nested & escaped tail",
        ),
    ],
)
@pytest.mark.usefixtures("web_service")
def test_google_reads_complete_html_result_and_caches_it(markup, expected):
    translator = GoogleTranslator(
        SettingsModel(translate_engine_settings=GoogleSettings()), Mock()
    )
    response = requests.Response()
    response.status_code = 200
    response._content = (
        "<html><body>" + markup + "<aside>outside</aside></body></html>"
    ).encode()
    with patch.object(translator.session, "get", return_value=response) as send:
        assert translator.translate("source") == expected
        assert translator.translate("source") == expected
        send.assert_called_once()


@pytest.mark.parametrize(
    "markup",
    [
        '<div class="result-container">first<br>tail',
        '<div class="result-container">first<span>tail</div>',
    ],
)
@pytest.mark.usefixtures("web_service")
def test_google_unclosed_html_result_never_caches_a_prefix(markup):
    translator = GoogleTranslator(
        SettingsModel(translate_engine_settings=GoogleSettings()), Mock()
    )
    response = requests.Response()
    response.status_code = 200
    response._content = markup.encode()
    with patch.object(translator.session, "get", return_value=response):
        with pytest.raises(ValueError, match="incomplete"):
            translator.translate("source")
    assert translator.cache.get("source") is None
