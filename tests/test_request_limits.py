import asyncio
import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor

import httpx
import openai
import pytest
from babeldoc.docvision.base_doclayout import DocLayoutModel
from babeldoc.progress_monitor import ProgressMonitor
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import OpenAICompatibleSettings
from pdf2zh_next.high_level import create_babeldoc_config
from pdf2zh_next.translator.utils import collect_token_usage
from pdf2zh_next.translator.utils import get_translator

LIMIT = "You have reached the request limit: maximum 12 requests in 1 minutes"


def limited(message=LIMIT, **headers):
    return httpx.Response(429, json={"error": {"message": message}}, headers=headers)


def success():
    return httpx.Response(
        200,
        json={
            "status": "completed",
            "output": [
                {
                    "type": "message",
                    "status": "completed",
                    "content": [{"type": "output_text", "text": "译文"}],
                }
            ],
        },
    )


def job(rpm=0):
    settings = SettingsModel(
        translation={"qps": 8, "rpm": rpm, "ignore_cache": True},
        translate_engine_settings=OpenAICompatibleSettings(
            openai_compatible_api_key="unused",
            openai_compatible_base_url="https://offline.invalid/v1",
            openai_compatible_api_protocol="openai-responses",
        ),
    )
    settings.validate_settings()
    return settings


@pytest.fixture
def gateway(monkeypatch):
    times, failures = [], {}
    now = 0.0

    def advance(seconds):
        nonlocal now
        now += seconds

    def send(_, request):
        assert request.url.path == "/v1/responses"
        times.append(now)
        return failures.get(len(times)) or success()

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(time, "sleep", advance)
    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    return times, failures


def test_twelve_per_minute_includes_startup_and_keeps_short_jobs_fast(gateway):
    times, _ = gateway
    translator = get_translator(job(12))
    for _ in range(13):
        assert translator.llm_translate("text") == "译文"
    assert times[:5] == [0, 0.125, 0.25, 0.375, 0.5]
    assert times[11:] == pytest.approx([1.375, 60, 60.125])


def test_disabled_rpm_keeps_qps(gateway):
    times, _ = gateway
    translator = get_translator(job())
    for _ in range(12):
        translator.translate("text")
    assert times[-1] == 1.5


def test_rpm_starts_at_http_dispatch_after_sdk_preparation(gateway, monkeypatch):
    times, _ = gateway
    build = httpx.Client.build_request

    def cold_start(client, *args, **kwargs):
        if not times:
            time.sleep(0.14)
        return build(client, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "build_request", cold_start)
    translator = get_translator(job(1))
    translator.translate("next")
    assert times[1] - times[0] >= 60


@pytest.mark.parametrize("headers,delay", [({}, 60), ({"retry-after": "7"}, 7)])
def test_provider_window_without_header_and_explicit_retry_after(
    gateway, headers, delay
):
    times, failures = gateway
    failures[1] = limited(**headers)
    assert get_translator(job()).translate("after recovery") == "译文"
    assert times == pytest.approx([0, delay, delay + 0.125])


def test_retries_consume_rpm_and_never_sleep_twice(gateway):
    times, failures = gateway
    failures[2] = limited(**{"retry-after": "7"})
    translator = get_translator(job(2))
    assert translator.translate("retry") == "译文"
    assert times == pytest.approx([0, 0.125, 60])


def test_insufficient_quota_skips_retries_and_sanitizes_details(gateway):
    times, failures = gateway
    failures[1] = httpx.Response(
        429,
        json={
            "error": {
                "code": "insufficient_quota",
                "message": "private account details",
            }
        },
    )
    with pytest.raises(
        openai.RateLimitError, match="HTTP 429: insufficient_quota"
    ) as exc:
        get_translator(job())
    assert times == [0]
    assert "private" not in str(exc.value)


def test_escaped_chinese_quota_message_never_retries(gateway):
    times, failures = gateway
    failures[1] = httpx.Response(
        429, content=json.dumps({"error": {"message": "账户余额不足"}})
    )
    with pytest.raises(openai.RateLimitError, match="insufficient_quota"):
        get_translator(job())
    assert times == [0]


def test_unrelated_metadata_is_not_a_quota_diagnostic(gateway):
    times, failures = gateway
    failures[1] = httpx.Response(
        429,
        headers={"retry-after": "1"},
        json={
            "error": {"message": "too many requests"},
            "metadata": "insufficient_quota",
        },
    )
    get_translator(job())
    assert times == [0, 1]


def test_final_error_reports_only_confirmed_numbers(gateway):
    times, failures = gateway
    failures[1] = limited(
        LIMIT + " (request id: private)", **{"x-should-retry": "false"}
    )
    with pytest.raises(openai.RateLimitError) as exc:
        get_translator(job())
    assert str(exc.value) == "HTTP 429: maximum 12 requests in 1 minutes"
    assert times == [0]


def test_timed_out_author_cannot_send_later_or_spend_a_permit(gateway):
    times, _ = gateway
    translator = get_translator(job(1))
    with pytest.raises(TimeoutError):
        translator.llm_translate("author", True, {"author_timeout": 20})
    assert translator.translate("body") == "译文"
    assert times == pytest.approx([0, 60])
    assert translator.http_request_count.value == 2


@pytest.mark.parametrize(
    "share_quota,expected_dispatches",
    [(True, [0, 0, 60, 60]), (False, [0, 0, 0.125, 0.25])],
)
def test_separate_term_qps_and_usage_follow_their_own_instances(
    gateway, monkeypatch, tmp_path, share_quota, expected_dispatches
):
    times, responses = gateway
    for request_number, prompt, completion, cached in [(3, 16, 7, 4), (4, 9, 6, 2)]:
        responses[request_number] = httpx.Response(
            200,
            json={
                **success().json(),
                "usage": {
                    "input_tokens": prompt,
                    "output_tokens": completion,
                    "total_tokens": prompt + completion,
                    "input_tokens_details": {"cached_tokens": cached},
                },
            },
        )
    monkeypatch.setattr(DocLayoutModel, "load_available", staticmethod(object))
    settings = job(2)
    settings.translation.term_qps = 4
    if not share_quota:
        settings.term_extraction_engine_settings = settings.translate_engine_settings.model_copy(
            update={"openai_api_key": "other-account"}
        )
    settings.translation.output = str(tmp_path)
    config = create_babeldoc_config(settings, tmp_path / "source.pdf")
    try:
        main = config.translator
        term = config.term_extraction_translator
        assert main is not term
        main.translate("body")
        term.translate("term")
        assert times == pytest.approx(expected_dispatches)
        config.record_term_extraction_usage(15, 9, 6, 2)
        assert collect_token_usage(main, term, config.term_extraction_token_usage) == {
            "main": {"total": 23, "prompt": 16, "completion": 7, "cache_hit_prompt": 4},
            "term": {"total": 15, "prompt": 9, "completion": 6, "cache_hit_prompt": 2},
        }
    finally:
        config.translator.client.close()
        config.term_extraction_translator.client.close()
        config.cleanup_temp_files()


def test_waiting_worker_observes_another_workers_429(monkeypatch):
    first = threading.Event()
    calls = []

    def send(_, _request):
        calls.append(time.monotonic())
        if len(calls) == 2:
            first.set()
            return limited(**{"retry-after-ms": "450"})
        return success()

    monkeypatch.setattr(httpx.HTTPTransport, "handle_request", send)
    translator = get_translator(job())
    with ThreadPoolExecutor(2) as workers:
        one = workers.submit(translator.translate, "first")
        assert first.wait(3)
        two = workers.submit(translator.translate, "second")
        assert one.result(timeout=3) == two.result(timeout=3) == "译文"
    assert len(calls) == 4
    assert calls[2] - calls[1] >= 0.44
    assert calls[3] - calls[2] >= 0.11


@pytest.mark.parametrize("use_term_translator", [False, True])
def test_cancel_during_429_delay_sends_no_retry(gateway, monkeypatch, tmp_path, use_term_translator):
    times, failures = gateway
    monkeypatch.setattr(DocLayoutModel, "load_available", staticmethod(object))
    settings = job()
    if use_term_translator:
        settings.translation.term_qps = 4
    settings.translation.output = str(tmp_path)
    config = create_babeldoc_config(settings, tmp_path / "source.pdf")
    worker = config.term_extraction_translator if use_term_translator else config.translator
    config.progress_monitor = ProgressMonitor(
        [("translation", 1)], cancel_event=threading.Event()
    )
    limited_request = len(times) + 1
    failures[limited_request] = limited()
    advance = time.sleep

    def cancel_during_wait(delay):
        advance(delay)
        if len(times) == limited_request:
            config.cancel_translation()

    monkeypatch.setattr(time, "sleep", cancel_during_wait)
    try:
        with pytest.raises(asyncio.CancelledError):
            worker.translate("cancel during a cooldown")
        assert len(times) == limited_request and time.monotonic() < 1
    finally:
        config.cleanup_temp_files()


def test_cancel_during_startup_probe_prevents_retry(gateway, tmp_path):
    times, failures = gateway
    failures[1] = limited(**{"retry-after": "1"})

    def cancelled():
        if times:
            raise asyncio.CancelledError

    with pytest.raises(asyncio.CancelledError):
        create_babeldoc_config(job(), tmp_path / "source.pdf", checkpoint=cancelled)
    assert times == [0]
