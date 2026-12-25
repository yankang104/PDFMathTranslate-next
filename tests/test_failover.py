import json
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import Mock

import httpx
import pytest
from pdf2zh_next.config.main import ConfigManager
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import OpenAISettings
from pdf2zh_next.translator.cache import _TranslationCache
from pdf2zh_next.translator.failover import _complete_batch
from pdf2zh_next.translator.utils import get_translator
from peewee import SqliteDatabase


def candidate(name, protocol="openai-compatible"):
    return {
        "engine": "openaicompatible",
        "detail": {
            "openai_compatible_model": name,
            "openai_compatible_api_key": "private-" + name,
            "openai_compatible_base_url": "https://" + name + ".invalid/v1",
            "openai_compatible_api_protocol": protocol,
        },
    }


@pytest.fixture
def pool(tmp_path, monkeypatch):
    def create(candidates, handler):
        path = tmp_path / "providers.json"
        path.write_text(json.dumps(candidates), encoding="utf-8")
        settings = SettingsModel(
            translate_engine_settings=OpenAISettings(openai_api_key="placeholder")
        )
        settings.basic.llm_failover_file = str(path)
        settings.translation.qps = 1000
        monkeypatch.setattr(
            httpx.HTTPTransport,
            "handle_request",
            lambda _self, request: handler(request),
        )
        return get_translator(settings)

    db = SqliteDatabase(str(tmp_path / "cache.db"))
    with db.bind_ctx([_TranslationCache]), db.connection_context():
        db.create_tables([_TranslationCache])
        yield create


def reply(text="ok"):
    return httpx.Response(
        200,
        json={
            "choices": [{"message": {"content": text}, "finish_reason": "stop"}],
            "usage": {"total_tokens": 7, "prompt_tokens": 5, "completion_tokens": 2},
        },
    )


def test_pool_uses_single_attempt_contract(pool, tmp_path):
    calls = []

    class Attempt:
        token_count = Mock(value=11)

        def request_once(self, messages, params, *, permit):
            assert messages == [{"role": "user", "content": "batch"}]
            assert params == {"request_json_mode": True}
            permit()
            calls.append("send")
            return "translated"

        def __getattr__(self, name):
            pytest.fail(f"Unexpected provider attribute: {name}")

    translator = pool([candidate("a"), candidate("b")], lambda _: reply())
    translator._clients[0] = Attempt()
    translator.rate_limiter = Mock()
    translator.rate_limiter.wait.side_effect = lambda _: calls.append("permit")
    result = translator.llm_translate("batch", True, {"request_json_mode": True})
    assert result == "translated"
    assert calls == ["permit", "send"]
    stats = json.loads((tmp_path / "failover-status.json").read_text())["providers"]
    assert stats[0] == {"requests": 2, "failures": 0, "tokens": 11, "reason": ""}


def test_mid_batch_switch_is_sticky_cross_protocol_and_per_pdf(pool, tmp_path):
    calls = []

    def serve(request):
        body = json.loads(request.content)
        calls.append((body["model"], request.url.path, body["messages"][-1]["content"]))
        if len(calls) == 2:
            return httpx.Response(502, text="private-url")
        if body["model"] == "b":
            assert request.headers["x-api-key"] == "private-b"
            return httpx.Response(
                200, json={"content": [{"type": "text", "text": "translated"}]}
            )
        return reply()

    candidates = [candidate("a"), candidate("b", "anthropic-messages"), candidate("c")]
    translator = pool(candidates, serve)
    assert [x[0] for x in calls] == ["a"]
    assert translator.llm_translate("batch", ignore_cache=True) == "translated"
    assert translator.translate("next", ignore_cache=True) == "translated"
    assert calls[1:3] == [
        ("a", "/v1/chat/completions", "batch"),
        ("b", "/v1/messages", "batch"),
    ]
    assert [x[0] for x in calls] == ["a", "a", "b", "b"]
    status = (tmp_path / "failover-status.json").read_text()
    assert "private" not in status and ".invalid" not in status
    assert json.loads(status)["history"] == [{"from": 0, "to": 1, "reason": "502"}]
    assert translator.token_count.value == 7
    pool(candidates, serve)
    assert calls[-1][0] == "a"


def test_concurrent_old_failures_do_not_skip_backup(pool):
    barrier = threading.Barrier(4, timeout=6)
    calls = []

    def serve(request):
        name = json.loads(request.content)["model"]
        calls.append(name)
        if name == "a" and len(calls) > 1:
            barrier.wait()
            return httpx.Response(502)
        return reply(name)

    translator = pool([candidate(n) for n in "abc"], serve)
    with ThreadPoolExecutor(4) as executor:
        assert (
            list(
                executor.map(lambda i: translator.llm_translate(str(i), True), range(4))
            )
            == ["b"] * 4
        )
    assert calls == ["a"] * 5 + ["b"] * 4


def test_exhaustion_is_bounded_and_skips_invalid_key(pool, monkeypatch, tmp_path):
    calls = []

    def serve(request):
        name = json.loads(request.content)["model"]
        calls.append(name)
        return httpx.Response(401 if name == "a" else 503, text="private")

    monkeypatch.setattr("pdf2zh_next.translator.failover.ROUND_WAIT", 0.01)
    with pytest.raises(RuntimeError, match="LLM_FAILOVER_EXHAUSTED"):
        pool([candidate(n) for n in "abc"], serve)
    assert calls == list("abcbc")
    assert (
        json.loads((tmp_path / "failover-status.json").read_text())["state"]
        == "exhausted"
    )


def test_cancel_during_wait_stops_new_attempts(pool):
    calls = []

    def serve(request):
        calls.append(request.url.host)
        return reply() if len(calls) == 1 else httpx.Response(503)

    translator = pool([candidate("a"), candidate("b")], serve)

    def cancel():
        if len(calls) == 3:
            raise InterruptedError("cancelled")

    translator.bind_cancellation(cancel)
    with pytest.raises(InterruptedError, match="cancelled"):
        translator.translate("cancel-me", ignore_cache=True)
    assert len(calls) == 3


def test_accepted_cache_is_per_ordered_pool_and_ignores_secrets(pool, tmp_path):
    providers = [candidate("a"), candidate("b")]

    def success(_request):
        return reply()

    text = str(tmp_path)
    first = pool(providers, success)
    first.get_body_cache().set("batch", text, "verified")
    providers[0]["detail"]["openai_compatible_api_key"] = "rotated"
    assert pool(providers, success).get_body_cache().get("batch", text) == "verified"
    assert pool(providers[::-1], success).get_body_cache().get("batch", text) is None
    assert "private" not in first.cache.translate_engine_params


def test_permanent_quota_error_skips_second_round(pool, monkeypatch, tmp_path):
    monkeypatch.setattr("pdf2zh_next.translator.failover.ROUND_WAIT", 0)
    calls = []

    def serve(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            return httpx.Response(429, json={"error": {"type": "insufficient_quota"}})
        return httpx.Response(401)

    with pytest.raises(RuntimeError, match="EXHAUSTED"):
        pool([candidate("a", "anthropic-messages"), candidate("b")], serve)
    assert len(calls) == 2
    snapshot = json.loads((tmp_path / "failover-status.json").read_text())
    assert snapshot["round"] == 1 and snapshot["providers"][0]["reason"] == "quota"


def test_cooldown_skips_then_revisits_primary(pool, monkeypatch):
    monkeypatch.setattr("pdf2zh_next.translator.failover.ROUND_WAIT", 0)
    calls = []

    def serve(request):
        calls.append(json.loads(request.content)["model"])
        if len(calls) == 1:
            return httpx.Response(429, headers={"retry-after-ms": "300"})
        return reply() if len(calls) == 4 else httpx.Response(503)

    pool([candidate("a"), candidate("b")], serve)
    assert calls == list("abba")


def test_each_pool_provider_uses_its_own_rolling_window(pool, monkeypatch):
    now = 0.0
    calls = []

    def advance(delay):
        nonlocal now
        now += delay

    def serve(request):
        calls.append((request.url.host, now))
        return httpx.Response(502) if len(calls) == 2 else reply()

    build = httpx.Client.build_request

    def prepare(client, *args, **kwargs):
        if len(calls) in (0, 2):
            advance(0.14)
        return build(client, *args, **kwargs)

    monkeypatch.setattr(httpx.Client, "build_request", prepare)
    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(time, "sleep", advance)
    translator = pool([dict(candidate("a"), rpm=1), dict(candidate("b"), rpm=2)], serve)
    for text in ["first", "second", "third"]:
        assert translator.translate(text, True) == "ok"
    assert [name for name, _ in calls] == ["a.invalid"] * 2 + ["b.invalid"] * 3
    assert calls[1][1] - calls[0][1] == pytest.approx(60)
    assert calls[3][1] - calls[2][1] == pytest.approx(0.001)
    assert calls[4][1] - calls[2][1] == pytest.approx(60)


def test_pool_does_not_bypass_cooldown_with_an_alias(pool, monkeypatch):
    now = 0.0
    calls = []

    def advance(delay):
        nonlocal now
        now += delay

    def serve(request):
        calls.append((request.url.host, now))
        if len(calls) == 1:
            return httpx.Response(429, text="maximum 12 requests in 1 minutes")
        return reply()

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(time, "sleep", advance)
    pool([candidate("a"), candidate("a", "openai-responses"), candidate("c")], serve)
    assert calls == [("a.invalid", 0), ("c.invalid", 0.001)]


@pytest.mark.parametrize(
    "error",
    [
        httpx.Response(429, headers={"retry-after": "86400"}),
        httpx.Response(429, json={"error": {"code": "insufficient_quota"}}),
    ],
)
def test_alias_cannot_extend_or_bypass_a_terminal_limit(pool, monkeypatch, error):
    calls = []

    def serve(request):
        calls.append(request.url.host)
        return error if len(calls) == 1 else reply()

    def bounded_sleep(delay):
        if delay > 0.01:
            pytest.fail("No active provider should wait on a permanent failure")

    monkeypatch.setattr(time, "sleep", bounded_sleep)
    with pytest.raises(RuntimeError, match="LLM_FAILOVER_EXHAUSTED"):
        pool([candidate("a"), candidate("a", "openai-responses")], serve)
    assert len(calls) == 1


def test_new_outage_after_recovery_has_its_own_budget(pool, monkeypatch):
    monkeypatch.setattr("pdf2zh_next.translator.failover.ROUND_WAIT", 0)
    calls = []

    def serve(request):
        calls.append(json.loads(request.content)["model"])
        return reply() if len(calls) in (3, 6) else httpx.Response(502)

    translator = pool([candidate("a"), candidate("b")], serve)
    assert translator.llm_translate("second outage", True) == "ok"
    assert calls == list("abaaba")


def test_timeout_empty_truncated_and_malformed_responses(pool):
    calls = []

    def serve(request):
        calls.append(request.extensions["timeout"]["read"])
        if len(calls) == 1:
            raise httpx.ReadTimeout("timeout")
        if len(calls) == 2:
            return reply("   ")
        if len(calls) == 3:
            return httpx.Response(200, json={"status": "incomplete", "output": []})
        if len(calls) == 4:
            return httpx.Response(200, json={"choices": [{"message": None}]})
        return reply()

    providers = [
        candidate("a"),
        candidate("b"),
        candidate("c", "openai-responses"),
        candidate("d"),
        candidate("e"),
    ]
    providers[0]["detail"]["openai_compatible_timeout"] = "12"
    translator = pool(providers, serve)
    assert calls == [12, 90, 90, 90, 90]
    assert translator.llm_translate("author", True, {"author_timeout": 2}) == "ok"
    assert 0 < calls[-1] <= 2


_PRESETS = [
    (
        "ollama",
        {"ollama_host": "http://localhost", "ollama_model": "model"},
        "/api/chat",
    ),
    (
        "xinference",
        {"xinference_host": "http://localhost", "xinference_model": "model"},
        "/v1/chat/completions",
    ),
    (
        "azureopenai",
        {
            "azure_openai_base_url": "https://azure.invalid",
            "azure_openai_model": "model",
            "azure_openai_api_key": "test",
        },
        "/openai/deployments/model/chat/completions",
    ),
    (
        "siliconflow",
        {"siliconflow_model": "model", "siliconflow_api_key": "test"},
        "/v1/chat/completions",
    ),
    (
        "deepseek",
        {"deepseek_model": "model", "deepseek_api_key": "test"},
        "/v1/chat/completions",
    ),
]


def preset_reply(engine):
    if engine == "ollama":
        return httpx.Response(
            200,
            json={
                "message": {"content": "ok"},
                "prompt_eval_count": 5,
                "eval_count": 2,
            },
        )
    return reply()


@pytest.mark.parametrize("engine,detail,path", _PRESETS)
def test_preset_handoff(pool, engine, detail, path):
    calls = []

    def serve(request):
        calls.append(request.url.path)
        if len(calls) == 1:
            return httpx.Response(502)
        return preset_reply(engine)

    pool(
        [candidate("a", "openai-responses"), {"engine": engine, "detail": detail}],
        serve,
    )
    assert calls == ["/v1/responses", path]


@pytest.mark.parametrize("engine,detail,path", _PRESETS)
def test_preset_permit_timing_and_byline_budget(pool, monkeypatch, engine, detail, path):
    calls = []
    timeouts = []
    now = 0.0

    def serve(request):
        calls.append("send")
        assert request.url.path == path
        timeouts.append(set(request.extensions["timeout"].values()))
        return preset_reply(engine)

    translator = pool([{"engine": engine, "detail": detail}, candidate("b")], serve)
    assert timeouts == [{90}]
    build = httpx.Client.build_request

    def prepare(client, *args, **kwargs):
        nonlocal now
        calls.append("build")
        now += 1
        return build(client, *args, **kwargs)

    def wait(_params):
        nonlocal now
        calls.append("permit")
        now += 2

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(httpx.Client, "build_request", prepare)
    translator.rate_limiter = Mock()
    translator.rate_limiter.wait.side_effect = wait
    for budget, dispatch_timeout in [(120, 90), (8, 5)]:
        calls.clear()
        params = {"author_timeout": budget}
        assert translator.llm_translate("author", True, params) == "ok"
        assert params == {"author_timeout": budget}
        if engine == "deepseek":  # Normalized to OpenAI: charge at HTTP dispatch.
            assert calls == ["build", "permit", "send"]
        else:  # Local HTTP, Azure and SiliconFlow charge before preparation.
            assert calls == ["permit", "build", "send"]
        assert timeouts[-1] == {dispatch_timeout}
    assert translator.token_count.value == 21
    assert translator.prompt_token_count.value == 15
    assert translator.completion_token_count.value == 6
    assert translator.cache_hit_prompt_token_count.value == 0


@pytest.mark.parametrize("engine,detail,path", _PRESETS)
def test_expired_during_preparation_never_dispatches_or_switches(
    pool, monkeypatch, tmp_path, engine, detail, path
):
    now = 0.0
    calls = []

    def serve(request):
        calls.append(request.url.path)
        return preset_reply(engine)

    translator = pool([{"engine": engine, "detail": detail}, candidate("backup")], serve)
    assert calls == [path]
    calls.clear()
    build = httpx.Client.build_request

    def prepare(client, *args, **kwargs):
        nonlocal now
        calls.append("build")
        now += 8
        return build(client, *args, **kwargs)

    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(httpx.Client, "build_request", prepare)
    translator.rate_limiter = Mock()
    translator.rate_limiter.wait.side_effect = lambda _: calls.append("permit")
    with pytest.raises(TimeoutError, match="Author translation deadline"):
        translator.llm_translate("author", True, {"author_timeout": 8})
    assert calls == (["build"] if engine == "deepseek" else ["permit", "build"])
    # Expiry is not a provider failure. The next job still uses the primary.
    assert translator.llm_translate("body", True) == "ok"
    status = json.loads((tmp_path / "failover-status.json").read_text())
    assert status["history"] == []
    assert status["providers"][0]["requests"] == 2  # Hello and body only
    assert status["providers"][1]["requests"] == 0


@pytest.mark.parametrize("engine,detail,path", _PRESETS)
def test_preset_failure_hands_remaining_budget_to_backup(
    pool, monkeypatch, engine, detail, path
):
    now = 0.0
    attempts = []

    def serve(request):
        nonlocal now
        attempts.append((request.url.path, request.extensions["timeout"]["read"]))
        if len(attempts) == 1:
            return preset_reply(engine)
        if request.url.host != "backup.invalid":
            now += 3
            return httpx.Response(502)
        return reply("backup")

    translator = pool([{"engine": engine, "detail": detail}, candidate("backup")], serve)
    monkeypatch.setattr(time, "monotonic", lambda: now)
    translator.rate_limiter = Mock()
    assert translator.llm_translate("author", True, {"author_timeout": 8}) == "backup"
    assert attempts == [(path, 90), (path, 8), ("/v1/chat/completions", 5)]
    assert translator.rate_limiter.wait.call_count == 2


def test_zero_byline_budget_never_reserves_or_sends(pool, monkeypatch):
    calls = []

    def serve(request):
        calls.append(request.url.host)
        return reply()

    translator = pool([candidate("primary"), candidate("backup")], serve)
    monkeypatch.setattr(time, "monotonic", lambda: 0.0)
    translator.rate_limiter = Mock()
    with pytest.raises(TimeoutError, match="Author translation deadline"):
        translator.llm_translate("author", True, {"author_timeout": 0})
    assert calls == ["primary.invalid"]  # Startup only
    translator.rate_limiter.wait.assert_not_called()


@pytest.mark.parametrize(
    "failure,next_host", [(502, "primary.invalid"), (401, "backup.invalid")]
)
def test_failed_send_at_byline_deadline_never_requests_backup(
    pool, monkeypatch, tmp_path, failure, next_host
):
    now = 0.0
    calls = []

    def serve(request):
        nonlocal now
        calls.append(request.url.host)
        if len(calls) != 2:
            return reply()
        now += 8
        return httpx.Response(failure)

    translator = pool([candidate("primary"), candidate("backup")], serve)
    monkeypatch.setattr(time, "monotonic", lambda: now)
    translator.rate_limiter = Mock()
    with pytest.raises(TimeoutError, match="Author translation deadline"):
        translator.llm_translate("author", True, {"author_timeout": 8})
    assert calls == ["primary.invalid", "primary.invalid"]
    translator.rate_limiter.wait.assert_called_once()
    status = json.loads((tmp_path / "failover-status.json").read_text())
    assert status["state"] == "active"
    assert status["history"] == (
        [{"from": 0, "to": 1, "reason": "401"}] if failure == 401 else []
    )
    assert status["current"] == (1 if failure == 401 else 0)
    assert status["providers"][0]["failures"] == 1
    assert status["providers"][1]["requests"] == 0
    # Selection is local; only a later request may actually send to the backup.
    assert translator.llm_translate("body", True) == "ok"
    assert calls[-1] == next_host


@pytest.mark.parametrize(
    "failure,backup,state,current,history,reason",
    [
        (401, "ready", "active", 1, [{"from": 0, "to": 1, "reason": "401"}], "401"),
        (402, "ready", "active", 1, [{"from": 0, "to": 1, "reason": "quota"}], "quota"),
        (401, "cooling", "waiting", 0, [], "401"),
        (402, "alias", "exhausted", 0, [], "quota"),
    ],
)
def test_final_byline_deadline_publishes_route_without_another_attempt(
    pool, monkeypatch, tmp_path, failure, backup, state, current, history, reason
):
    now = 0.0
    calls = []

    def serve(request):
        nonlocal now
        calls.append(request.url.host)
        if len(calls) == 3:  # Startup and completed body precede the final byline.
            now += 8
            return httpx.Response(failure)
        if request.url.host == "b.invalid":
            message = {
                "id": "msg_test",
                "type": "message",
                "status": "completed",
                "role": "assistant",
                "content": [
                    {"type": "output_text", "text": "translated", "annotations": []}
                ],
            }
            return httpx.Response(
                200,
                json={
                    "id": "resp_test",
                    "object": "response",
                    "created_at": 1,
                    "model": "b",
                    "status": "completed",
                    "output": [message],
                },
            )
        return reply("translated")

    providers = [
        dict(candidate("a"), rpm=10),
        dict(candidate("a" if backup == "alias" else "b", "openai-responses"), rpm=10),
    ]
    translator = pool(providers, serve)
    assert translator.llm_translate("body", True) == "translated"
    monkeypatch.setattr(time, "monotonic", lambda: now)
    monkeypatch.setattr(time, "sleep", lambda _: pytest.fail("Expired byline must not sleep"))
    translator.rate_limiter = Mock()
    if backup == "cooling":
        translator._windows[1].defer(30)
    with pytest.raises(TimeoutError, match="Author translation deadline"):
        translator.llm_translate("final author", True, {"author_timeout": 8})

    # Inspect the final persisted status before any later request can repair it.
    assert calls == ["a.invalid"] * 3
    translator.rate_limiter.wait.assert_called_once()
    snapshot = json.loads((tmp_path / "failover-status.json").read_text())
    assert snapshot == {
        "state": state,
        "current": current,
        "round": 1,
        "history": history,
        "providers": [
            {"requests": 3, "failures": 1, "tokens": 14, "reason": reason},
            {"requests": 0, "failures": 0, "tokens": 0, "reason": ""},
        ],
    }
    # Local selection must not consume the backup's rolling-window permit either.
    if backup != "alias":
        assert list(translator._windows[1].starts) == []

    if state == "active":
        assert translator.llm_translate("next body", True) == "translated"
        assert calls == ["a.invalid"] * 3 + ["b.invalid"]
        assert translator.rate_limiter.wait.call_count == 2
    else:
        error, message = (
            (RuntimeError, "LLM_FAILOVER_EXHAUSTED")
            if state == "exhausted"
            else (TimeoutError, "Author translation deadline")
        )
        with pytest.raises(error, match=message):
            translator.llm_translate("next body", True, {"author_timeout": 1})
        assert calls == ["a.invalid"] * 3
        translator.rate_limiter.wait.assert_called_once()


def test_expired_byline_after_round_two_recovery_keeps_next_request_live(
    pool, monkeypatch, tmp_path
):
    monkeypatch.setattr("pdf2zh_next.translator.failover.ROUND_WAIT", 0)
    now = 0.0
    calls = []

    def serve(request):
        nonlocal now
        model = json.loads(request.content)["model"]
        calls.append(model)
        if len(calls) <= 3:
            return httpx.Response(502)
        if len(calls) == 5:
            now += 8
            return httpx.Response(401)
        return reply(model)

    translator = pool([candidate("a"), candidate("b")], serve)
    assert calls == list("abab")  # Startup recovers on B in round two.
    status = tmp_path / "failover-status.json"
    before = json.loads(status.read_text())
    assert before["round"] == 2
    monkeypatch.setattr(time, "monotonic", lambda: now)
    translator.rate_limiter = Mock()
    with pytest.raises(TimeoutError, match="Author translation deadline"):
        translator.llm_translate("author", True, {"author_timeout": 8})
    assert calls == list("ababb")
    translator.rate_limiter.wait.assert_called_once()
    expired = json.loads(status.read_text())
    assert expired["current"] == 1
    assert expired["history"] == before["history"]

    assert translator.llm_translate("body", True) == "a"
    assert calls == list("ababba")
    assert translator.rate_limiter.wait.call_count == 2


@pytest.mark.parametrize(
    "engine,truncated",
    [
        ("ollama", {"done_reason": "length"}),
        ("ollama", {"done": False}),
        ("xinference", {"choices": [{"finish_reason": "length"}]}),
    ],
)
def test_truncated_local_reply_counts_usage_before_switch(
    pool, tmp_path, engine, truncated
):
    calls = []

    def serve(request):
        calls.append(request.url.host)
        if len(calls) == 1:
            return preset_reply(engine)
        if len(calls) == 2:
            usage = (
                {"prompt_eval_count": 10, "eval_count": 3}
                if engine == "ollama"
                else {"usage": {"prompt_tokens": 10, "completion_tokens": 3}}
            )
            return httpx.Response(200, json={**truncated, **usage})
        return reply("backup")

    local = {"engine": engine, "detail": {f"{engine}_host": "http://local.invalid"}}
    translator = pool([local, candidate("backup")], serve)
    assert translator.llm_translate("body", True) == "backup"
    assert calls == ["local.invalid", "local.invalid", "backup.invalid"]
    assert translator.token_count.value == 27  # 7 startup + 13 rejected + 7 backup
    assert translator.prompt_token_count.value == 20
    assert translator.completion_token_count.value == 7
    assert translator.get_token_usage() == {
        "total": 27, "prompt": 20, "completion": 7, "cache_hit_prompt": 0,
    }
    status = json.loads((tmp_path / "failover-status.json").read_text())
    assert [item["tokens"] for item in status["providers"]] == [20, 7]
    assert status["providers"][0]["failures"] == 1


@pytest.mark.parametrize(
    "protocol,rejected_reply",
    [
        (
            "openai-compatible",
            {
                "choices": [{"message": {"content": "partial"}, "finish_reason": "length"}],
                "usage": {
                    "total_tokens": 13,
                    "prompt_tokens": 10,
                    "completion_tokens": 3,
                    "prompt_tokens_details": {"cached_tokens": 3},
                },
            },
        ),
        (
            "openai-responses",
            {
                "status": "incomplete",
                "output": [],
                "usage": {
                    "total_tokens": 13,
                    "input_tokens": 10,
                    "output_tokens": 3,
                    "input_tokens_details": {"cached_tokens": 3},
                },
            },
        ),
        (
            "anthropic-messages",
            {
                "stop_reason": "refusal",
                "content": [],
                "usage": {"input_tokens": 7, "cache_read_input_tokens": 3, "output_tokens": 3},
            },
        ),
    ],
)
def test_rejected_probe_counts_reported_usage_before_switch(pool, tmp_path, protocol, rejected_reply):
    calls = []

    def serve(request):
        calls.append(request.url.host)
        if request.url.host == "primary.invalid":
            return httpx.Response(200, json=rejected_reply)
        return reply("backup")

    translator = pool([candidate("primary", protocol), candidate("backup")], serve)
    assert calls == ["primary.invalid", "backup.invalid"]
    status = json.loads((tmp_path / "failover-status.json").read_text())
    assert [provider["tokens"] for provider in status["providers"]] == [13, 7]
    assert translator.get_token_usage() == {
        "total": 20, "prompt": 15, "completion": 5, "cache_hit_prompt": 3,
    }


def test_late_success_is_accepted_without_switching_back(pool):
    started, switched = threading.Event(), threading.Event()

    def serve(request):
        data = json.loads(request.content)
        text = data["messages"][-1]["content"]
        if data["model"] == "b":
            switched.set()
            return reply("backup")
        if text == "slow":
            started.set()
            assert switched.wait(3)
            return reply("valid original")
        if text == "failure":
            return httpx.Response(502)
        return reply()

    translator = pool([candidate("a"), candidate("b")], serve)
    translator.rate_limiter = Mock()
    with ThreadPoolExecutor(2) as executor:
        slow = executor.submit(translator.llm_translate, "slow", True)
        assert started.wait(3)
        assert translator.llm_translate("failure", True) == "backup"
        assert slow.result() == "valid original"
    assert translator.llm_translate("next", True) == "backup"
    assert translator.rate_limiter.wait.call_count == 4


def test_pool_cli_does_not_load_ambient_provider_or_term_settings(
    tmp_path, monkeypatch
):
    job = tmp_path / "job.toml"
    job.write_text(
        '[openaicompatible_detail]\nopenai_compatible_base_url="https://job.invalid/v1"\nopenai_compatible_api_key="job"\n'
    )
    defaults = tmp_path / "defaults.toml"
    defaults.write_text(
        'term_openai=true\n[term_openai_detail]\nterm_openai_api_key="stale"\n'
    )
    monkeypatch.setattr(ConfigManager, "_instance", None)
    monkeypatch.setattr(ConfigManager, "_default_config_file_path", defaults)
    monkeypatch.setattr(
        ConfigManager, "_update_version_default_config", lambda _self: None
    )
    monkeypatch.setenv("PDF2ZH_OPENAI_COMPATIBLE_API_KEY", "stale")
    monkeypatch.setenv("PDF2ZH_TERM_OPENAI", "true")
    monkeypatch.setattr(
        "sys.argv",
        [
            "pdf2zh_next",
            "--openaicompatible",
            "--config-file",
            str(job),
            "--llm-failover-file",
            str(tmp_path / "providers.json"),
        ],
    )
    config = ConfigManager().initialize_cli_config()
    assert config.openaicompatible_detail.openai_compatible_api_key == "job"
    assert not config.term_openai
    assert config.basic.llm_failover_file == str(tmp_path / "providers.json")


@pytest.mark.parametrize(
    "original,replacement",
    [
        ("{12:4}", "{12:5}"),
        ("{13:4}", ""),
        ("{13:4}", "{13:4}{13:4}"),
        ("{13:4} 个节点</style>", "个节点</style>{13:4}"),
        ("{14:−1.5 μm}", "{14:−1.5 mm}"),
        ("{v15}", ""),
        ("</style>", ""),
        ("<ref-0/>", ""),
        ("{v15}", "<b4>{v15}</b4>"),
        ("{v15}", "<page-break/>{v15}"),
    ],
)
def test_batch_recovery_requires_unchanged_markers(original, replacement):
    source = "<style id='7'>{12:4} layers, {13:4} nodes</style> {14:−1.5 μm} {v15} <ref-0/>"
    target = "<style id='7'>{12:4} 层，{13:4} 个节点</style> {14:−1.5 μm} {v15} <ref-0/>"
    prompt = "## Here is the input:\n" + json.dumps([{"id": 0, "input": source}])
    assert _complete_batch(prompt, json.dumps([{"id": 0, "output": target}]))
    changed = target.replace(original, replacement)
    assert not _complete_batch(prompt, json.dumps([{"id": 0, "output": changed}]))


def test_resume_keeps_formula_occurrences_in_their_input_and_style_scope():
    left, right = '<f id="166">1</f>', '<f id="170">1</f>'
    symbol = '<f id="171">RI₁</f>'
    condition = '<f id="172">a &lt; b &amp; c &gt; d &amp;lt; {v9}</f>'
    inputs = [
        {"id": 0, "input": f"Figure {left} and Table {right}. <eq/>"},
        {"id": 1, "input": f"<style id='2'>Measure {symbol}</style> if {condition}."},
    ]
    prompt = "## Here is the input:\n" + json.dumps(inputs)
    figures = f"表{right}和图{left}。<eq/>"
    measure = f"若{condition}，<style id='2'>测量{symbol}</style>。"

    def answer(first, second):
        return json.dumps([{"id": 1, "output": second}, {"id": 0, "output": first}])

    assert _complete_batch(prompt, answer(figures, measure))
    assert not _complete_batch(prompt, answer(figures.replace(left, right), measure))
    assert not _complete_batch(
        prompt, answer(figures.replace(left, symbol), measure.replace(symbol, left))
    )
    outside = f"若{condition}，<style id='2'>测量</style>{symbol}。"
    assert not _complete_batch(prompt, answer(figures, outside))


@pytest.mark.parametrize(
    "replacement",
    [
        "",
        '<f id="2">RI₁</f>' * 2,
        '<f id="3">RI₁</f>',
        '<f id="2">RI1</f>',
        '<f id="2">RI₁ </f>',
        '<f id="2"></f>',
        '<f id="02">RI₁</f>',
        '<f id="2" extra="x">RI₁</f>',
        "<f id='2'>RI₁</f>",
        '<f id="2">RI₁',
        '<f id="2"><f id="2">RI₁</f></f>',
        '<f id="2">RI₁</f></f>',
        '<f id="2">RI₁</f><f id="3"',
        '<f id="2">RI₁</f><g>x</g>',
        '<f id="2">RI₁</f><!-- hidden -->',
        '<f id="2">RI₁</f>< f id="3">',
        '<f id="2">RI₁</f><eq id="1"/>',
        '<f id="2">RI₁</f>RI₁',
        "{2:RI₁}",
    ],
)
def test_resume_rejects_damaged_or_copied_formula_blocks(replacement):
    source = 'Read <f id="2">RI₁</f>.'
    prompt = "## Here is the input:\n" + json.dumps([{"id": 0, "input": source}])
    answer = json.dumps([{"id": 0, "output": f"读取{replacement}。"}])
    assert not _complete_batch(prompt, answer)


@pytest.mark.parametrize(
    "invalid",
    [
        '<f id="0">x</f>',
        '<f id="01">x</f>',
        '<f id="１">x</f>',
        '<f id="1"> </f>',
        '<f id="1">x & y</f>',
        '<f id="1">x &copy; y</f>',
        '<f id="1">x</f><f id="1">y</f>',
        '<f id="1" other="x">x</f>',
    ],
)
def test_resume_does_not_replay_malformed_formula_input_even_if_echoed(invalid):
    prompt = "## Here is the input:\n" + json.dumps([{"id": 0, "input": invalid}])
    assert not _complete_batch(prompt, json.dumps([{"id": 0, "output": invalid}]))


def test_resume_rejects_a_formula_id_shared_by_two_input_items():
    marker = '<f id="2">RI₁</f>'
    inputs = [{"id": i, "input": f"Read {marker}."} for i in (0, 1)]
    prompt = "## Here is the input:\n" + json.dumps(inputs)
    answer = [{"id": i, "output": f"读取{marker}。"} for i in (0, 1)]
    assert not _complete_batch(prompt, json.dumps(answer))


def test_resume_does_not_exchange_same_value_formulas_between_unstyled_items():
    first, second = '<f id="1">1</f>', '<f id="2">1</f>'
    inputs = [
        {"id": 0, "input": f"Figure {first}."},
        {"id": 1, "input": f"Table {second}."},
    ]
    prompt = "## Here is the input:\n" + json.dumps(inputs)
    swapped = [
        {"id": 0, "output": f"图{second}。"},
        {"id": 1, "output": f"表{first}。"},
    ]
    assert not _complete_batch(prompt, json.dumps(swapped))


@pytest.mark.parametrize("wrong_id", [False, 0.0])
def test_resume_requires_the_original_json_item_id_type(wrong_id):
    marker = '<f id="1">1</f>'
    prompt = "## Here is the input:\n" + json.dumps(
        [{"id": 0, "input": f"Figure {marker}."}]
    )
    answer = json.dumps([{"id": wrong_id, "output": f"图{marker}。"}])
    assert not _complete_batch(prompt, answer)


def test_resume_allows_an_ordinary_comparison_with_a_function_named_f():
    prompt = "## Here is the input:\n" + json.dumps(
        [{"id": 0, "input": "Use {v7} if x < f(y)."}]
    )
    answer = json.dumps([{"id": 0, "output": "若 x < f(y)，使用{v7}。"}])
    assert _complete_batch(prompt, answer)


def test_pool_discards_damaged_formula_recovery_and_requests_the_batch_again(pool):
    from hashlib import sha256

    prompt = "## Here is the input:\n" + json.dumps(
        [{"id": 0, "input": 'Read <f id="2">RI₁</f>.'}]
    )
    good = json.dumps([{"id": 0, "output": '读取<f id="2">RI₁</f>。'}])
    damaged = json.dumps([{"id": 0, "output": "读取RI₁。"}])

    def serve(request):
        text = json.loads(request.content)["messages"][-1]["content"]
        return reply(good if text == prompt else "ok")

    translator = pool([candidate("a"), candidate("b")], serve)
    translator._recovery.set(sha256(prompt.encode()).hexdigest(), damaged)
    assert translator.do_llm_translate(prompt, {"request_json_mode": True}) == good


def test_resume_counts_display_equations_per_item_with_legacy_markers():
    inputs = [
        {"id": 0, "input": "See <eq/> then <eq/> and {v1}."},
        {"id": 1, "input": "See {2:x < 0}."},
    ]
    prompt = "## Here is the input:\n" + json.dumps(inputs)
    outputs = [
        {"id": 0, "output": "参见<eq/>、<eq/>和{v1}。"},
        {"id": 1, "output": "见{2:x < 0}。"},
    ]
    assert _complete_batch(prompt, json.dumps(outputs))
    outputs[0]["output"] = "参见<eq/>和{v1}。"
    assert not _complete_batch(prompt, json.dumps(outputs))
    outputs[1]["output"] += "<eq/>"
    assert not _complete_batch(prompt, json.dumps(outputs))


@pytest.mark.parametrize(
    "source,target,expected",
    [
        ("Read {31:U}.", "读取{31:U}。{32:}", False),
        ("Enter the literal {32:}.", "输入字面值。", False),
        ("Enter the literal {32:}.", "输入字面值{32:}。", True),
    ],
)
def test_resume_preserves_the_count_of_empty_value_markers(source, target, expected):
    prompt = "## Here is the input:\n" + json.dumps([{"id": 0, "input": source}])
    answer = json.dumps([{"id": 0, "output": target}])
    assert _complete_batch(prompt, answer) is expected


def test_resume_keeps_conditions_with_their_clauses_in_translated_order():
    source = "If {1:x > 0}, increase {2:U}. If {3:x < 0}, decrease {4:U}."
    target = "当{3:x < 0}时减小{4:U}，当{1:x > 0}时增大{2:U}。"
    prompt = "## Here is the input:\n" + json.dumps([{"id": 0, "input": source}])
    assert _complete_batch(prompt, json.dumps([{"id": 0, "output": target}]))
    for invalid in [target.replace("x < 0", "x > 0"), target.replace("4:U", "2:U")]:
        assert not _complete_batch(prompt, json.dumps([{"id": 0, "output": invalid}]))


def test_resume_can_move_a_condition_past_styled_prose_but_not_into_it():
    source = "<style id='1'>Increase</style> {2:U} if {3:x > 0}."
    prompt = "## Here is the input:\n" + json.dumps([{"id": 0, "input": source}])
    translated = "当{3:x > 0}时<style id='1'>增大</style>{2:U}。"
    moved = "当{3:x > 0}时<style id='1'>增大{2:U}</style>。"
    assert _complete_batch(prompt, json.dumps([{"id": 0, "output": translated}]))
    assert not _complete_batch(prompt, json.dumps([{"id": 0, "output": moved}]))


@pytest.mark.parametrize(
    "extra",
    ["P = Q/R", "P=Q/R", "r_(j)=g(h(z),w)", "{31:P}", "{v77}", "Q"],
)
def test_resume_ignores_context_markers_and_rejects_math_copies(extra):
    item = {
        "id": 0,
        "input": "Use {v18} to compare {12:Q}.",
        "math_context": {
            "equations": [{"label": "(8)", "lines": ["P = Q/R"]}],
            "inline": {"v18": "r_(j)=g(h(z),w)"},
            "variables": {"Q": "the discharge in {31:P} and {v77}"},
        },
    }
    prompt = "## Here is the input:\n" + json.dumps([item])
    output = "比较{12:Q}时使用{v18}。"
    answer = json.dumps([{"id": 0, "output": output}])
    assert _complete_batch(prompt, answer)
    copied = output.replace("{12:Q}", "{12:Q}" + extra)
    assert not _complete_batch(prompt, json.dumps([{"id": 0, "output": copied}]))


def test_resume_rejects_copied_values_without_equation_context():
    prompt = '## Here is the input:\n[{"id":0,"input":"Measure {15:I} and {30:0.950}."}]'
    for invalid in ["测量I{15:I}及{30:0.950}。", "测量{15:I}及{30:0.950}0.950。"]:
        assert not _complete_batch(prompt, json.dumps([{"id": 0, "output": invalid}]))


def test_resume_allows_original_literals_and_partial_word_matches():
    source = "Use {9:U} and {10:m} then {11:U}. See U."
    prompt = "## Here is the input:\n" + json.dumps([{"id": 0, "input": source}])
    for translated in [
        "GPU{9:U} with {11:U} Units and {10:m} m/s.",
        "{11:U} U0 with {10:m} mm and {9:U} U_test.",
        "先用{11:U}，后用{10:m}，再用{9:U} U。",
    ]:
        assert _complete_batch(prompt, json.dumps([{"id": 0, "output": translated}]))


def test_resume_rejects_copy_from_another_items_context():
    inputs = [
        {"id": 0, "input": "Use {v7}.", "math_context": {"inline": {"v7": "f(g(u),v)"}}},
        {"id": 1, "input": "Check the result."},
    ]
    prompt = "## Here is the input:\n" + json.dumps(inputs)
    outputs = [{"id": 0, "output": "使用{v7}。"}, {"id": 1, "output": "核对结果 f(g(u),v)。"}]
    assert not _complete_batch(prompt, json.dumps(outputs))
    outputs[1] = {"id": 1, "output": "核对结果。", "math_context": inputs[0]["math_context"]}
    assert not _complete_batch(prompt, json.dumps(outputs))


def test_provider_switch_keeps_math_context_and_does_not_share_recovery(pool, monkeypatch):
    monkeypatch.setattr("pdf2zh_next.translator.failover.ROUND_WAIT", 0)
    calls = []
    answer = '[{"id":0,"output":"使用{v18}。"}]'

    def serve(request):
        body = json.loads(request.content)
        prompt = body["messages"][-1]["content"]
        if prompt == "fail":
            return httpx.Response(503)
        if not prompt.startswith("## Here is the input:"):
            return reply()
        calls.append((body["model"], prompt))
        if body["model"] == "first":
            return httpx.Response(503)
        return reply(answer)

    providers = [candidate("first"), candidate("second")]
    translator = pool(providers, serve)
    params = {"request_json_mode": True}
    item = {"id": 0, "input": "Use {v18}."}
    for expression in ["f(g(u),v)", "f(g(v),u)"]:
        item["math_context"] = {"inline": {"v18": expression}}
        prompt = "## Here is the input:\n" + json.dumps([item])
        assert translator.do_llm_translate(prompt, params) == answer
    assert [model for model, _ in calls] == ["first", "second", "second"]
    assert calls[0][1] == calls[1][1] != calls[2][1]
    with pytest.raises(RuntimeError, match="EXHAUSTED"):
        translator.do_llm_translate("fail", params)
    resumed = pool(providers, serve)
    for _, request in calls[1:]:
        assert resumed.do_llm_translate(request, params) == answer
    assert len(calls) == 3


def test_resume_keeps_markers_in_their_item_and_reference_span():
    source = (
        "<ref-part-0><ref-0/>{12:4} layers and {13:4} nodes</ref-part-0>"
        "<ref-part-1><ref-1/>{14:U}</ref-part-1>"
    )
    target = (
        "<ref-part-0><ref-0/>{13:4} 个节点和 {12:4} 层</ref-part-0>"
        "<ref-part-1><ref-1/>{14:U}</ref-part-1>"
    )
    prompt = "## Here is the input:\n" + json.dumps(
        [{"id": 0, "input": source}, {"id": 1, "input": "Use {15:U}."}]
    )

    def answer(reference, body):
        return json.dumps([{"id": 1, "output": body}, {"id": 0, "output": reference}])

    assert _complete_batch(prompt, answer(target, "使用{15:U}。"))
    moved = target.replace("{14:U}", "").replace("{12:4}", "{12:4}{14:U}")
    assert not _complete_batch(prompt, answer(moved, "使用{15:U}。"))
    swapped = target.replace("{14:U}", "{15:U}")
    assert not _complete_batch(prompt, answer(swapped, "使用{14:U}。"))
    reordered = target.replace("<ref-0/>", "").replace("<ref-1/>", "<ref-1/><ref-0/>")
    assert not _complete_batch(prompt, answer(reordered, "使用{15:U}。"))


def test_resume_is_revalidated_before_cache_commit(pool, monkeypatch):
    from types import SimpleNamespace

    from babeldoc.rust_translation_service import RustTranslatorService

    monkeypatch.setattr("pdf2zh_next.translator.failover.ROUND_WAIT", 0)
    providers = [candidate("a"), candidate("b")]
    calls = []
    batch = '## Here is the input:\n[{"id":0,"input":"Use {v1} if {2:x > 0}."}]'
    good = '[{"id":0,"output":"当{2:x > 0}时使用{v1}。"}]'
    params = {"request_json_mode": True}

    def serve(request):
        text = json.loads(request.content)["messages"][-1]["content"]
        calls.append(text)
        if text == "fail":
            return httpx.Response(503)
        return reply(good if text == batch else "ok")

    def service():
        translator = pool(providers, serve)
        config = SimpleNamespace(
            body_cache=translator.get_body_cache(), raise_if_cancelled=lambda: None
        )
        return RustTranslatorService(translator, config)

    first = service()
    assert first.request_body("batch", batch, params) == (good, False)
    with pytest.raises(RuntimeError, match="EXHAUSTED"):
        first.request_body("batch", "fail", params)
    second = service()
    assert second.translation_config.body_cache.get("batch", batch) is None
    assert second.request_body("batch", batch, params) == (good, False)
    assert calls.count(batch) == 1
    second.commit_body("batch", batch, good)
    assert service().request_body("batch", batch, params) == (good, True)


@pytest.mark.parametrize(
    "metadata,expected",
    [
        ({}, "body <end_of_turn> and <end_of_turn>"),
        ({"stop_sequence": "<end_of_turn>"}, "body <end_of_turn> and"),
    ],
)
def test_pool_xinference_only_removes_explicit_stop_sequence(pool, metadata, expected):
    def serve(_request):
        choice = {
            "message": {"content": "body <end_of_turn> and <end_of_turn>"},
            "finish_reason": "stop",
            **metadata,
        }
        return httpx.Response(200, json={"choices": [choice]})

    local = {
        "engine": "xinference",
        "detail": {"xinference_host": "http://local.invalid"},
    }
    translator = pool([local, candidate("backup")], serve)
    assert translator.llm_translate("body", True) == expected


@pytest.mark.parametrize("with_xinference", [True, False])
def test_pool_decoder_change_scopes_plain_body_and_recovery_cache(
    pool, with_xinference
):
    from hashlib import sha256

    from pdf2zh_next.translator.cache import BodyTranslationCache
    from pdf2zh_next.translator.cache import TranslationCache

    local = {
        "engine": "xinference",
        "detail": {"xinference_host": "http://local.invalid"},
    }
    providers = [candidate("first"), local if with_xinference else candidate("second")]
    batch = '## Here is the input:\n[{"id":0,"input":"test"}]'
    previous = '[{"id":0,"output":"body"}]'
    current = '[{"id":0,"output":"body <end_of_turn>"}]'

    def serve(request):
        text = json.loads(request.content)["messages"][-1]["content"]
        return reply(current if text == batch else "body <end_of_turn>")

    translator = pool(providers, serve)
    # Recreate the on-disk identity from before response decoding was versioned.
    identity = [
        (
            item["engine"],
            {
                k: v
                for k, v in item["detail"].items()
                if not k.endswith(("_key", "_timeout"))
            },
        )
        for item in providers
    ]
    fingerprint = sha256(
        json.dumps([identity, translator.prompt("")], sort_keys=True).encode()
    ).hexdigest()
    old_params = {
        "lang_in": translator.lang_in,
        "lang_out": translator.lang_out,
        "pool": fingerprint,
    }
    old = TranslationCache("llm-pool-v1", old_params)
    old.set("source", "body")
    BodyTranslationCache(old, {}, lambda: None).set("batch", batch, previous)
    recovery = TranslationCache("pool-recovery-v1", old_params)
    key = sha256(batch.encode()).hexdigest()
    recovery.set(key, previous)
    assert translator.get_body_cache().get("batch", batch) == (
        None if with_xinference else previous
    )
    assert translator.translate("source") == (
        "body <end_of_turn>" if with_xinference else "body"
    )
    assert translator.llm_translate(batch, True, {"request_json_mode": True}) == (
        current if with_xinference else previous
    )
    assert recovery.get(key) == (previous if with_xinference else None)
