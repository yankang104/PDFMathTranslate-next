from __future__ import annotations

import json
import subprocess
import sys
import traceback
import unittest
from contextlib import contextmanager
from pathlib import Path
from tempfile import TemporaryDirectory
from textwrap import dedent
from unittest.mock import Mock
from unittest.mock import patch

import httpx
import openai
from pdf2zh_next.config.main import ConfigManager
from pdf2zh_next.config.main import build_args_parser
from pdf2zh_next.config.model import SettingsModel
from pdf2zh_next.config.translate_engine_model import OpenAICompatibleSettings
from pdf2zh_next.translator import cache
from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.translator_impl.openai import OpenAITranslator
from peewee import SqliteDatabase

CHAT_RESPONSE = {
    "id": "chatcmpl_test",
    "object": "chat.completion",
    "created": 1,
    "model": "test-model",
    "choices": [
        {
            "index": 0,
            "message": {"role": "assistant", "content": "chat translation"},
            "finish_reason": "stop",
        }
    ],
}
RESPONSES_RESPONSE = {
    "id": "resp_test",
    "object": "response",
    "created_at": 1,
    "model": "test-model",
    "status": "completed",
    "output": [
        {
            "id": "msg_test",
            "type": "message",
            "status": "completed",
            "role": "assistant",
            "content": [
                {"type": "output_text", "text": "responses", "annotations": []},
                {"type": "output_text", "text": " translation", "annotations": []},
            ],
        }
    ],
    "usage": {
        "input_tokens": 11,
        "input_tokens_details": {"cached_tokens": 4},
        "output_tokens": 3,
        "output_tokens_details": {"reasoning_tokens": 1},
        "total_tokens": 14,
    },
}
MESSAGES_RESPONSE = {
    "id": "msg_test",
    "type": "message",
    "role": "assistant",
    "model": "test-model",
    "content": [
        {"type": "thinking", "thinking": "scratchpad", "signature": "opaque"},
        {"type": "text", "text": "messages"},
        {"type": "redacted_thinking", "data": "opaque"},
        {"type": "text", "text": " translation"},
    ],
    "stop_reason": "end_turn",
    "stop_sequence": None,
    "usage": {
        "input_tokens": 2,
        "cache_creation_input_tokens": 5,
        "cache_read_input_tokens": 4,
        "output_tokens": 3,
    },
}


@contextmanager
def in_memory_translation_cache():
    database = SqliteDatabase(":memory:")
    with database.bind_ctx([cache._TranslationCache]), database.connection_context():
        database.create_tables([cache._TranslationCache])
        yield


class TranslatorWithSystemPrompt(OpenAITranslator):
    def prompt(self, text):
        return [
            {"role": "system", "content": "Preserve all placeholders."},
            {"role": "user", "content": text},
        ]


class TestNativeConfigFile(unittest.TestCase):
    def setUp(self):
        temporary = TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.directory = Path(temporary.name)
        self.defaults = self.directory / "defaults.toml"
        self.defaults.write_text(
            "[openaicompatible_detail]\n"
            'openai_compatible_api_key = "saved-placeholder-key"\n'
            'openai_compatible_base_url = "https://saved.invalid/v1"\n',
            encoding="utf-8",
        )

    def initialize_cli(self, file, protocol):
        args = [
            "pdf2zh_next",
            "--openaicompatible",
            "--openai-compatible-api-protocol",
            protocol,
            "--config-file",
            str(file),
        ]
        with (
            patch.object(ConfigManager, "_instance", None),
            patch.object(ConfigManager, "_default_config_file_path", self.defaults),
            patch.object(ConfigManager, "_update_version_default_config"),
            patch.dict("os.environ", clear=True),
            patch("sys.argv", args),
        ):
            return ConfigManager().initialize_cli_config()

    def test_native_explicit_config_errors_are_sanitized(self):
        for name, source in (
            ("missing", None),
            ("empty", "# comment only\n"),
            ("malformed", "[openaicompatible_detail]\nopenai_compatible_api_key = [\n"),
            (
                "invalid",
                '[openaicompatible_detail]\nopenai_compatible_api_key = ["private-test-value"]\n',
            ),
            ("missing-credentials", "[translation]\nqps = 2\n"),
        ):
            with self.subTest(name=name):
                job = self.directory / f"{name}.toml"
                if source is not None:
                    job.write_text(source, encoding="utf-8")

                with (
                    self.assertNoLogs("pdf2zh_next.config.main", level="WARNING"),
                    self.assertRaisesRegex(ValueError, "--config-file") as raised,
                ):
                    self.initialize_cli(job, "openai-responses")

                formatted = "".join(traceback.format_exception(raised.exception))
                self.assertNotIn("private-test-value", formatted)
                self.assertNotIn("saved-placeholder-key", formatted)

    def test_valid_native_explicit_config_uses_job_credentials(self):
        job = self.directory / "job.toml"
        job.write_text(
            "[openaicompatible_detail]\n"
            'openai_compatible_api_key = "job-placeholder-key"\n'
            'openai_compatible_base_url = "https://job.invalid/v1"\n',
            encoding="utf-8",
        )

        settings = self.initialize_cli(job, "anthropic-messages")

        self.assertEqual(
            settings.openaicompatible_detail.openai_compatible_api_key,
            "job-placeholder-key",
        )
        self.assertEqual(
            settings.openaicompatible_detail.openai_compatible_base_url,
            "https://job.invalid/v1",
        )

    def test_chat_falls_back_to_defaults_when_explicit_config_is_missing(self):
        settings = self.initialize_cli(
            self.directory / "missing.toml", "openai-compatible"
        )

        self.assertEqual(
            settings.openaicompatible_detail.openai_compatible_api_key,
            "saved-placeholder-key",
        )

    def test_invalid_explicit_rpm_cannot_fall_back_to_unlimited_defaults(self):
        job = self.directory / "job.toml"
        job.write_text('[translation]\nrpm = "invalid"\n', encoding="utf-8")
        with self.assertRaisesRegex(ValueError, "--config-file"):
            self.initialize_cli(job, "openai-compatible")


class TestOpenAINativeProtocols(unittest.TestCase):
    def test_cli_writes_engine_errors_to_stderr(self):
        script = dedent("""\
            import asyncio
            import logging
            from types import SimpleNamespace
            from unittest.mock import patch

            import pdf2zh_next.main as cli

            settings = SimpleNamespace(basic=SimpleNamespace(
                debug=False, version=False, gui=False, input_files={"test.pdf"},
            ))

            async def fail_translation(settings, *, ignore_error):
                logging.getLogger("pdf2zh_next.high_level").error("Error code: 403")
                return 1

            with (
                patch.object(cli.ConfigManager, "initialize_config", return_value=settings),
                patch.object(cli.babeldoc.assets.assets, "warmup"),
                patch.object(cli, "do_translate_file_async", fail_translation),
            ):
                raise SystemExit(asyncio.run(cli.main()))
            """)
        result = subprocess.run(
            [sys.executable, "-c", script],
            check=False,
            capture_output=True,
            text=True,
            encoding="utf-8",
            timeout=30,
        )

        self.assertIn("Error code: 403", result.stderr)
        self.assertEqual(result.returncode, 1)

    def create_translator(
        self,
        protocol,
        base_url="https://proxy.invalid",
        translator_class=OpenAITranslator,
        initial_response=None,
        failure_statuses=(),
        **options,
    ):
        requests = []

        def handle_request(request):
            index = len(requests)
            requests.append(request)
            if index < len(failure_statuses):
                return httpx.Response(
                    failure_statuses[index],
                    json={
                        "error": {"message": "Our servers are currently overloaded."}
                    },
                )
            if len(requests) == 1 and initial_response is not None:
                return initial_response
            if request.url.path.endswith("/responses"):
                return httpx.Response(200, json=RESPONSES_RESPONSE)
            if request.url.path.endswith("/messages"):
                return httpx.Response(200, json=MESSAGES_RESPONSE)
            if request.url.path.endswith("/chat/completions"):
                return httpx.Response(200, json=CHAT_RESPONSE)
            raise AssertionError(f"Unexpected endpoint: {request.url}")

        settings = SettingsModel(
            translate_engine_settings=OpenAICompatibleSettings(
                openai_compatible_api_protocol=protocol,
                openai_compatible_model="test-model",
                openai_compatible_base_url=base_url,
                openai_compatible_api_key="dummy-key",
                **options,
            )
        )
        settings.validate_settings()
        settings = settings.clone()
        settings.validate_settings()
        transport = httpx.MockTransport(handle_request)
        with (
            patch.object(httpx.Client, "_init_transport", return_value=transport),
            patch.dict("os.environ", {"NO_PROXY": "*"}),
        ):
            translator = translator_class(settings, BaseRateLimiter())
        self.addCleanup(translator.client.close)
        return translator, requests

    def test_pool_protocols_mark_only_body_batches_and_ignore_ambient_proxies(self):
        with in_memory_translation_cache(), patch(
            'pdf2zh_next.translator.translator_impl.openai.job_directory', return_value=Path('job')
        ):
            for protocol in ('openai-compatible', 'openai-responses', 'anthropic-messages'):
                with self.subTest(protocol=protocol):
                    translator, requests = self.create_translator(protocol)
                    transport = translator.client if protocol == 'anthropic-messages' else translator.client._client
                    self.assertFalse(transport.trust_env)
                    messages = [{'role': 'user', 'content': 'test'}]
                    translator._send(messages, {'body_batch': True})
                    translator._send(messages, {})
                    self.assertEqual(requests[0].headers['X-PDF2zh-Batch'], '1')
                    self.assertNotIn('X-PDF2zh-Batch', requests[1].headers)
                    self.assertNotIn('extra_headers', json.loads(requests[0].content))

    def test_pool_forwards_actual_read_timeout_after_dispatch_wait(self):
        with in_memory_translation_cache(), patch(
            'pdf2zh_next.translator.translator_impl.openai.job_directory', return_value=Path('job')
        ):
            translator, requests = self.create_translator('openai-compatible')
            messages = [{'role': 'user', 'content': 'test'}]
            translator.request_once(messages, {'author_timeout': 8}, permit=lambda: 1.25)
            self.assertEqual(requests[0].extensions['timeout']['read'], 1.25)
            self.assertEqual(requests[0].headers['X-PDF2zh-Read-Timeout'], '1.25')
        with in_memory_translation_cache():
            translator, requests = self.create_translator('openai-compatible')
            translator.request_once(messages, {'author_timeout': 8}, permit=lambda: 1.25)
            self.assertNotIn('X-PDF2zh-Read-Timeout', requests[0].headers)

    def test_compatible_protocol_is_a_cli_option(self):
        parser, _ = build_args_parser()
        args, unknown = parser.parse_known_args(
            [
                "--openaicompatible",
                "--openai-compatible-api-protocol",
                "openai-responses",
            ]
        )

        self.assertEqual(unknown, [])
        self.assertEqual(args.openai_compatible_api_protocol, "openai-responses")

    def test_unknown_compatible_protocol_fails_validation(self):
        settings = OpenAICompatibleSettings(
            openai_compatible_api_key="dummy-key",
            openai_compatible_base_url="https://proxy.invalid",
            openai_compatible_api_protocol="unknown",
        )

        with self.assertRaisesRegex(ValueError, "protocol"):
            settings.validate_settings()

    def test_unsupported_native_reasoning_effort_fails_validation(self):
        for protocol, effort in (
            ("anthropic-messages", "minimal"),
            ("openai-responses", "auto"),
        ):
            with self.subTest(protocol=protocol, effort=effort):
                settings = OpenAICompatibleSettings(
                    openai_compatible_api_key="dummy-key",
                    openai_compatible_base_url="https://proxy.invalid",
                    openai_compatible_api_protocol=protocol,
                    openai_compatible_send_reasoning_effort=True,
                    openai_compatible_reasoning_effort=effort,
                )

                with self.assertRaisesRegex(ValueError, "Reasoning effort"):
                    settings.validate_settings()

    def test_native_endpoint_resolves_from_base_or_full_url(self):
        endpoints = [
            ("openai-responses", "https://proxy.invalid", "/v1/responses"),
            ("openai-responses", "https://proxy.invalid/", "/v1/responses"),
            ("openai-responses", "https://proxy.invalid/openai", "/openai/responses"),
            ("openai-responses", "https://proxy.invalid/responses", "/responses"),
            (
                "openai-responses",
                "https://proxy.invalid/chat/completions/",
                "/responses",
            ),
            (
                "openai-responses",
                "https://proxy.invalid/api/v1/messages/",
                "/api/v1/responses",
            ),
            ("anthropic-messages", "https://proxy.invalid", "/v1/messages"),
            ("anthropic-messages", "https://proxy.invalid/", "/v1/messages"),
            ("anthropic-messages", "https://proxy.invalid/claude", "/claude/messages"),
            ("anthropic-messages", "https://proxy.invalid/messages", "/messages"),
            (
                "anthropic-messages",
                "https://proxy.invalid/chat/completions/",
                "/messages",
            ),
            (
                "anthropic-messages",
                "https://proxy.invalid/api/v1/responses/",
                "/api/v1/messages",
            ),
        ]
        for protocol, base, expected_path in endpoints:
            with self.subTest(protocol=protocol, base=base):
                translator, requests = self.create_translator(
                    protocol, base, openai_compatible_reasoning_effort="high"
                )

                translator.do_translate("hello")

                self.assertEqual(requests[0].url.path, expected_path)
                payload = json.loads(requests[0].content)
                self.assertNotIn("reasoning", payload)
                self.assertNotIn("thinking", payload)
                self.assertNotIn("output_config", payload)

    def test_native_endpoint_preserves_gateway_query_parameters(self):
        for protocol, path in (
            ("openai-responses", "responses"),
            ("anthropic-messages", "messages"),
        ):
            with self.subTest(protocol=protocol):
                translator, requests = self.create_translator(
                    protocol,
                    f"https://proxy.invalid/proxy%2Ftenant/{path}?route=main&route=legacy&empty=",
                )

                translator.do_llm_translate("hello")

                url = requests[0].url
                self.assertEqual(
                    url.raw_path.split(b"?", 1)[0], f"/proxy%2Ftenant/{path}".encode()
                )
                self.assertEqual(
                    url.params.multi_items(),
                    [("route", "main"), ("route", "legacy"), ("empty", "")],
                )

    def test_responses_uses_input_and_reports_usage(self):
        translator, requests = self.create_translator(
            "openai-responses",
            openai_compatible_send_reasoning_effort=True,
            openai_compatible_reasoning_effort="xhigh",
            openai_compatible_enable_json_mode=True,
        )
        result = translator.do_llm_translate(
            "Return JSON.", {"request_json_mode": True}
        )

        self.assertEqual(result, "responses translation")
        request = requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.headers["authorization"], "Bearer dummy-key")
        self.assertNotIn("x-api-key", request.headers)
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "test-model")
        self.assertEqual(
            payload["input"][-1], {"role": "user", "content": "Return JSON."}
        )
        self.assertEqual(payload["reasoning"], {"effort": "xhigh"})
        self.assertEqual(payload["text"], {"format": {"type": "json_object"}})
        self.assertIs(payload["store"], False)
        self.assertNotIn("messages", payload)
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("response_format", payload)
        self.assert_usage(translator)

    def test_messages_makes_system_prompt_top_level_and_reports_usage(self):
        translator, requests = self.create_translator(
            "anthropic-messages",
            translator_class=TranslatorWithSystemPrompt,
            openai_compatible_send_reasoning_effort=True,
            openai_compatible_reasoning_effort="xhigh",
            openai_compatible_enable_json_mode=True,
        )
        result = translator.do_translate("hello", {"request_json_mode": True})

        self.assertEqual(result, "messages translation")
        request = requests[0]
        self.assertEqual(request.method, "POST")
        self.assertEqual(request.headers["x-api-key"], "dummy-key")
        self.assertEqual(request.headers["anthropic-version"], "2023-06-01")
        self.assertNotIn("authorization", request.headers)
        payload = json.loads(request.content)
        self.assertEqual(payload["model"], "test-model")
        self.assertGreater(payload["max_tokens"], 0)
        self.assertEqual(payload["messages"], [{"role": "user", "content": "hello"}])
        self.assertIn("Preserve all placeholders.", payload["system"])
        self.assertIn("JSON", payload["system"])
        self.assertEqual(payload["thinking"], {"type": "adaptive"})
        self.assertEqual(payload["output_config"], {"effort": "xhigh"})
        self.assertNotIn("reasoning_effort", payload)
        self.assertNotIn("response_format", payload)
        self.assert_usage(translator)

    def test_messages_retries_a_rate_limit(self):
        translator, requests = self.create_translator(
            "anthropic-messages",
            initial_response=httpx.Response(
                429,
                json={
                    "type": "error",
                    "error": {"type": "rate_limit_error", "message": "Slow down."},
                    "request_id": "req_test",
                },
            ),
        )

        with self.assertLogs(
            "pdf2zh_next.translator.translator_impl.openai", "WARNING"
        ):
            self.assertEqual(
                translator.do_llm_translate("hello"), "messages translation"
            )

        self.assertEqual([r.url.path for r in requests], ["/v1/messages"] * 2)

    def test_translation_recovers_after_temporary_gateway_failure(self):
        for protocol, failures, expected in (
            ("openai-responses", (502, 502, 502), "responses translation"),
            ("openai-compatible", (502, 502, 502), "chat translation"),
            ("anthropic-messages", (529, 503), "messages translation"),
        ):
            with self.subTest(protocol=protocol):
                translator, requests = self.create_translator(
                    protocol, failure_statuses=failures
                )

                with patch("time.sleep"):
                    try:
                        result = translator.do_llm_translate("Translate this batch.")
                    except (openai.APIStatusError, httpx.HTTPStatusError) as error:
                        self.fail(
                            f"Temporary gateway error escaped translation: {error}"
                        )

                self.assertEqual(result, expected)
                self.assertEqual(len(requests), len(failures) + 1)
                self.assertTrue(
                    all(request.content == requests[0].content for request in requests)
                )

    def test_byline_request_has_its_own_timeout_and_no_gateway_retries(self):
        for protocol in ("openai-compatible", "openai-responses", "anthropic-messages"):
            with self.subTest(protocol=protocol), patch("time.sleep"):
                translator, requests = self.create_translator(protocol, failure_statuses=(502,) * 5)
                translator.rate_limiter = Mock()
                with self.assertRaises((openai.APIStatusError, httpx.HTTPStatusError)):
                    translator.do_llm_translate("names", {"author_timeout": 8.0})
                self.assertEqual(len(requests), 1)
                translator.rate_limiter.wait.assert_called_once_with({"author_timeout": 8.0})
                self.assertEqual(requests[0].extensions["timeout"]["read"], 8.0)
                self.assertNotIn("timeout", json.loads(requests[0].content))

    def test_each_http_attempt_takes_one_permit(self):
        for protocol in ("openai-compatible", "openai-responses", "anthropic-messages"):
            with self.subTest(protocol=protocol), patch("time.sleep"):
                tr, requests = self.create_translator(protocol, failure_statuses=(429,) * 3)
                tr.rate_limiter = Mock()
                tr.llm_translate("sample", ignore_cache=True)
                self.assertEqual((len(requests), tr.rate_limiter.wait.call_count), (4, 4))
                self.assertEqual(tr.translate_call_count, 1)
                self.assertEqual(tr.http_request_count.value, 4)

    def test_probe_and_cached_translation_take_no_permits(self):
        for protocol in ("openai-compatible", "openai-responses", "anthropic-messages"):
            with self.subTest(protocol=protocol), in_memory_translation_cache():
                tr, requests = self.create_translator(protocol)
                tr.rate_limiter = Mock()
                self.assertIsNone(tr.do_llm_translate(None))
                self.assertEqual((len(requests), tr.rate_limiter.wait.call_count), (0, 0))
                first = tr.translate("sample")
                self.assertEqual(first, tr.translate("sample"))
                self.assertEqual((len(requests), tr.rate_limiter.wait.call_count), (1, 1))
                self.assertEqual(tr.http_request_count.value, 1)
                self.assertEqual(tr.translate_call_count, 2)

    def test_persistent_gateway_error_stops_and_preserves_http_status(self):
        for protocol, error_type, max_requests in (
            ("openai-responses", openai.InternalServerError, 4),
            ("anthropic-messages", httpx.HTTPStatusError, 4),
        ):
            with self.subTest(protocol=protocol):
                translator, requests = self.create_translator(
                    protocol, failure_statuses=(502,) * 20
                )

                with patch("time.sleep"), self.assertRaises(error_type) as raised:
                    translator.do_llm_translate("Translate this batch.")

                self.assertEqual(raised.exception.response.status_code, 502)
                self.assertEqual(len(requests), max_requests)

    def test_rate_limit_has_one_budget_and_honors_opt_out(self):
        for protocol in ("openai-compatible", "openai-responses", "anthropic-messages"):
            with self.subTest(protocol=protocol), patch("time.sleep"):
                translator, requests = self.create_translator(protocol, failure_statuses=(429,) * 5)
                translator.rate_limiter = Mock()
                with self.assertRaises(openai.RateLimitError):
                    translator.do_translate("sample")
                self.assertEqual(len(requests), 4)
                self.assertEqual(translator.rate_limiter.wait.call_count, 4)
            with self.subTest(protocol=protocol, opt_out=True), patch("time.sleep"):
                translator, requests = self.create_translator(
                    protocol, initial_response=httpx.Response(
                        429, headers={"x-should-retry": "false"}, json={"error": {"message": "stop"}}
                    ),
                )
                with self.assertRaises(openai.RateLimitError):
                    translator.do_translate("sample")
                self.assertEqual(len(requests), 1)

    def test_retry_after_waits_for_provider_or_stops_if_too_long(self):
        for header, value, delay in [("retry-after", "7", 7), ("retry-after-ms", "1250", 1.25), ("retry-after", "120", None)]:
            translator, requests = self.create_translator(
                "anthropic-messages", initial_response=httpx.Response(429, headers={header: value}, json={})
            )
            with self.subTest(value=value), patch("time.sleep") as sleep:
                if delay is None:
                    with self.assertRaises(openai.RateLimitError):
                        translator.do_translate("sample")
                    self.assertEqual(len(requests), 1)
                else:
                    self.assertEqual(translator.do_translate("sample"), "messages translation")
                    sleep.assert_called_once_with(delay)

    def test_gateway_retry_leaves_permanent_or_opted_out_errors_alone(self):
        for status, headers in ((403, {}), (502, {"x-should-retry": "false"})):
            with self.subTest(status=status):
                translator, requests = self.create_translator(
                    "openai-responses",
                    initial_response=httpx.Response(
                        status, headers=headers, json={"error": {"message": "Failure"}}
                    ),
                )

                translator.rate_limiter = Mock()
                with (
                    patch("time.sleep"),
                    self.assertRaises(openai.APIStatusError) as raised,
                ):
                    translator.do_llm_translate("Translate this batch.")

                self.assertEqual(raised.exception.status_code, status)
                self.assertEqual(len(requests), 1)
                translator.rate_limiter.wait.assert_called_once_with(None)

    def test_native_response_without_translation_text_fails(self):
        responses = {
            **RESPONSES_RESPONSE,
            "output": [{"type": "reasoning", "id": "rs_test", "summary": []}],
        }
        messages = {
            **MESSAGES_RESPONSE,
            "content": [
                {"type": "thinking", "thinking": "scratchpad", "signature": "opaque"},
            ],
        }
        for protocol, response in (
            ("openai-responses", responses),
            ("anthropic-messages", messages),
        ):
            with self.subTest(protocol=protocol):
                translator, _ = self.create_translator(
                    protocol, initial_response=httpx.Response(200, json=response)
                )

                with self.assertRaisesRegex(ValueError, "returned no translation text"):
                    translator.do_llm_translate("hello")

    def test_responses_rejects_partial_text_on_failure(self):
        message = RESPONSES_RESPONSE["output"][0]
        refusal = {
            **message,
            "content": [
                *message["content"],
                {"type": "refusal", "refusal": "Unable to continue."},
            ],
        }
        for output, diagnostic in (
            ({"status": "incomplete"}, "incomplete"),
            ({"status": "failed"}, "failed"),
            ({"output": [{**message, "status": "incomplete"}]}, "incomplete"),
            ({"output": [refusal]}, "refusal"),
        ):
            with self.subTest(diagnostic=diagnostic):
                translator, _ = self.create_translator(
                    "openai-responses",
                    initial_response=httpx.Response(
                        200, json={**RESPONSES_RESPONSE, **output}
                    ),
                )

                with self.assertRaisesRegex(ValueError, diagnostic):
                    translator.do_llm_translate("hello")

    def test_messages_rejects_partial_text_on_failure(self):
        for stop_reason in ("max_tokens", "refusal"):
            with self.subTest(stop_reason=stop_reason):
                translator, _ = self.create_translator(
                    "anthropic-messages",
                    initial_response=httpx.Response(
                        200, json={**MESSAGES_RESPONSE, "stop_reason": stop_reason}
                    ),
                )

                with self.assertRaisesRegex(ValueError, stop_reason):
                    translator.do_llm_translate("hello")

    def test_blank_chat_response_fails_without_poisoning_cache(self):
        for content in (None, "  ", "<think>reasoning</think>\n", "<think></think>"):
            choice = {**CHAT_RESPONSE["choices"][0], "message": {"role": "assistant", "content": content}}
            translator, requests = self.create_translator(
                "openai-compatible", initial_response=httpx.Response(200, json={**CHAT_RESPONSE, "choices": [choice]})
            )
            with self.subTest(content=content), in_memory_translation_cache():
                with self.assertRaisesRegex(ValueError, "no translation text"):
                    translator.llm_translate("sample")
                self.assertIsNone(translator.cache.get("sample"))
                self.assertEqual(translator.llm_translate("sample"), "chat translation")
                self.assertEqual(len(requests), 2)

    def test_old_blank_cache_entries_are_repaired_by_the_next_success(self):
        for method in ("translate", "llm_translate"):
            translator, requests = self.create_translator("openai-compatible")
            with self.subTest(method=method), in_memory_translation_cache():
                translator.cache.set("sample", " \t")
                translate = getattr(translator, method)
                self.assertEqual(translate("sample"), "chat translation")
                self.assertEqual(translate("sample"), "chat translation")
                self.assertEqual(len(requests), 1)
                self.assertEqual(translator.translate_cache_call_count, 1)

    def test_chat_does_not_cache_a_truncated_translation(self):
        partial = {
            **CHAT_RESPONSE["choices"][0],
            "message": {"role": "assistant", "content": "partial translation"},
            "finish_reason": "length",
        }
        translator, requests = self.create_translator(
            "openai-compatible",
            initial_response=httpx.Response(
                200, json={**CHAT_RESPONSE, "choices": [partial]}
            ),
        )

        with in_memory_translation_cache():
            with self.assertRaisesRegex(ValueError, "length"):
                translator.llm_translate("same input")

            self.assertEqual(translator.llm_translate("same input"), "chat translation")
            self.assertEqual(translator.llm_translate("same input"), "chat translation")
            self.assertEqual(len(requests), 2)

    def test_native_gateway_may_omit_completion_metadata(self):
        for protocol, response, field, expected in (
            ("openai-responses", RESPONSES_RESPONSE, "status", "responses translation"),
            (
                "anthropic-messages",
                MESSAGES_RESPONSE,
                "stop_reason",
                "messages translation",
            ),
        ):
            with self.subTest(protocol=protocol):
                payload = response.copy()
                del payload[field]
                if protocol == "openai-responses":
                    output = payload["output"][0].copy()
                    del output["status"]
                    payload["output"] = [output]
                translator, _ = self.create_translator(
                    protocol, initial_response=httpx.Response(200, json=payload)
                )

                self.assertEqual(translator.do_llm_translate("hello"), expected)

    def test_chat_and_native_translations_do_not_share_cache(self):
        with in_memory_translation_cache():
            for protocol, expected, count in (
                (None, "chat translation", 1),
                ("openai-compatible", "chat translation", 0),
                ("openai-responses", "responses translation", 1),
                ("anthropic-messages", "messages translation", 1),
            ):
                with self.subTest(protocol=protocol):
                    translator, requests = self.create_translator(
                        protocol, "https://proxy.invalid/v1/chat/completions/"
                    )
                    self.assertEqual(translator.translate("same input"), expected)
                    self.assertEqual(translator.translate("same input"), expected)
                    self.assertEqual(len(requests), count)

    def test_translation_cache_preserves_gateway_host_and_deployment_path(self):
        for protocol, endpoint, expected in (
            ("openai-compatible", "chat/completions", "chat translation"),
            ("openai-responses", "responses", "responses translation"),
            ("anthropic-messages", "messages", "messages translation"),
        ):
            for old_url, new_url in (
                ("https://other.invalid/v1", "https://gateway.invalid/v1"),
                (
                    "https://gateway.invalid/deployment-a",
                    "https://gateway.invalid/deployment-b",
                ),
            ):
                with (
                    self.subTest(protocol=protocol, old_url=old_url, new_url=new_url),
                    in_memory_translation_cache(),
                ):
                    old_gateway, old_requests = self.create_translator(
                        protocol, old_url
                    )
                    new_gateway, new_requests = self.create_translator(
                        protocol, new_url
                    )
                    same_gateway, same_requests = self.create_translator(
                        protocol, f"{new_url}/{endpoint}/"
                    )

                    self.assertEqual(old_gateway.llm_translate("same input"), expected)
                    self.assertEqual(len(old_requests), 1)
                    self.assertEqual(new_gateway.llm_translate("same input"), expected)
                    self.assertEqual(len(new_requests), 1)
                    self.assertEqual(same_gateway.llm_translate("same input"), expected)
                    self.assertEqual(same_requests, [])

    def test_native_translation_cache_scopes_queries_without_storing_url_credentials(
        self,
    ):
        for protocol, expected in (
            ("openai-responses", "responses translation"),
            ("anthropic-messages", "messages translation"),
        ):
            with self.subTest(protocol=protocol), in_memory_translation_cache():
                authenticated_url = (
                    "https://cache-fixture-user:cache-fixture-password@"
                    "gateway.invalid/v1?api_key=cache-fixture-token"
                )
                old_gateway, old_requests = self.create_translator(
                    protocol, f"{authenticated_url}&deployment=a"
                )
                new_gateway, new_requests = self.create_translator(
                    protocol, f"{authenticated_url}&deployment=b"
                )

                self.assertEqual(old_gateway.llm_translate("same input"), expected)
                self.assertEqual(old_requests[0].url.params["deployment"], "a")
                self.assertEqual(new_gateway.llm_translate("same input"), expected)
                self.assertEqual(len(new_requests), 1)
                self.assertEqual(new_requests[0].url.params["deployment"], "b")
                rows = list(cache._TranslationCache.select())
                self.assertEqual(len(rows), 2)
                for row in rows:
                    self.assertNotIn("cache-fixture-", row.translate_engine_params)

    def assert_usage(self, translator):
        self.assertEqual(translator.token_count.value, 14)
        self.assertEqual(translator.prompt_token_count.value, 11)
        self.assertEqual(translator.completion_token_count.value, 3)
        self.assertEqual(translator.cache_hit_prompt_token_count.value, 4)
