"""One ordered provider pool per PDF. Only indices and counters leave the worker."""

import hashlib
import json
import re
import threading
import time
from collections import Counter
from html import unescape
from pathlib import Path

import httpx
import openai
from babeldoc.utils.atomic_integer import AtomicInteger

from pdf2zh_next.translator.base_rate_limiter import BaseRateLimiter
from pdf2zh_next.translator.base_translator import BaseTranslator
from pdf2zh_next.translator.cache import TranslationCache
from pdf2zh_next.translator.provider_attempt import TOKEN_COUNTERS
from pdf2zh_next.translator.provider_attempt import create_provider_attempt
from pdf2zh_next.translator.provider_attempt import provider_cache_params
from pdf2zh_next.translator.provider_attempt import provider_config
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import RequestWindow
from pdf2zh_next.translator.rate_limiter.qps_rate_limiter import quota_key
from pdf2zh_next.translator.translator_impl.openai import ProviderLimit
from pdf2zh_next.translator.translator_impl.openai import _retry_delay

ROUND_WAIT = 15.0
_MARKERS = re.compile(
    # Consume the complete escaped value before looking for any legacy markers.
    r'<f id="(?P<fid>[1-9][0-9]*)">(?P<value>(?:[^<>&]|&(?:amp|lt|gt);)+)</f>'
    r"|<eq/>|\{v\d+\}|\{\d+:[^{}\r\n]*\}"
    r"|</?(?:style\b|b\d+\b|ref-|(?:page|column)-break\b)[^<>]*>"
    r"|(?P<invalid><(?:\s*(?:/\s*)?(?i:f|eq)(?=[\s/>]|$)|/?[^\W\d][^<>]*>|[!?]))"
)
_WORD_PART = r"[A-Za-z0-9\u00c0-\u02af\u0300-\u052f\u2070-\u209fµ_/∕·^′″]"


def _group_markers(text, formula_ids):
    tags = []
    scopes = []
    objects = Counter()
    for match in _MARKERS.finditer(text):
        if match["invalid"]:
            raise ValueError("Unknown or malformed tag")
        marker = match.group()
        if fid := match["fid"]:
            if fid in formula_ids or not match["value"].strip():
                raise ValueError("Duplicate or empty formula")
            formula_ids.add(fid)
        if fid or marker == "<eq/>" or marker.startswith("{"):
            # A complete block can move within its scope. Never match by value alone.
            objects[tuple(scopes), marker] += 1
            continue
        tags.append(marker)
        if marker.startswith("</"):
            scopes.pop()
        elif not marker.endswith("/>"):
            scopes.append(marker)
    return tags, objects


def _read_only_math(items):
    expressions = set()
    for item in items:
        context = item.get("math_context", {})
        for equation in context.get("equations", []):
            expressions.update(equation["lines"])
        expressions.update(context.get("inline", {}).values())
        for symbol, definition in context.get("variables", {}).items():
            expressions.update((f"{symbol}={definition}", f'"{symbol}":"{definition}"'))
    return {"".join(value.split()) for value in expressions}


def _copies_math(source, target, expressions):
    if expressions:
        original = "".join(_MARKERS.sub(" ", source).split())
        translated = "".join(_MARKERS.sub(" ", target).split())
        if any(translated.count(value) > original.count(value) for value in expressions):
            return True
    for marker in _MARKERS.finditer(target):
        token = marker.group()
        if marker["fid"]:
            value = unescape(marker["value"])
        elif token.startswith("{") and ":" in token and not token.endswith(":}"):
            value = token.split(":", 1)[1][:-1]
        else:
            continue
        before = target[: marker.start()].rstrip()
        after = target[marker.end() :].lstrip()
        if before.endswith(value) or after.startswith(value):
            word = re.compile(rf"(?<!{_WORD_PART}){re.escape(value)}(?!{_WORD_PART})")
            if len(word.findall(target)) > len(word.findall(source)):
                return True
    return False


def _complete_batch(prompt, answer):
    """Conservative prefilter for interrupted batches. Rust still validates replay."""
    try:
        inputs = json.loads(prompt.rsplit("## Here is the input:", 1)[1])
        outputs = json.loads(answer)
        if not isinstance(outputs, list) or len(inputs) != len(outputs):
            return False
        # Python considers False, 0 and 0.0 equal. JSON item IDs are type-sensitive.
        expected = {(type(item["id"]), item["id"]): item["input"] for item in inputs}
        expressions = _read_only_math(inputs)
        source_ids, target_ids = set(), set()
        for item in outputs:
            source = expected.pop((type(item["id"]), item["id"]))
            target = item["output"]
            if (
                "math_context" in item
                or not isinstance(target, str)
                or not target.strip()
                or _group_markers(source, source_ids)
                != _group_markers(target, target_ids)
                or _copies_math(source, target, expressions)
            ):
                return False
        return not expected
    except (ValueError, TypeError, IndexError, KeyError):
        return False


def _failure(error):
    """Classify only failures at the provider boundary. Never emit response bodies."""
    if isinstance(error, ProviderLimit):
        if error.quota:
            return "quota", True, 0
        opted_out = (
            error.response.headers.get("x-should-retry", "").strip().lower() == "false"
        )
        return "429", opted_out or error.delay > 60, error.delay
    response = getattr(error, "response", None)
    status = getattr(response, "status_code", None) or getattr(
        error, "status_code", None
    )
    if status:
        codes = {str(getattr(error, "code", "") or "").lower()}
        if response is not None and 400 <= status < 500:
            try:
                payload = response.json()
                info = payload.get("error", payload)
                codes.update(str(info.get(k, "")).lower() for k in ("type", "code"))
                message = str(info.get("message", "")).lower()
                if any(
                    s in message
                    for s in (
                        "insufficient balance",
                        "credit balance is too low",
                        "余额不足",
                    )
                ):
                    codes.add("insufficient_balance")
            except (ValueError, AttributeError, TypeError):
                pass
        if status == 402 or codes.intersection(
            ("insufficient_quota", "insufficient_balance", "billing_hard_limit_reached")
        ):
            return "quota", True, 0
        permanent = status in (401, 403, 404, 405, 410) or bool(
            codes.intersection(
                (
                    "model_not_found",
                    "invalid_model",
                    "unsupported_model",
                    "unsupported_endpoint",
                    "invalid_api_key",
                    "authentication_error",
                    "permission_error",
                    "unsupported_parameter",
                )
            )
        )
        return (
            str(status) if 400 <= status < 600 else "invalid_response",
            permanent,
            _retry_delay(error) or 0,
        )
    if isinstance(
        error, (httpx.TimeoutException, openai.APITimeoutError, TimeoutError)
    ):
        return "timeout", False, 0
    if isinstance(
        error, (httpx.TransportError, openai.APIConnectionError, ConnectionError)
    ):
        return "network", False, 0
    if isinstance(
        error,
        (
            ValueError,
            KeyError,
            IndexError,
            AttributeError,
            TypeError,
            openai.APIResponseValidationError,
        ),
    ):
        return "invalid_response", False, 0
    return None


class _ReselectProviderError(Exception):
    """The prepared request lost its slot while waiting for a dispatch permit."""


class _AttemptPermit:
    """A single slot, reserved either before preparation or at HTTP dispatch."""

    def __init__(self, pool, generation, index, deadline):
        self.pool = pool
        self.generation = generation
        self.index = index
        self.deadline = deadline
        self.reserved = False

    def reserve(self):
        if not self.reserved:
            self.pool._reserve(self.generation, self.index, self.deadline)
            self.reserved = True

    def __call__(self):
        self.reserve()
        with self.pool._lock:
            now = time.monotonic()
            if self.deadline is not None and now >= self.deadline:
                raise TimeoutError("Author translation deadline")
            self.pool._stats[self.index]["requests"] += 1
            return self.deadline - now if self.deadline is not None else None


class FailoverTranslator(BaseTranslator):
    name = "llm-pool-v1"
    model = "pool"

    def __init__(self, settings, rate_limiter):
        super().__init__(settings, rate_limiter or BaseRateLimiter())
        path = Path(settings.basic.llm_failover_file)
        self._status = path.with_name("failover-status.json")
        try:
            entries = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(entries, list) or len(entries) < 2:
                raise ValueError
            self._configs = [provider_config(entry) for entry in entries]
            windows = {}
            self._windows = []
            for index, (entry, config) in enumerate(
                zip(entries, self._configs, strict=True)
            ):
                key = quota_key(config)
                window = windows.setdefault(key or index, RequestWindow())
                if "rpm" in entry:
                    rpm = entry["rpm"]
                    if key is None or type(rpm) is not int or rpm < 1:
                        raise ValueError
                    window.rpm = min(window.rpm or rpm, rpm)
                self._windows.append(window)
        except (OSError, KeyError, TypeError, ValueError, AttributeError):
            raise ValueError("Invalid LLM failover configuration") from None
        identity = [
            (
                e["engine"],
                {
                    k: v
                    for k, v in e["detail"].items()
                    if not k.endswith(("_key", "_timeout"))
                },
            )
            for e in entries
        ]
        fingerprint = hashlib.sha256(
            json.dumps([identity, self.prompt("")], sort_keys=True).encode()
        ).hexdigest()
        self.add_cache_impact_parameters("pool", fingerprint)
        for config in self._configs:
            self.cache.update_params(provider_cache_params(config))
        # BabelDOC commits validated body responses at the end of the stage.
        # Keep interrupted work separate so replays always take the parser path.
        self._recovery = TranslationCache("pool-recovery-v1", self.cache.params)
        self._pending = {}
        self._settings = settings
        self._clients = {}
        self._lock = threading.RLock()
        self._generation = self._index = 0
        self._round = 1
        self._tried = set()
        self._recovered = False
        self._wait_until = 0.0
        self._disabled = set()
        self._history = []
        self._state = "active"
        self._stats = [
            {"requests": 0, "failures": 0, "tokens": 0, "reason": ""} for _ in entries
        ]
        self.checkpoint = lambda: None
        self._publish()

    def bind_cancellation(self, checkpoint):
        super().bind_cancellation(checkpoint)
        self.checkpoint = checkpoint

    def __getattr__(self, name):
        if name in TOKEN_COUNTERS:
            with self._lock:
                value = sum(
                    getattr(client, name).value for client in self._clients.values()
                )
            return AtomicInteger(value)
        raise AttributeError(name)

    def _publish(self):
        snapshot = {
            "current": self._index,
            "round": self._round,
            "state": self._state,
            "history": self._history,
            "providers": self._stats,
        }
        temporary = self._status.with_suffix(".tmp")
        try:
            temporary.write_text(json.dumps(snapshot), encoding="utf-8")
            temporary.replace(self._status)
        except OSError:
            # A transient reader lock must not cause a second paid request.
            pass

    def _mark_tried(self, index):
        if self._recovered:
            # A later outage gets a fresh budget, starting at the sticky provider.
            self._round = 1
            self._tried = set(range(index))
            self._recovered = False
        self._tried.add(index)

    def _advance(self, reason):
        now = time.monotonic()
        remaining = [
            i
            for i in range(len(self._configs))
            if i not in self._disabled and i not in self._tried
        ]
        available = next(
            (i for i in remaining if self._windows[i].ready_at(now) <= now), None
        )
        self._generation += 1
        if available is not None:
            if available != self._index:
                self._history.append(
                    {"from": self._index, "to": available, "reason": reason}
                )
            self._index = available
            self._state = "active"
        elif remaining:
            self._wait_until = min(self._windows[i].ready_at(now) for i in remaining)
            self._state = "waiting"
        elif self._round == 1 and len(self._disabled) < len(self._configs):
            self._round = 2
            self._tried.clear()
            self._state = "waiting"
            self._wait_until = now + ROUND_WAIT
        else:
            self._state = "exhausted"
            for key, answer in self._pending.items():
                self._recovery.set(key, answer)
            self._pending.clear()
        self._publish()

    def _select(self, deadline):
        while True:
            self.checkpoint()
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise TimeoutError("Author translation deadline")
            with self._lock:
                if self._state == "exhausted":
                    raise RuntimeError("LLM_FAILOVER_EXHAUSTED")
                if self._state == "waiting":
                    delay = self._wait_until - now
                    if delay <= 0:
                        self._advance(self._stats[self._index]["reason"])
                        continue
                else:
                    delay = self._windows[self._index].ready_at(now) - now
                    if delay <= 0:
                        return self._generation, self._index
            if delay > 0:
                if deadline is not None and now + delay >= deadline:
                    raise TimeoutError("Author translation deadline")
                time.sleep(min(delay, 0.1))

    def _reserve(self, generation, index, deadline):
        self.checkpoint()
        params = None
        if deadline is not None:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                raise TimeoutError("Author translation deadline")
            params = {"author_timeout": remaining}
        self.rate_limiter.wait(params)
        self.checkpoint()
        with self._lock:
            now = time.monotonic()
            if deadline is not None and now >= deadline:
                raise TimeoutError("Author translation deadline")
            if generation != self._generation or self._windows[index].acquire(now):
                raise _ReselectProviderError

    def _dispatch(self, translate, text, rate_limit_params):
        return translate(text, rate_limit_params)

    def do_translate(self, text, rate_limit_params=None):
        return self._request(self.prompt(text), rate_limit_params)

    def do_llm_translate(self, text, rate_limit_params=None):
        if text is None:
            return None
        key = None
        if (
            not self.ignore_cache
            and (rate_limit_params or {}).get("request_json_mode")
            and "## Here is the input:" in text
        ):
            self.checkpoint()
            key = hashlib.sha256(text.encode()).hexdigest()
            previous = self._recovery.take(key)
            if previous and _complete_batch(text, previous):
                with self._lock:
                    self._pending[key] = previous
                return previous
        answer = self._request([{"role": "user", "content": text}], rate_limit_params)
        if key and _complete_batch(text, answer):
            with self._lock:
                if self._state == "exhausted":
                    self._recovery.set(key, answer)
                else:
                    self._pending[key] = answer
        return answer

    def _request(self, messages, rate_limit_params):
        params = dict(rate_limit_params or {})
        budget = params.get("author_timeout")
        deadline = time.monotonic() + budget if budget is not None else None
        while True:
            generation, index = self._select(deadline)
            client = None
            try:
                with self._lock:
                    if index not in self._clients:
                        self._clients[index] = create_provider_attempt(
                            self._settings, self._configs[index]
                        )
                    client = self._clients[index]
                permit = _AttemptPermit(self, generation, index, deadline)
                answer = client.request_once(messages, params, permit=permit)
                if not answer or not answer.strip():
                    raise ValueError("Empty translation")
            except _ReselectProviderError:
                continue
            except (TimeoutError, InterruptedError):
                raise
            except Exception as error:
                failure = _failure(error)
                if failure is None:
                    raise RuntimeError(
                        "Unexpected translation provider error"
                    ) from None
                reason, permanent, cooldown = failure
                with self._lock:
                    stats = self._stats[index]
                    stats["failures"] += 1
                    stats["reason"] = reason
                    if client is not None:
                        stats["tokens"] = client.token_count.value
                    window = self._windows[index]
                    if permanent and reason in ("quota", "429"):
                        self._disabled.update(
                            i for i, w in enumerate(self._windows) if w is window
                        )
                    elif permanent:
                        self._disabled.add(index)
                    elif cooldown:
                        window.defer(cooldown)
                    if deadline is not None and time.monotonic() >= deadline:
                        # Settle disabled-provider routing locally; an expired
                        # byline must not wait, reserve or send another attempt.
                        if self._state == "active" and self._index in self._disabled:
                            self._mark_tried(self._index)
                            self._advance(reason)
                        else:
                            self._publish()
                        raise TimeoutError("Author translation deadline") from None
                    if generation == self._generation or (
                        self._state == "active" and self._index in self._disabled
                    ):
                        self._mark_tried(index)
                        self._advance(reason)
                    else:
                        self._publish()
                continue
            with self._lock:
                if generation == self._generation:
                    self._recovered = True
                self._stats[index]["tokens"] = client.token_count.value
                self._publish()
            return answer
