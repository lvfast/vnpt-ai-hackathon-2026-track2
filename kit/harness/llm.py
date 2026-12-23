"""Async LLM client wrapper for the VNPT AI OpenAI-compatible gateway.

Handles:
- Model resolution from VNPTAI_MODELS + self.model_connection
- Per-model concurrency throttling to reduce HTTP 429 rate-limit bursts
- Exponential backoff with jitter on transient 429 / 5xx / connection errors
- Model-specific reasoning parameters (enable_thinking vs reasoning_effort)
- Tracking response.id and token usage without ever logging the API key
"""
from __future__ import annotations

import asyncio
import json
import os
import random
import time
from dataclasses import dataclass
from typing import Any

import httpx
from openai import (
    APIConnectionError,
    APITimeoutError,
    AsyncOpenAI,
    BadRequestError,
    InternalServerError,
    RateLimitError,
)

# Shared per-(event-loop, model) semaphores so concurrent Harbor trials throttle cleanly
# instead of bursting the gateway all at the same millisecond.
_MODEL_SEMAPHORES: dict[tuple[int, str], asyncio.Semaphore] = {}
_MAX_INFLIGHT_PER_MODEL = int(os.environ.get("HARNESS_MAX_INFLIGHT_PER_MODEL", "2"))

# Per-model default request timeouts (seconds). v-swift normally answers in 2-5s, so a stalled
# gateway call is abandoned and retried sooner. Explicit `timeout=` on chat() overrides this.
_MODEL_DEFAULT_TIMEOUTS: dict[str, float] = {"v-swift": 40.0}
# Do not start (or retry) a call when less than this many seconds remain before `deadline`.
_MIN_CALL_SEC = 8.0


class LLMDeadlineExceeded(Exception):
    """Raised when no time is left before the caller's deadline to start or retry a call."""

def _get_semaphore(model_name: str) -> asyncio.Semaphore:
    loop_id = id(asyncio.get_running_loop())
    key = (loop_id, model_name)
    sem = _MODEL_SEMAPHORES.get(key)
    if sem is None:
        sem = asyncio.Semaphore(max(1, _MAX_INFLIGHT_PER_MODEL))
        _MODEL_SEMAPHORES[key] = sem
    return sem


@dataclass
class LLMResult:
    response_id: str
    model: str
    content: str | None
    reasoning_content: str | None
    tool_calls: list[dict[str, Any]]
    finish_reason: str | None
    prompt_tokens: int
    completion_tokens: int
    cached_tokens: int
    raw_assistant_message: dict[str, Any]


def resolve_models(default_model_id: str | None = None) -> dict[str, str]:
    """Return mapping like {'v-swift': 'vnptai-hackathon-2026/v-swift', ...}."""
    raw = os.environ.get("VNPTAI_MODELS", "")
    names = [m.strip() for m in raw.split(",") if m.strip()]
    if not names and default_model_id:
        names = [default_model_id]
    models: dict[str, str] = {}
    for full_name in names:
        short = full_name.split("/")[-1]
        models[short] = full_name
    return models


class GatewayLLM:
    """Async wrapper around VNPT AI Chat Completions gateway."""

    def __init__(
        self,
        *,
        base_url: str,
        api_key: str,
        models: dict[str, str],
        timeout: float = 65.0,
        max_retries_internal: int = 4,
    ) -> None:
        self.models = models
        self.timeout = timeout
        self.max_retries_internal = max_retries_internal
        # Retry/error counters for observability (never contains secrets).
        self.stats: dict[str, int] = {"calls": 0, "retries": 0, "rate_limit": 0, "server_error": 0, "timeout": 0, "connection": 0}
        # We manage retries explicitly with jitter outside the semaphore, so disable SDK retries.
        self._client = AsyncOpenAI(
            base_url=base_url,
            api_key=api_key,
            timeout=timeout,
            max_retries=0,
        )

    def model_name(self, alias: str) -> str:
        """Resolve short alias ('v-swift', 'v-flash', 'v-pro') or full model ID."""
        if alias in self.models:
            return self.models[alias]
        if alias in self.models.values():
            return alias
        # Fallback to first configured model
        return next(iter(self.models.values()))

    async def close(self) -> None:
        await self._client.close()

    async def chat(
        self,
        *,
        model: str,
        messages: list[dict[str, Any]],
        tools: list[dict[str, Any]] | None = None,
        tool_choice: str | dict[str, Any] | None = None,
        max_tokens: int = 4096,
        temperature: float = 0.2,
        enable_thinking: bool = False,
        reasoning_effort: str | None = None,
        parallel_tool_calls: bool = True,
        timeout: float | None = None,
        deadline: float | None = None,
    ) -> LLMResult:
        """`deadline` is an absolute `time.monotonic()` value: each attempt's timeout is capped to
        the time left, and no attempt/retry starts when less than `_MIN_CALL_SEC` remain
        (raises `LLMDeadlineExceeded`)."""
        full_model = self.model_name(model)
        short = full_model.split("/")[-1]
        base_timeout = float(timeout) if timeout is not None else _MODEL_DEFAULT_TIMEOUTS.get(short, self.timeout)

        kwargs: dict[str, Any] = {
            "model": full_model,
            "messages": messages,
            "max_tokens": max_tokens,
            "temperature": temperature,
            "stream": False,
        }
        if tools:
            kwargs["tools"] = tools
            if tool_choice is not None:
                kwargs["tool_choice"] = tool_choice
            kwargs["parallel_tool_calls"] = parallel_tool_calls

        # Model-specific reasoning flags per VNPT AI API Integration v1.0 spec
        if short == "v-pro":
            if reasoning_effort in ("low", "medium", "xhigh"):
                kwargs["reasoning_effort"] = reasoning_effort
                kwargs["max_tokens"] = max(max_tokens, 14336)
        elif short in ("v-flash", "v-swift"):
            if enable_thinking:
                kwargs["extra_body"] = {"chat_template_kwargs": {"enable_thinking": True}}
                kwargs["max_tokens"] = max(max_tokens, 12288)

        sem = _get_semaphore(full_model)
        last_err: Exception | None = None

        for attempt in range(self.max_retries_internal + 1):
            call_timeout = base_timeout
            if deadline is not None:
                remaining = deadline - time.monotonic()
                if remaining < _MIN_CALL_SEC:
                    raise LLMDeadlineExceeded(
                        f"only {remaining:.1f}s left before deadline (attempt {attempt + 1})"
                    ) from last_err
                call_timeout = min(call_timeout, remaining)
            kwargs["timeout"] = call_timeout
            self.stats["calls"] += 1
            try:
                # wait_for also bounds the time spent queued on the per-model semaphore.
                resp = await asyncio.wait_for(self._create(sem, kwargs), timeout=call_timeout + 2.0)
                return self._parse_response(resp, full_model)
            except BadRequestError:
                # Context length or schema error — caller must handle (compact/fix), do not blind-retry.
                raise
            except (RateLimitError, APIConnectionError, APITimeoutError, InternalServerError, asyncio.TimeoutError) as exc:
                last_err = exc
                if isinstance(exc, RateLimitError):
                    self.stats["rate_limit"] += 1
                elif isinstance(exc, InternalServerError):
                    self.stats["server_error"] += 1
                elif isinstance(exc, (APITimeoutError, asyncio.TimeoutError)):
                    self.stats["timeout"] += 1
                else:
                    self.stats["connection"] += 1
                if isinstance(exc, asyncio.TimeoutError):
                    # Normalise to the SDK's timeout type so callers/Harbor see one exception family.
                    exc = APITimeoutError(request=httpx.Request("POST", str(self._client.base_url)))
                    last_err = exc
                if attempt >= self.max_retries_internal:
                    # Let gateway exception bubble up so Harbor's --retry-include can handle it if needed.
                    raise exc
                base_delay = 3.0 * (2**attempt) if isinstance(exc, RateLimitError) else 2.0 * (2**attempt)
                delay = min(15.0, base_delay + random.uniform(0.5, 2.5))
                if deadline is not None and deadline - time.monotonic() - delay < _MIN_CALL_SEC:
                    raise LLMDeadlineExceeded(
                        f"no time left to retry after {type(exc).__name__}"
                    ) from exc
                self.stats["retries"] += 1
                await asyncio.sleep(delay)

        assert last_err is not None
        raise last_err

    async def _create(self, sem: asyncio.Semaphore, kwargs: dict[str, Any]) -> Any:
        async with sem:
            return await self._client.chat.completions.create(**kwargs)

    @staticmethod
    def _parse_response(resp: Any, full_model: str) -> LLMResult:
        choice = resp.choices[0]
        msg = choice.message
        content = msg.content
        reasoning_content = getattr(msg, "reasoning_content", None)

        parsed_calls: list[dict[str, Any]] = []
        raw_calls: list[dict[str, Any]] = []
        if msg.tool_calls:
            for tc in msg.tool_calls:
                raw_args_str = tc.function.arguments or "{}"
                # Ensure history never stores malformed JSON arguments (e.g. truncated by max_tokens)
                # which can cause HTTP 400 on subsequent gateway turns.
                try:
                    json.loads(raw_args_str)
                    safe_history_args = raw_args_str
                except Exception:
                    safe_history_args = json.dumps(
                        {"_invalid_json_truncated": raw_args_str[:200]}, ensure_ascii=False
                    )
                raw_call = {
                    "id": tc.id,
                    "type": "function",
                    "function": {
                        "name": tc.function.name,
                        "arguments": safe_history_args,
                    },
                }
                raw_calls.append(raw_call)
                parsed_calls.append(
                    {
                        "id": tc.id,
                        "name": tc.function.name,
                        "arguments_raw": raw_args_str,
                    }
                )

        assistant_msg: dict[str, Any] = {"role": "assistant"}
        if content is not None:
            assistant_msg["content"] = content
        elif not raw_calls:
            assistant_msg["content"] = ""
        if raw_calls:
            assistant_msg["tool_calls"] = raw_calls

        usage = resp.usage
        prompt_tokens = int(getattr(usage, "prompt_tokens", 0) or 0)
        completion_tokens = int(getattr(usage, "completion_tokens", 0) or 0)
        cached_tokens = 0
        details = getattr(usage, "prompt_tokens_details", None)
        if details is not None:
            cached_tokens = int(getattr(details, "cached_tokens", 0) or 0)

        return LLMResult(
            response_id=str(getattr(resp, "id", "") or ""),
            model=str(getattr(resp, "model", full_model) or full_model),
            content=content,
            reasoning_content=reasoning_content,
            tool_calls=parsed_calls,
            finish_reason=choice.finish_reason,
            prompt_tokens=prompt_tokens,
            completion_tokens=completion_tokens,
            cached_tokens=cached_tokens,
            raw_assistant_message=assistant_msg,
        )
