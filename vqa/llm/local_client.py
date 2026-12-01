"""A self-hosted model behind an OpenAI-compatible endpoint, with LLMClient's interface
(System B, docs/plans/committee-review-3.md, part 3).

The endpoint is llama.cpp's `llama-server` or Ollama: both serve POST
/v1/chat/completions and GET /v1/models. `LocalLLMClient.json_reply` takes the same
arguments as `LLMClient.json_reply` and returns the same `CallResult`, and raises the same
errors (LLMRefusal, LLMTruncated, LLMBadJSON), so the parser (`ClaudeParser`), the writer
(`AnswerWriter`) and the vision calls (`perceive`, `read_boards`) take it unchanged through
their `llm=` / `client=` argument.

**Model ids.** A local model is named `local:<id>` (e.g. `local:qwen3.5-9b-q4_k_m`). The
`local:` prefix is part of `.model`, and `.model` is what the callers put into cache keys
(the scene cache keys on it), so a local output and a Claude output can never share a cache
record. `<id>` is sent as the request's `model` and must be one the server lists under
/v1/models (llama-server: its `--alias`); the client checks this once, before its first
call, so a cache record is never written under the wrong model id. Plain `local` takes
the id from the environment (below).

**Configuration** (`client_for`), by environment:

    VQA_LOCAL_BASE_URL          the server, e.g. http://127.0.0.1:18080/v1 (the default)
    VQA_LOCAL_MODEL             the id for a plain `local`
    VQA_LOCAL_<ROLE>_BASE_URL   per role (PARSER, WRITER, VISION), overriding the two above
    VQA_LOCAL_<ROLE>_MODEL
    VQA_LOCAL_API_KEY           sent as a bearer token (default "local")
    VQA_LOCAL_TIMEOUT           seconds per request (default 180)

The profile chooses which stages are local, by their model setting: `client_for(model,
role=...)` returns a LocalLLMClient for `local` / `local:<id>`, else the Claude LLMClient.

**Structured output.** A call's `output_schema`, else the schema registered for its
`purpose` (`schemas=`, e.g. {"parse": wire.json_schema()}), is sent as `response_format`
json_schema, which llama.cpp compiles into a grammar and Ollama passes to its format
option. With neither, `{"type": "json_object"}` is sent. The reply is still parsed and
checked by `parse_json_reply` and by the callers' own validators, whose retries (one,
with the validator's errors) work as they do with Claude.

**No spend guard, still logged.** A local call costs no API money: the guard is accepted
for the interface and never charged, and `cost_usd` is 0. Every call is logged to the same
usage log (logs/api_calls.jsonl) with `backend: "local"`, the model id, the server's own
model name, the latency and the token counts the server reports. GPU rental is the cost,
counted outside the code.

**Errors.** An HTTP error, a refused or dropped connection or a timeout raises
`LocalCallError` (an LLMError, so the parser and writer treat it like any failed call). A
refused or dropped connection and HTTP 502/503 (llama-server answers 503 while it loads the model) are retried
`retries` times with backoff; a timeout is not retried.

Qwen's thinking mode is turned off per request (`chat_template_kwargs.enable_thinking`),
and a `<think>...</think>` block left in the reply is dropped before parsing.
"""

from __future__ import annotations

import http.client
import json
import os
import re
import socket
import time
import urllib.error
import urllib.request
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable

from vqa.llm.client import (CallResult, LLMBadJSON, LLMClient, LLMError, LLMRefusal, LLMTruncated,
                            _notify, parse_json_reply)
from vqa.llm.spend import SpendGuard, log_call

LOCAL_PREFIX = "local:"
DEFAULT_BASE_URL = "http://127.0.0.1:18080/v1"
DEFAULT_TIMEOUT = 180.0
ROLES = ("parser", "writer", "vision")


class LocalCallError(LLMError):
    """The local server could not be reached, failed, or timed out."""

    def __init__(self, msg: str, *, timeout: bool = False, http_status: int | None = None):
        super().__init__(msg)
        self.timeout = timeout
        self.http_status = http_status


def is_local(model: str | None) -> bool:
    return bool(model) and (model == "local" or model.startswith(LOCAL_PREFIX))


def _env(role: str | None, name: str) -> str | None:
    if role:
        v = os.environ.get(f"VQA_LOCAL_{role.upper()}_{name}")
        if v:
            return v
    return os.environ.get(f"VQA_LOCAL_{name}") or None


def resolve_model(model: str, role: str | None = None) -> str:
    """`local:<id>` as it is; plain `local` with the id from VQA_LOCAL_[<ROLE>_]MODEL."""
    if model.startswith(LOCAL_PREFIX):
        if not model[len(LOCAL_PREFIX):].strip():
            raise ValueError("a local model needs an id: local:<id>")
        return model
    if model != "local":
        raise ValueError(f"not a local model: {model!r}")
    mid = _env(role, "MODEL")
    if not mid:
        raise ValueError("model 'local' needs VQA_LOCAL_MODEL"
                         + (f" or VQA_LOCAL_{role.upper()}_MODEL" if role else ""))
    return LOCAL_PREFIX + mid


_THINK = re.compile(r"\A\s*<think>.*?</think>\s*", re.S)


def to_openai_content(content: str | list[dict[str, Any]]) -> str | list[dict[str, Any]]:
    """Anthropic content blocks as OpenAI chat parts: text stays text, a base64 image
    becomes an image_url data URI."""
    if isinstance(content, str):
        return content
    parts: list[dict[str, Any]] = []
    for b in content:
        if b.get("type") == "text":
            parts.append({"type": "text", "text": b["text"]})
        elif b.get("type") == "image":
            src = b.get("source") or {}
            if src.get("type") != "base64":
                raise TypeError(f"only base64 images can be sent to a local model, not {src.get('type')!r}")
            parts.append({"type": "image_url",
                          "image_url": {"url": f"data:{src['media_type']};base64,{src['data']}"}})
        else:
            raise TypeError(f"unsupported content block: {b!r:.80}")
    return parts


@dataclass
class LocalLLMClient:
    """One local model on one OpenAI-compatible server. `model` is `local:<id>`."""

    model: str
    base_url: str = DEFAULT_BASE_URL
    guard: SpendGuard | None = None                 # accepted for the interface; never charged
    api_key: str = "local"
    timeout: float = DEFAULT_TIMEOUT
    schemas: dict[str, dict[str, Any]] = field(default_factory=dict)   # purpose -> JSON schema
    temperature: float = 0.0
    retries: int = 4                                # refused / dropped connection, HTTP 502/503 (an SSH
                                                    # tunnel can drop several in a row: 2+4+8+16 s)
    backoff: float = 2.0                            # seconds, doubled per retry
    check_model: bool = True                        # the server must list the id (once)
    run_id: str = field(default_factory=lambda: uuid.uuid4().hex[:12])
    last_usage: dict[str, int] | None = field(default=None, init=False)
    _checked: bool = field(default=False, init=False, repr=False)

    def __post_init__(self) -> None:
        self.model = resolve_model(self.model)
        self.base_url = self.base_url.rstrip("/")

    @property
    def model_id(self) -> str:
        """The id sent to the server (the model without the `local:` prefix)."""
        return self.model[len(LOCAL_PREFIX):]

    # ------------------------------------------------------------------ http
    def _request(self, method: str, path: str, body: dict[str, Any] | None = None) -> dict[str, Any]:
        data = None if body is None else json.dumps(body, ensure_ascii=False).encode("utf-8")
        headers = {"Authorization": f"Bearer {self.api_key}"}
        if data is not None:
            headers["Content-Type"] = "application/json"
        delay = self.backoff
        for attempt in range(self.retries + 1):
            req = urllib.request.Request(self.base_url + path, data=data, headers=headers, method=method)
            try:
                with urllib.request.urlopen(req, timeout=self.timeout) as resp:
                    return json.loads(resp.read().decode("utf-8"))
            except urllib.error.HTTPError as e:
                detail = e.read().decode("utf-8", "replace")[:300]
                if e.code in (502, 503) and attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LocalCallError(f"local server {path}: HTTP {e.code} {detail}", http_status=e.code) from e
            except (TimeoutError, socket.timeout) as e:
                raise LocalCallError(f"local server {path}: no reply within {self.timeout:g} s",
                                     timeout=True) from e
            except (urllib.error.URLError, http.client.HTTPException, ConnectionError) as e:
                if isinstance(getattr(e, "reason", None), (TimeoutError, socket.timeout)):
                    raise LocalCallError(f"local server {path}: no reply within {self.timeout:g} s",
                                         timeout=True) from e
                if attempt < self.retries:
                    time.sleep(delay)
                    delay *= 2
                    continue
                raise LocalCallError(f"local server {path}: {getattr(e, 'reason', None) or e!r}") from e
            except json.JSONDecodeError as e:
                raise LocalCallError(f"local server {path}: the response is not JSON") from e
        raise LocalCallError(f"local server {path}: retries exhausted")   # not reached

    def served_models(self) -> list[str]:
        body = self._request("GET", "/models")
        return [m.get("id") for m in body.get("data") or [] if isinstance(m, dict)]

    def ensure_model(self) -> None:
        """Before the first call: the server must serve this model id, so outputs are never
        recorded (and cached) under the wrong model."""
        if self._checked or not self.check_model:
            return
        served = self.served_models()
        if self.model_id not in served:
            raise LocalCallError(f"the server at {self.base_url} serves {served}, not {self.model_id!r} "
                                 f"(start llama-server with --alias {self.model_id})")
        self._checked = True

    # ------------------------------------------------------------------ the call
    def _log(self, purpose: str, status: str, **rec: Any) -> None:
        log_call({"run_id": self.run_id, "purpose": purpose, "model": self.model, "backend": "local",
                  "base_url": self.base_url, "batch": False, "status": status, "cost_usd": 0.0, **rec})

    def response_format(self, purpose: str, output_schema: dict[str, Any] | None) -> dict[str, Any]:
        schema = output_schema if output_schema is not None else self.schemas.get(purpose)
        if schema is None:
            return {"type": "json_object"}
        return {"type": "json_schema", "json_schema": {"name": re.sub(r"\W", "_", purpose or "reply"),
                                                       "schema": schema}}

    def json_reply(self, *, system: str, user: str | list[dict[str, Any]], max_tokens: int = 4096,
                   effort: str | None = None, purpose: str = "",
                   extra_messages: list[dict] | None = None,
                   output_schema: dict[str, Any] | None = None,
                   on_text: Callable[[str], None] | None = None) -> CallResult:
        """LLMClient.json_reply on the local server. `effort` is Claude-only and ignored
        (it is still logged). `on_text` gets the whole reply once (no streaming)."""
        LLMClient.check_user_content(user)
        images = 0 if isinstance(user, str) else sum(b["type"] == "image" for b in user)
        messages = [{"role": "system", "content": system},
                    {"role": "user", "content": to_openai_content(user)}]
        for m in extra_messages or []:
            messages.append({"role": m["role"], "content": to_openai_content(m["content"])})
        body = {"model": self.model_id, "messages": messages, "max_tokens": max_tokens,
                "temperature": self.temperature, "stream": False,
                "response_format": self.response_format(purpose, output_schema),
                "chat_template_kwargs": {"enable_thinking": False}}
        t0 = time.monotonic()
        try:
            self.ensure_model()
            resp = self._request("POST", "/chat/completions", body)
        except LocalCallError as e:
            self.last_usage = None
            self._log(purpose, "timeout" if e.timeout else "http_error", effort=effort,
                      latency_s=round(time.monotonic() - t0, 3), http_status=e.http_status, error=str(e)[:500])
            raise
        latency = round(time.monotonic() - t0, 3)
        u = resp.get("usage") or {}
        usage = {"input_tokens": int(u.get("prompt_tokens") or 0),
                 "output_tokens": int(u.get("completion_tokens") or 0),
                 "cache_read_tokens": 0, "cache_write_tokens": 0}
        self.last_usage = usage
        choice = (resp.get("choices") or [{}])[0]
        text = ((choice.get("message") or {}).get("content") or "")
        text = _THINK.sub("", text)
        if on_text is not None:
            _notify(on_text, text)
        finish = choice.get("finish_reason")
        status, err, data = "ok", None, None
        if finish == "length":
            status, err = "max_tokens", LLMTruncated(
                f"the reply was cut off at max_tokens={max_tokens}; raise max_tokens")
        elif finish == "content_filter":
            status, err = "refusal", LLMRefusal("model declined (content_filter)")
        else:
            try:
                data = parse_json_reply(text)
            except LLMBadJSON as e:
                status, err = "bad_json", e
        rid = resp.get("id")
        self._log(purpose, status, effort=effort, request_id=rid, stop_reason=finish,
                  served_model=resp.get("model"), latency_s=latency,
                  **({"images": images} if images else {}), **usage)
        if err is not None:
            err.raw_text = text            # type: ignore[attr-defined]
            err.cost_usd = 0.0             # type: ignore[attr-defined]
            err.usage = usage              # type: ignore[attr-defined]
            raise err
        return CallResult(data=data, cost_usd=0.0, usage=usage, request_id=rid, raw_text=text)


def local_client(model: str, *, role: str | None = None, guard: SpendGuard | None = None,
                 schemas: dict[str, dict[str, Any]] | None = None, **kw: Any) -> LocalLLMClient:
    """A LocalLLMClient configured from the environment (module docstring)."""
    if role is not None and role not in ROLES:
        raise ValueError(f"role must be one of {ROLES}")
    timeout = _env(role, "TIMEOUT")
    return LocalLLMClient(model=resolve_model(model, role),
                          base_url=_env(role, "BASE_URL") or DEFAULT_BASE_URL,
                          api_key=_env(role, "API_KEY") or "local",
                          timeout=float(timeout) if timeout else DEFAULT_TIMEOUT,
                          guard=guard, schemas=dict(schemas or {}), **kw)


def client_for(model: str, *, role: str | None = None, guard: SpendGuard | None = None, sdk: Any = None,
               schemas: dict[str, dict[str, Any]] | None = None) -> LLMClient | LocalLLMClient:
    """The client a profile's model setting names: local (`local`, `local:<id>`) or Claude."""
    if is_local(model):
        return local_client(model, role=role, guard=guard, schemas=schemas)
    return LLMClient(model=model, guard=guard or SpendGuard(), sdk=sdk)
