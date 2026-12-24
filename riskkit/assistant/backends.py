"""Which model answers: Claude (default), Google Gemini, OpenAI (ChatGPT's models),
or a free local model through Ollama.

    make_client("claude-haiku-5-5")        -> anthropic.Anthropic()  (ANTHROPIC_API_KEY or `ant auth login`)
    make_client("gemini-3.8-flash")        -> GeminiClient()         (GEMINI_API_KEY; has a free tier)
    make_client("openai:gpt-6.3-astra")    -> OpenAIClient()         (OPENAI_API_KEY)
    make_client("ollama:llama3.1:8b")      -> OllamaClient()         (free, runs on your own computer)

Pass api_key= to use a key someone typed in (the Ask tab's "use your own key"):
it goes straight to that provider's SDK and is not stored here. GeminiClient
and OpenAIClient wrap the providers' official SDKs the same way.

OllamaClient copies the one method the assistant uses, client.messages.create(),
so ask.py, the checker and the eval runner don't change. It calls Ollama's
local HTTP API (http://localhost:11434 by default, or OLLAMA_HOST) with the
same JSON schema, so the reply has the same shape. Standard library only.

Local models differ from Claude in ways that matter for the eval: temperature
can be 0 (Ollama accepts it), "effort" has no meaning and is ignored, and the
cost is your electricity, so the runner reports $0.
"""

from __future__ import annotations

import json
import os
import re
import urllib.error
import urllib.request
from types import SimpleNamespace

PREFIX = "ollama:"


def is_local(model: str) -> bool:
    return model.startswith(PREFIX)


class ProviderUnavailable(RuntimeError):
    """The model can't be used right now: no key, a rejected key, no quota, server down."""


KEY_PATTERN = re.compile(r"(sk-ant-|sk-proj-|sk-|AIza)[\w-]{6,}")


def redact(text: str, key: str | None = None) -> str:
    """Remove an API key (and anything that looks like one) from an error message."""
    if key:
        text = text.replace(key, "[key hidden]")
    return KEY_PATTERN.sub("[key hidden]", text)


class OllamaUnavailable(ProviderUnavailable):
    """Ollama isn't running, or the model hasn't been downloaded."""


class OllamaClient:
    def __init__(self, host: str | None = None, timeout: float = 300.0, num_ctx: int = 8192):
        host = host or os.environ.get("OLLAMA_HOST", "http://localhost:11434")
        self.host = host if host.startswith("http") else f"http://{host}"
        self.timeout = timeout
        self.num_ctx = num_ctx          # fact sheet + raw JSON need more than Ollama's small default
        self.messages = SimpleNamespace(create=self._create)

    def _post(self, path: str, body: dict) -> dict:
        req = urllib.request.Request(self.host.rstrip("/") + path, data=json.dumps(body).encode(),
                                     headers={"content-type": "application/json"})
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                return json.loads(r.read())
        except urllib.error.HTTPError as e:
            detail = e.read().decode(errors="replace")[:300]
            if e.code == 404:
                raise OllamaUnavailable(f"Ollama doesn't have model {body.get('model')!r}. "
                                        f"Run: ollama pull {body.get('model')}") from e
            raise OllamaUnavailable(f"Ollama error {e.code}: {detail}") from e
        except (urllib.error.URLError, ConnectionError, TimeoutError) as e:
            raise OllamaUnavailable(f"Can't reach Ollama at {self.host}. Is the Ollama app running? ({e})") from e

    def _create(self, *, model, max_tokens, system, messages, output_config=None, **_ignored):
        name = model[len(PREFIX):] if is_local(model) else model
        body = {"model": name, "stream": False,
                "messages": [{"role": "system", "content": system}, *messages],
                "options": {"temperature": 0, "num_predict": max_tokens, "num_ctx": self.num_ctx}}
        fmt = (output_config or {}).get("format") or {}
        if fmt.get("type") == "json_schema":
            body["format"] = fmt["schema"]       # Ollama constrains the reply to this schema
        data = self._post("/api/chat", body)
        text = (data.get("message") or {}).get("content", "")
        stop = "max_tokens" if data.get("done_reason") == "length" else "end_turn"
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
            usage=SimpleNamespace(input_tokens=data.get("prompt_eval_count", 0) or 0,
                                  output_tokens=data.get("eval_count", 0) or 0))


# ------------------------------------------------------------------ Gemini

def is_gemini(model: str) -> bool:
    return model.startswith("gemini-")


class GeminiUnavailable(ProviderUnavailable):
    """No key, the package is missing, or the quota (free tier: per day and per minute) is used up."""


# finish reasons that mean the reply was blocked rather than written
_GEMINI_BLOCKED = {"SAFETY", "PROHIBITED_CONTENT", "BLOCKLIST", "SPII", "RECITATION", "IMAGE_SAFETY"}


class GeminiClient:
    """Google Gemini behind the same client.messages.create() call.

    Uses the official google-genai SDK, which reads GEMINI_API_KEY (or
    GOOGLE_API_KEY) from the environment. Same system prompt, same JSON schema
    (response_json_schema), temperature 0. A rate-limit error (429) is retried
    after a pause; if the quota is still used up the call raises
    GeminiUnavailable so the eval can save what it has and stop."""

    def __init__(self, client=None, retries: int = 3, wait_seconds: float = 20.0, sleep=None,
                 api_key: str | None = None, timeout_s: float = 120.0):
        if client is None:
            try:
                from google import genai
            except ImportError as e:
                raise GeminiUnavailable("Gemini needs the google-genai package: "
                                        "pip install -r requirements-api.txt") from e
            if not (api_key or os.environ.get("GEMINI_API_KEY") or os.environ.get("GOOGLE_API_KEY")):
                raise GeminiUnavailable("Set GEMINI_API_KEY first (get a free key at "
                                        "https://aistudio.google.com/apikey).")
            from google.genai import types
            # Our own retry loop handles 429s; the SDK's hidden one (5 attempts, up to 60 s
            # apart) is turned off so a waiting user isn't left with a silent spinner.
            http = types.HttpOptions(timeout=int(timeout_s * 1000),
                                     retry_options=types.HttpRetryOptions(attempts=1))
            client = (genai.Client(api_key=api_key, http_options=http) if api_key
                      else genai.Client(http_options=http))
        self._client = client
        self.retries = retries
        self.wait_seconds = wait_seconds
        import time
        self._sleep = sleep or time.sleep
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, *, model, max_tokens, system, messages, output_config=None, **_ignored):
        config = {"system_instruction": system, "temperature": 0, "max_output_tokens": max_tokens}
        fmt = (output_config or {}).get("format") or {}
        if fmt.get("type") == "json_schema":
            config["response_mime_type"] = "application/json"
            config["response_json_schema"] = fmt["schema"]
        contents = [{"role": "user", "parts": [{"text": m["content"]}]} for m in messages]
        for attempt in range(self.retries + 1):
            try:
                resp = self._client.models.generate_content(model=model, contents=contents, config=config)
                break
            except Exception as e:
                code = getattr(e, "code", None) or getattr(e, "status_code", None)
                if code == 429 and attempt < self.retries:
                    self._sleep(self.wait_seconds * (attempt + 1))
                    continue
                if code == 429:
                    raise GeminiUnavailable("Gemini says the quota is used up (429). The free tier has per-minute "
                                            "and per-day limits: wait a minute and try again. The daily limit "
                                            "resets at midnight Pacific time. See "
                                            "https://aistudio.google.com/rate-limit") from e
                if code == 404:
                    raise GeminiUnavailable(f"Gemini has no model called {model!r} for this key (404). "
                                            "Check the spelling, or pick one from the list.") from e
                if "timeout" in type(e).__name__.lower() or "timed out" in str(e).lower():
                    raise GeminiUnavailable("Gemini didn't answer in time. Please try again.") from e
                if code in (401, 403) or (code == 400 and "API key" in str(e)):
                    raise GeminiUnavailable(f"Gemini rejected the API key ({code}). Check GEMINI_API_KEY.") from e
                raise
        cands = getattr(resp, "candidates", None) or []
        finish = str(getattr(cands[0], "finish_reason", "") or "") if cands else "BLOCKED"
        finish = finish.split(".")[-1]
        stop = ("max_tokens" if finish == "MAX_TOKENS" else
                "refusal" if finish in _GEMINI_BLOCKED or finish == "BLOCKED" else "end_turn")
        try:
            text = resp.text or ""
        except Exception:        # blocked replies have no text
            text = ""
        u = getattr(resp, "usage_metadata", None)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=text)], stop_reason=stop,
            usage=SimpleNamespace(input_tokens=getattr(u, "prompt_token_count", 0) or 0,
                                  output_tokens=(getattr(u, "candidates_token_count", 0) or 0)
                                  + (getattr(u, "thoughts_token_count", 0) or 0)))


# ------------------------------------------------------------------ OpenAI

OPENAI_PREFIX = "openai:"


def is_openai(model: str) -> bool:
    return model.startswith(OPENAI_PREFIX)


class OpenAIUnavailable(ProviderUnavailable):
    """No key, a rejected key, or no quota / credit left."""


class OpenAIClient:
    """OpenAI's models behind the same client.messages.create() call.

    Uses the official openai SDK and the Responses API with a strict JSON
    schema (text.format = json_schema). store=False, so OpenAI doesn't keep the
    conversation for later retrieval. Temperature isn't sent: OpenAI's reasoning
    models reject it."""

    def __init__(self, client=None, api_key: str | None = None, timeout_s: float = 120.0, max_retries: int = 2):
        if client is None:
            try:
                import openai
            except ImportError as e:
                raise OpenAIUnavailable("OpenAI needs the openai package: pip install -r requirements-api.txt") from e
            if not (api_key or os.environ.get("OPENAI_API_KEY")):
                raise OpenAIUnavailable("Set OPENAI_API_KEY first (create one at "
                                        "https://platform.openai.com/api-keys).")
            kw = {"timeout": timeout_s, "max_retries": max_retries}
            client = openai.OpenAI(api_key=api_key, **kw) if api_key else openai.OpenAI(**kw)
        self._client = client
        self.messages = SimpleNamespace(create=self._create)

    def _create(self, *, model, max_tokens, system, messages, output_config=None, **_ignored):
        name = model[len(OPENAI_PREFIX):] if is_openai(model) else model
        kw = {"model": name, "instructions": system, "max_output_tokens": max_tokens, "store": False,
              "input": [{"role": m["role"], "content": m["content"]} for m in messages]}
        fmt = (output_config or {}).get("format") or {}
        if fmt.get("type") == "json_schema":
            kw["text"] = {"format": {"type": "json_schema", "name": "answer", "schema": fmt["schema"],
                                     "strict": True}}
        try:
            resp = self._client.responses.create(**kw)
        except Exception as e:
            kind = type(e).__name__
            if kind == "AuthenticationError":
                raise OpenAIUnavailable("OpenAI rejected the API key.") from e
            if kind == "NotFoundError":
                raise OpenAIUnavailable(f"OpenAI has no model called {name!r} for this key. "
                                        "Check the spelling, or pick one from the list.") from e
            if kind == "APITimeoutError":
                raise OpenAIUnavailable("OpenAI didn't answer in time. Try again.") from e
            if kind in ("RateLimitError", "PermissionDeniedError"):
                raise OpenAIUnavailable(f"OpenAI refused the request ({kind}): "
                                        f"{redact(str(e))[:200]}") from e
            raise
        stop = "end_turn"
        if getattr(resp, "status", None) == "incomplete":
            reason = getattr(getattr(resp, "incomplete_details", None), "reason", "")
            stop = "max_tokens" if reason == "max_output_tokens" else "refusal"
        for item in getattr(resp, "output", None) or []:
            if getattr(item, "type", None) == "message":
                if any(getattr(c, "type", None) == "refusal" for c in getattr(item, "content", None) or []):
                    stop = "refusal"
        u = getattr(resp, "usage", None)
        return SimpleNamespace(
            content=[SimpleNamespace(type="text", text=getattr(resp, "output_text", "") or "")], stop_reason=stop,
            usage=SimpleNamespace(input_tokens=getattr(u, "input_tokens", 0) or 0,
                                  output_tokens=getattr(u, "output_tokens", 0) or 0))


# ------------------------------------------------------------------ choosing

def provider_of(model: str) -> str:
    if is_local(model):
        return "ollama"
    if is_gemini(model):
        return "gemini"
    if is_openai(model):
        return "openai"
    return "anthropic"


def make_client(model: str, api_key: str | None = None, interactive: bool = False):
    """The client for `model`: ollama:<name>, gemini-*, openai:<name>, or a Claude model.

    With api_key, that key is used instead of the environment's. interactive=True
    is for a person waiting on the answer (the Ask tab, POST /ask): short
    timeouts and at most one quick retry, so they get an answer or a clear
    error within about a minute. The eval runner uses the patient defaults."""
    timeout = 40.0 if interactive else 120.0
    p = provider_of(model)
    if p == "ollama":
        return OllamaClient(timeout=120.0 if interactive else 300.0)
    if p == "gemini":
        return GeminiClient(api_key=api_key, timeout_s=timeout, retries=0 if interactive else 3)
    if p == "openai":
        return OpenAIClient(api_key=api_key, timeout_s=timeout, max_retries=0 if interactive else 2)
    import anthropic
    kw = {"timeout": timeout, "max_retries": 0 if interactive else 2}
    return anthropic.Anthropic(api_key=api_key, **kw) if api_key else anthropic.Anthropic(**kw)
