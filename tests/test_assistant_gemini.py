"""Gemini option, with a fake google-genai client (no network, no key)."""
import json
from types import SimpleNamespace

import pytest

from riskkit.assistant import ask as A
from riskkit.assistant.backends import GeminiClient, GeminiUnavailable, is_gemini, make_client
from riskkit.assistant.facts import Fact

FACTS = [Fact("F1", "Annualised volatility", 0.14234, "14.2%", "pct", "annual_volatility")]
GOOD = json.dumps({"answer": "Volatility is 14.2% [F1].", "short_answer": "14.2%", "cited_facts": ["F1"],
                   "refused": False})


class APIError(Exception):
    def __init__(self, code, msg="err"):
        super().__init__(msg)
        self.code = code


class FakeGenai:
    def __init__(self, replies):
        self.replies, self.calls = list(replies), []
        self.models = SimpleNamespace(generate_content=self._gen)

    def _gen(self, *, model, contents, config):
        self.calls.append({"model": model, "contents": contents, "config": config})
        r = self.replies.pop(0) if len(self.replies) > 1 else self.replies[0]
        if isinstance(r, Exception):
            raise r
        text, finish = r
        return SimpleNamespace(text=text, candidates=[SimpleNamespace(finish_reason=finish)],
                               usage_metadata=SimpleNamespace(prompt_token_count=900, candidates_token_count=50,
                                                              thoughts_token_count=30))


def client(replies, **kw):
    return GeminiClient(client=FakeGenai(replies), sleep=lambda s: None, **kw)


def test_request_shape_and_checked_answer():
    c = client([(GOOD, "FinishReason.STOP")])
    out = A.ask_checked("How volatile?", FACTS, c, model="gemini-3.8-flash")
    call = c._client.calls[0]
    assert call["model"] == "gemini-3.8-flash"
    cfg = call["config"]
    assert cfg["system_instruction"] == A.SYSTEM and cfg["temperature"] == 0
    assert cfg["response_mime_type"] == "application/json" and cfg["response_json_schema"] == A.SCHEMA
    assert "F1: Annualised volatility = 14.2%" in call["contents"][0]["parts"][0]["text"]
    assert out["check"]["ok"] and out["usage"] == {"input_tokens": 900, "output_tokens": 80}


@pytest.mark.parametrize("finish, stop", [("MAX_TOKENS", "max_tokens"), ("SAFETY", "refusal"),
                                          ("FinishReason.PROHIBITED_CONTENT", "refusal")])
def test_cut_off_or_blocked_is_a_failed_answer(finish, stop):
    out = A.ask("q?", FACTS, client([("", finish)]), model="gemini-3.8-flash")
    assert out["error"] == f"stop_reason={stop}"


def test_rate_limit_is_retried_then_succeeds():
    waits = []
    c = GeminiClient(client=FakeGenai([APIError(429), (GOOD, "STOP")]), sleep=waits.append, wait_seconds=7)
    out = A.ask("q?", FACTS, c, model="gemini-3.8-flash")
    assert out["error"] is None and waits == [7]


def test_quota_used_up_raises_a_clear_error():
    with pytest.raises(GeminiUnavailable, match="quota is used up"):
        A.ask("q?", FACTS, client([APIError(429)], retries=2), model="gemini-3.8-flash")


def test_bad_key():
    with pytest.raises(GeminiUnavailable, match="GEMINI_API_KEY"):
        A.ask("q?", FACTS, client([APIError(403)]), model="gemini-3.8-flash")


def test_missing_key_is_reported_before_any_call(monkeypatch):
    pytest.importorskip("google.genai")
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    assert is_gemini("gemini-3.8-flash") and not is_gemini("claude-haiku-5-5")
    with pytest.raises(GeminiUnavailable, match="aistudio.google.com/apikey"):
        make_client("gemini-3.8-flash")


def test_eval_saves_partial_results_when_quota_runs_out(monkeypatch, tmp_path, capsys):
    from evals import run_eval
    fake = client([(GOOD, "STOP")])
    calls = {"n": 0}
    real = fake._client._gen

    def gen(**kw):
        calls["n"] += 1
        if calls["n"] > 3:
            raise APIError(429)
        return real(**kw)
    fake._client.models.generate_content = gen
    fake.retries = 0
    monkeypatch.setattr(run_eval, "make_client", lambda m: fake)
    out = tmp_path / "run"
    code = run_eval.main(["--models", "gemini-3.8-flash", "--variants", "B", "--repeats", "1",
                          "--limit", "10", "--out", str(out)])
    assert code == 2
    printed = capsys.readouterr().out
    assert "Stopped early" in printed and "INCOMPLETE" in printed
    m = json.loads((out / "metrics.json").read_text())
    assert m["results"]["B"]["answers"] == 3 and m["results"]["B"]["cost_usd"] == 0
    assert "quota" in m["meta"]["incomplete"]


def test_interactive_gemini_fails_fast_on_429():
    waits = []
    c = GeminiClient(client=FakeGenai([APIError(429)]), sleep=waits.append, retries=0)
    with pytest.raises(GeminiUnavailable, match="wait a minute"):
        A.ask("q?", FACTS, c, model="gemini-3.5-flash-lite")
    assert waits == []


def test_unknown_model_and_timeout_messages():
    with pytest.raises(GeminiUnavailable, match="no model called"):
        A.ask("q?", FACTS, client([APIError(404)]), model="gemini-nope")

    class ReadTimeout(Exception):
        pass
    with pytest.raises(GeminiUnavailable, match="didn't answer in time"):
        A.ask("q?", FACTS, client([ReadTimeout("timed out")]), model="gemini-3.5-flash-lite")


def test_interactive_clients_use_short_timeouts_and_no_hidden_retries(monkeypatch):
    genai = pytest.importorskip("google.genai")
    seen = {}

    class Spy:
        def __init__(self, **kw):
            seen.update(kw)
    monkeypatch.setattr(genai, "Client", Spy)
    make_client("gemini-3.5-flash-lite", api_key="k", interactive=True)
    assert seen["http_options"].timeout == 40_000 and seen["http_options"].retry_options.attempts == 1
    anthropic = pytest.importorskip("anthropic")
    a = make_client("claude-haiku-5-5", api_key="k", interactive=True)
    assert isinstance(a, anthropic.Anthropic) and a.timeout == 40 and a.max_retries == 0
    o = make_client("openai:gpt-6.3-astra", api_key="k", interactive=True)
    assert o._client.timeout == 40 and o._client.max_retries == 0
    assert make_client("claude-haiku-5-5", api_key="k").max_retries == 2      # the eval stays patient
