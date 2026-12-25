"""OpenAI option, with a fake openai client (no network, no key), and key redaction."""
import json
from types import SimpleNamespace

import pytest

from riskkit.assistant import ask as A
from riskkit.assistant.backends import OpenAIClient, OpenAIUnavailable, is_openai, make_client, provider_of, redact
from riskkit.assistant.facts import Fact

FACTS = [Fact("F1", "Annualised volatility", 0.14234, "14.2%", "pct", "annual_volatility")]
GOOD = json.dumps({"answer": "Volatility is 14.2% [F1].", "short_answer": "14.2%", "cited_facts": ["F1"],
                   "refused": False})


class AuthenticationError(Exception):
    pass


class FakeOpenAI:
    def __init__(self, resp=None, exc=None):
        self.calls, self.resp, self.exc = [], resp, exc
        self.responses = SimpleNamespace(create=self._create)

    def _create(self, **kw):
        self.calls.append(kw)
        if self.exc:
            raise self.exc
        return self.resp


def resp(text=GOOD, status="completed", reason=None, refusal=False):
    content = [SimpleNamespace(type="refusal", refusal="no")] if refusal else [SimpleNamespace(type="output_text")]
    return SimpleNamespace(output_text=text, status=status, incomplete_details=SimpleNamespace(reason=reason),
                           output=[SimpleNamespace(type="message", content=content)],
                           usage=SimpleNamespace(input_tokens=700, output_tokens=60))


def test_request_shape_and_checked_answer():
    fake = FakeOpenAI(resp())
    out = A.ask_checked("How volatile?", FACTS, OpenAIClient(client=fake), model="openai:gpt-6.3-astra")
    kw = fake.calls[0]
    assert kw["model"] == "gpt-6.3-astra" and kw["instructions"] == A.SYSTEM and kw["store"] is False
    assert kw["text"]["format"] == {"type": "json_schema", "name": "answer", "schema": A.SCHEMA, "strict": True}
    assert "temperature" not in kw
    assert out["check"]["ok"] and out["usage"] == {"input_tokens": 700, "output_tokens": 60}


@pytest.mark.parametrize("r, stop", [(resp("", "incomplete", "max_output_tokens"), "max_tokens"),
                                     (resp("", "incomplete", "content_filter"), "refusal"),
                                     (resp("", refusal=True), "refusal")])
def test_cut_off_or_refused_is_a_failed_answer(r, stop):
    out = A.ask("q?", FACTS, OpenAIClient(client=FakeOpenAI(r)), model="openai:gpt-6.3-astra")
    assert out["error"] == f"stop_reason={stop}"


def test_rejected_key():
    with pytest.raises(OpenAIUnavailable, match="rejected the API key"):
        A.ask("q?", FACTS, OpenAIClient(client=FakeOpenAI(exc=AuthenticationError("bad sk-abc123456789"))),
              model="openai:x")


def test_provider_routing(monkeypatch):
    assert provider_of("openai:gpt-6.3-astra") == "openai" and is_openai("openai:x")
    assert provider_of("gemini-3.8-flash") == "gemini"
    assert provider_of("ollama:llama3.1:8b") == "ollama"
    assert provider_of("claude-haiku-5-5") == "anthropic"
    monkeypatch.delenv("OPENAI_API_KEY", raising=False)
    with pytest.raises(OpenAIUnavailable, match="OPENAI_API_KEY"):
        make_client("openai:gpt-6.3-astra")
    assert isinstance(make_client("openai:gpt-6.3-astra", api_key="sk-test"), OpenAIClient)


def test_visitor_key_goes_to_the_sdk(monkeypatch):
    pytest.importorskip("anthropic")
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    c = make_client("claude-haiku-5-5", api_key="sk-ant-visitor")
    assert c.api_key == "sk-ant-visitor"


def test_redact_hides_keys():
    assert redact("Incorrect API key provided: sk-proj-abcdef123456") == "Incorrect API key provided: [key hidden]"
    assert "AIza" not in redact("key AIzaSyABCDEFGHIJ is bad")
    assert redact("boom mysecret!", "mysecret") == "boom [key hidden]!"
