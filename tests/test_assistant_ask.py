"""Step 2: the prompt and the Claude call, with a fake client (never the network)."""
import json

import pytest

from riskkit.assistant import ask as A
from riskkit.assistant.facts import Fact
from tests.assistant_fakes import FakeClient, reply

FACTS = [Fact("F1", "Annualised volatility", 0.14234, "14.2%", "pct", "annual_volatility"),
         Fact("F2", "Beta versus SPY", 0.6434, "0.64", "ratio", "beta")]


def test_request_shape_and_parsing():
    c = FakeClient([reply("Volatility is 14.2% [F1].", ["F1"], short="14.2% [F1]")])
    out = A.ask("How volatile is it?", FACTS, c)
    kw = c.calls[0]
    assert kw["model"] == "claude-haiku-5-5"
    assert "temperature" not in kw                     # rejected by Haiku/Sonnet 5.5
    assert kw["output_config"]["format"]["schema"] == A.SCHEMA
    assert kw["system"] == A.SYSTEM
    user = kw["messages"][0]["content"]
    assert "F1: Annualised volatility = 14.2%" in user and user.endswith("QUESTION: How volatile is it?")
    assert out["answer"] == "Volatility is 14.2% [F1]." and out["cited_facts"] == ["F1"]
    assert out["error"] is None and out["usage"] == {"input_tokens": 1000, "output_tokens": 100}


def test_reads_the_text_block_not_the_thinking_block():
    out = A.ask("q?", FACTS, FakeClient([reply("ok")]))
    assert out["answer"] == "ok"


@pytest.mark.parametrize("bad", ["not json", "[1, 2]", json.dumps({"answer": 3}), ""])
def test_unusable_reply_is_a_failed_answer_not_a_crash(bad):
    out = A.ask("q?", FACTS, FakeClient([bad]))
    assert out["error"].startswith("invalid JSON") and out["answer"] == ""


@pytest.mark.parametrize("stop", ["refusal", "max_tokens"])
def test_refusal_and_truncation_stop_reasons(stop):
    out = A.ask("q?", FACTS, FakeClient([reply("x")], stop_reason=stop))
    assert out["error"] == f"stop_reason={stop}"


def test_plain_variant_sends_raw_json_without_ids():
    c = FakeClient([reply("Vol is 14.2%.")])
    A.ask_plain("q?", {"annual_volatility": 0.14234}, c)
    user = c.calls[0]["messages"][0]["content"]
    assert '"annual_volatility": 0.14234' in user and "F1" not in user
    assert c.calls[0]["system"] == A.SYSTEM_PLAIN


def test_checked_passes_first_time_without_retry():
    c = FakeClient([reply("Volatility is 14.2% [F1].", ["F1"])])
    out = A.ask_checked("q?", FACTS, c)
    assert len(c.calls) == 1 and out["attempts"] == 1
    assert not out["flagged"] and out["warning"] is None and out["check"]["ok"]


def test_checked_retries_once_with_feedback_and_recovers():
    c = FakeClient([reply("Volatility is 15.0% [F1].", ["F1"]), reply("Volatility is 14.2% [F1].", ["F1"])])
    out = A.ask_checked("q?", FACTS, c)
    assert len(c.calls) == 2 and out["attempts"] == 2
    second = c.calls[1]["messages"][0]["content"]
    assert "rejected by an automatic number check" in second and "15.0%" in second
    assert not out["flagged"] and out["first_attempt"]["check"]["ok"] is False
    assert out["usage"] == {"input_tokens": 2000, "output_tokens": 200}


def test_checked_flags_when_retry_also_fails():
    c = FakeClient([reply("Volatility is 15.0% [F1].", ["F1"])])
    out = A.ask_checked("q?", FACTS, c)
    assert out["flagged"] and "15.0%" in out["warning"]


def test_checked_without_retry():
    c = FakeClient([reply("Volatility is 15.0% [F1].", ["F1"])])
    out = A.ask_checked("q?", FACTS, c, retry=False)
    assert len(c.calls) == 1 and out["flagged"]


def test_refusal_passes_the_check():
    out = A.ask_checked("What's the 99% VaR?", FACTS,
                        FakeClient([reply("The facts do not include a 99% VaR.", [], refused=True)]))
    assert out["refused"] and not out["flagged"]


def test_model_and_effort_are_passed_through():
    c = FakeClient([reply("ok")])
    A.ask("q?", FACTS, c, model="claude-sonnet-5-5", effort="medium")
    assert c.calls[0]["model"] == "claude-sonnet-5-5"
    assert c.calls[0]["output_config"]["effort"] == "medium"
