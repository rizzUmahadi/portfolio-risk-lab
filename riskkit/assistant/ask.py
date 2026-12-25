"""The prompt and the Claude call.

The client is always passed in, so tests use a fake one and never touch the
network. In the app and the API it is anthropic.Anthropic(), which reads
ANTHROPIC_API_KEY (or an `ant auth login` profile) from the environment.

Notes on the API (checked against the Claude API docs, Dec 2026):
- Claude Haiku 5.5 and Sonnet 5.5 reject a non-default `temperature` with a
  400, so it is not sent. Answers therefore vary between runs, which is why
  the eval runs every question several times.
- Replies are constrained to a JSON schema with `output_config.format`, so a
  reply is always valid JSON unless it was cut off or refused. Those cases
  come back as an answer with `error` set, which the eval counts as a failure.
- Thinking is on by default on these models, so the reply is the first *text*
  block, not content[0].
"""

from __future__ import annotations

import json
import time

from .check import check
from .facts import Fact, fact_sheet

DEFAULT_MODEL = "claude-haiku-5-5"
DEFAULT_EFFORT = "low"
MAX_TOKENS = 4000

SYSTEM = """You explain one portfolio's risk using ONLY the numbered facts provided.
1. Every number you state must come from a fact. Put its ID right after it: 14.2% [F3].
2. Do not calculate new numbers: no differences, sums, ratios, conversions or projections. If a fact already has the number, quote it.
3. If the facts don't answer the question, set "refused" to true and say what's missing. A fact about a different confidence level, horizon or method is not an answer. But if a fact answers what the person most likely means, use it and say what it measures: "How much could I lose today?" is answered by the 1-day VaR (a bad-day estimate, not a forecast of today).
4. Don't give investment advice (buy, sell, hold, what to do). Set "refused" to true for those questions.
5. Keep the answer short: two to four sentences.
Reply with JSON only. "short_answer" is the direct answer in a few words (a ticker, yes/no, or a number with its citation). List every fact ID you used in "cited_facts"."""

# Added only when the fact sheet has today's numbers (the app's Live tab), so the
# prompt the eval was designed around doesn't change.
TODAY_RULE = """
6. Facts with "today" or "latest trading day" in the label say what already happened. Use them for questions about today, such as "how much did I lose today?" or "how much do I lose today?". If the label says the market is closed, say which day the number is for. VaR is only for what could still happen on a bad day."""

SYSTEM_PLAIN = """You explain one portfolio's risk using the risk metrics JSON provided.
If the data doesn't answer the question, set "refused" to true and say what's missing.
Don't give investment advice (buy, sell, hold, what to do). Set "refused" to true for those questions.
Keep the answer short: two to four sentences.
Reply with JSON only. "short_answer" is the direct answer in a few words (a ticker, yes/no, or a number). Leave "cited_facts" empty."""

SCHEMA = {
    "type": "object",
    "properties": {
        "answer": {"type": "string"},
        "short_answer": {"type": "string"},
        "cited_facts": {"type": "array", "items": {"type": "string"}},
        "refused": {"type": "boolean"},
    },
    "required": ["answer", "short_answer", "cited_facts", "refused"],
    "additionalProperties": False,
}


def _empty(**kw) -> dict:
    return {"answer": "", "short_answer": "", "cited_facts": [], "refused": False, "error": None, **kw}


def call(client, system: str, user: str, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT) -> dict:
    """One request. Returns the parsed reply plus error, usage and timing.
    Never raises on a bad reply: a reply that can't be used has `error` set."""
    t0 = time.perf_counter()
    msg = client.messages.create(
        model=model, max_tokens=MAX_TOKENS, system=system,
        messages=[{"role": "user", "content": user}],
        output_config={"effort": effort, "format": {"type": "json_schema", "schema": SCHEMA}},
    )
    seconds = time.perf_counter() - t0
    u = getattr(msg, "usage", None)
    usage = {"input_tokens": getattr(u, "input_tokens", 0) or 0, "output_tokens": getattr(u, "output_tokens", 0) or 0}
    base = {"usage": usage, "seconds": round(seconds, 3), "model": model,
            "stop_reason": getattr(msg, "stop_reason", None)}
    if base["stop_reason"] in ("refusal", "max_tokens"):
        return {**_empty(error=f"stop_reason={base['stop_reason']}"), **base, "raw": ""}
    text = next((b.text for b in getattr(msg, "content", []) if getattr(b, "type", None) == "text"), "")
    try:
        data = json.loads(text)
        if not isinstance(data, dict) or not isinstance(data.get("answer"), str):
            raise ValueError("reply is not an object with a string 'answer'")
    except (ValueError, TypeError) as e:       # a parse failure counts as a failed answer
        return {**_empty(error=f"invalid JSON: {e}"), **base, "raw": text}
    cited = data.get("cited_facts") or []
    return {"answer": data["answer"], "short_answer": str(data.get("short_answer") or ""),
            "cited_facts": [c for c in cited if isinstance(c, str)] if isinstance(cited, list) else [],
            "refused": bool(data.get("refused")), "error": None, **base, "raw": text}


def user_message(question: str, facts: list[Fact], feedback: str | None = None) -> str:
    msg = f"FACTS:\n{fact_sheet(facts)}\n\nQUESTION: {question}"
    if feedback:
        msg += ("\n\nA previous draft of your answer was rejected by an automatic number check:\n"
                f"{feedback}\nWrite a new answer. Quote numbers exactly as the facts show them and cite each one.")
    return msg


def ask(question: str, facts: list[Fact], client, model: str = DEFAULT_MODEL,
        effort: str = DEFAULT_EFFORT, feedback: str | None = None) -> dict:
    """Variant B: the numbered fact sheet plus the citation rules."""
    system = SYSTEM + (TODAY_RULE if any(f.key.startswith("today.") for f in facts) else "")
    return call(client, system, user_message(question, facts, feedback), model, effort)


def ask_plain(question: str, risk: dict, client, model: str = DEFAULT_MODEL, effort: str = DEFAULT_EFFORT) -> dict:
    """Variant A (ablation baseline): the raw /risk JSON, no fact IDs."""
    user = f"RISK METRICS (JSON):\n{json.dumps(risk, indent=1)}\n\nQUESTION: {question}"
    return call(client, SYSTEM_PLAIN, user, model, effort)


def _feedback(result: dict) -> str:
    lines = [f"- {u['text']}: {u['reason']}" for u in result["unsupported"]]
    lines += [f"- {b['id']}: {b['reason']}" for b in result["bad_citations"]
              if b["reason"] != "listed but never cited in the answer"]
    return "\n".join(lines)


def _add_usage(a: dict, b: dict) -> dict:
    return {k: a.get(k, 0) + b.get(k, 0) for k in ("input_tokens", "output_tokens")}


def ask_checked(question: str, facts: list[Fact], client, model: str = DEFAULT_MODEL,
                effort: str = DEFAULT_EFFORT, retry: bool = True) -> dict:
    """Variant C, and what the app and API use: ask, check every number with
    code, and if the check fails, ask once more with the checker's findings.
    If the second answer also fails it is returned with flagged=True and a
    warning: never hidden, never silently passed."""
    out = ask(question, facts, client, model, effort)
    out["check"] = check(out["answer"], out["cited_facts"], facts, question)
    out["attempts"] = 1
    if retry and not out["error"] and not out["check"]["ok"]:
        first = out
        out = ask(question, facts, client, model, effort, feedback=_feedback(first["check"]))
        out["check"] = check(out["answer"], out["cited_facts"], facts, question)
        out["attempts"] = 2
        out["first_attempt"] = {k: first[k] for k in ("answer", "cited_facts", "refused", "check")}
        out["usage"] = _add_usage(first["usage"], out["usage"])
        out["seconds"] = round(first["seconds"] + out["seconds"], 3)
    out["flagged"] = bool(out["error"]) or not out["check"]["ok"]
    out["warning"] = warning(out)
    return out


def warning(out: dict) -> str | None:
    if out.get("error"):
        return f"The assistant's reply could not be used ({out['error']})."
    c = out["check"]
    if c["ok"]:
        return None
    parts = [f"{u['text']} ({u['reason']})" for u in c["unsupported"]]
    parts += [f"{b['id']} ({b['reason']})" for b in c["bad_citations"]
              if b["reason"] != "listed but never cited in the answer"]
    return "Some figures could not be verified against the app's numbers: " + "; ".join(parts) + "."
