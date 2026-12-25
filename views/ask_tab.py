"""Ask tab: questions about this portfolio, answered only from the numbers the
app has already calculated, with every number checked by code.

The visitor picks the AI: Claude, Gemini or OpenAI with **their own API key**,
or (when the app runs on your own computer) a model configured on this machine.

How a visitor's key is handled:
- it lives only in this browser session's memory (st.session_state), never in
  st.cache_* (which is shared between visitors), a file, a log or a URL;
- a new client is built with it for each question and thrown away;
- it is sent only to the provider the visitor chose;
- error messages are scrubbed of anything that looks like a key;
- "Forget my key" or closing the tab removes it.

RISKKIT_PUBLIC=1 (set this on a public deployment) hides the "this computer"
models, so visitors can only use their own keys and never yours.

Not part of the in-browser build (docs/app): the provider SDKs need a Python
server; see docs/ASSISTANT.md "Putting it on your website".
"""

from __future__ import annotations

import hashlib
import os

import pandas as pd
import streamlit as st

from riskkit.assistant.ask import ask_checked
from riskkit.assistant.backends import make_client, redact
from riskkit.assistant.facts import build_facts, risk_payload, to_json
from views import live_tab
from views.context import Context

# provider -> label, models to offer (first is the default), how the model name is written,
# where to get a key, env var. Model lists checked against each provider's docs, Dec 2026;
# "Other" lets the visitor type any model name.
OTHER = "Other (type a name)"
PROVIDERS = {
    "anthropic": {"label": "Claude (Anthropic)", "prefix": "",
                  "models": ["claude-haiku-5-5", "claude-sonnet-5-5", "claude-opus-5-5"],
                  "key_url": "https://platform.claude.com/settings/keys", "env": "ANTHROPIC_API_KEY"},
    "gemini": {"label": "Gemini (Google)", "prefix": "",
               "models": ["gemini-3.8-flash", "gemini-3.6-flash"],
               "key_url": "https://aistudio.google.com/apikey", "env": "GEMINI_API_KEY"},
    "openai": {"label": "ChatGPT models (OpenAI)", "prefix": "openai:",
               "models": ["gpt-6.3-astra", "gpt-6-astra"],
               "key_url": "https://platform.openai.com/api-keys", "env": "OPENAI_API_KEY"},
}
LOCAL = {"label": "Llama 3.1 8B on this computer (Ollama, free)", "model": "ollama:llama3.1:8b"}
EXAMPLES = [
    "What is the 1-day historical VaR in dollars?",
    "Which holding adds the most risk relative to its weight?",
    "Why is expected shortfall larger than VaR?",
    "What's the 99% VaR?",
]
TODAY_EXAMPLE = "How much did I gain or lose today?"


def public() -> bool:
    return os.environ.get("RISKKIT_PUBLIC", "").strip() in ("1", "true", "yes")


@st.cache_resource(show_spinner=False)
def _client(model: str = "claude-haiku-5-5"):
    """A client using this machine's own credentials (never a visitor's key)."""
    return make_client(model, interactive=True)


def _visitor_client(model: str, key: str):
    """A fresh client for one question with the visitor's key. Deliberately not cached."""
    return make_client(model, api_key=key, interactive=True)


def facts_for(ctx: Context):
    risk = to_json(risk_payload(ctx.rep, ctx.confidence, ctx.horizon, ctx.mc_dist))
    risk["meta"] = {"days": len(ctx.asset_prices)}
    return build_facts(risk, ctx.portfolio_value, ctx.benchmark, extra=live_tab.today_facts(ctx))


def _md(text: str) -> str:
    """Streamlit reads $...$ as maths; show dollar signs as text."""
    return text.replace("$", "\\$")


def _show(out: dict, facts) -> None:
    by_id = {f.id: f for f in facts}
    if out.get("error"):
        st.error(out["warning"], icon=":material/error:")
        return
    if out["refused"]:
        st.info(f"**The assistant declined.** {_md(out['answer'])}", icon=":material/block:")
    else:
        st.markdown(_md(out["answer"]))
    if out["flagged"]:
        st.warning(_md(out["warning"]), icon="⚠️")
    cited = [by_id[i] for i in out["check"]["cited"] if i in by_id]
    if cited:
        st.dataframe(pd.DataFrame({"ID": [f.id for f in cited], "Fact": [f.label for f in cited],
                                   "Value": [f.shown for f in cited]}),
                     hide_index=True, width="stretch")
    c = out["check"]
    n_ok, n_bad = len(c["supported"]), len(c["unsupported"])
    if not n_ok and not n_bad:
        status = "no numbers to check"
    elif c["ok"]:
        status = f"all {n_ok} number(s) verified"
    else:
        status = f"{n_ok} number(s) verified, {n_bad} could not be"
    st.caption(f"{out['model']} · {out['attempts']} attempt(s) · {status} · "
               f"{out['usage']['input_tokens']:,} in / {out['usage']['output_tokens']:,} out tokens")
    if out["refused"]:
        st.caption("It can answer questions about the numbers on this page, for example: "
                   f"*{EXAMPLES[0]}* or *{EXAMPLES[1]}*")


def _choose_model() -> tuple[str, str | None] | None:
    """The model to use and the visitor's key (None = this machine's credentials).
    Returns None if a key is still needed."""
    options = list(PROVIDERS) + ([] if public() else ["local"])
    pick = st.radio("Which AI should answer?", options, horizontal=True, key="ask_provider",
                    format_func=lambda p: LOCAL["label"] if p == "local" else PROVIDERS[p]["label"])
    if pick == "local":
        st.caption("Runs on this computer through Ollama: free, no key. Install it from ollama.com and run "
                   "`ollama pull llama3.1:8b` once.")
        return LOCAL["model"], None
    p = PROVIDERS[pick]
    c1, c2 = st.columns([1.2, 2], vertical_alignment="bottom")
    model = c1.selectbox("Model", [*p["models"], OTHER], key=f"ask_model_{pick}")
    if model == OTHER:
        model = c1.text_input("Model name", key=f"ask_model_other_{pick}",
                              placeholder=p["models"][0]).strip() or p["models"][0]
    full = p["prefix"] + model if not model.startswith(p["prefix"]) else model
    server_has_key = not public() and bool(os.environ.get(p["env"]))
    use_own = True
    if server_has_key:
        use_own = c2.toggle("Use my own key instead of this computer's", key=f"ask_own_{pick}")
    if not use_own:
        return full, None
    key_name = f"ask_key_{pick}"
    key = c2.text_input(f"Your {p['label'].split(' (')[0]} API key", type="password", key=key_name,
                        placeholder="paste your key", help=f"Get one at {p['key_url']}")
    st.caption(f"🔒 **Where your key goes:** it stays in this browser tab's session on the app's server and is "
               f"sent only to {p['label'].split('(')[-1].rstrip(')')} with each question. It is never saved, "
               "logged or shown, and it's forgotten when you close the tab. Use a key with a spending limit. "
               f"[Get a key]({p['key_url']}).")
    if st.session_state.get(key_name):
        st.button("Forget my key", key=f"forget_{pick}", icon=":material/delete:",
                  on_click=lambda: st.session_state.update({key_name: ""}))
    if not key.strip():
        return None
    return full, key.strip()


def render(ctx: Context) -> None:
    st.markdown("#### Ask the Lab")
    st.markdown('<div class="section-note">Answers use <b>only</b> the numbers on this page. The AI must cite a '
                'fact for every figure, and plain code then checks each one against the fact it cites. '
                '<b>The AI writes, code verifies.</b> If a figure can\'t be verified you\'ll see a warning.</div>',
                unsafe_allow_html=True)
    facts = facts_for(ctx)
    with st.expander(f"Fact sheet the AI sees ({len(facts)} facts)"):
        st.dataframe(pd.DataFrame({"ID": [f.id for f in facts], "Fact": [f.label for f in facts],
                                   "Value": [f.shown for f in facts]}), hide_index=True, width="stretch")

    choice = _choose_model()
    # Today's numbers move every second; leaving them out keeps the answers on the page.
    sig = hashlib.sha256("\n".join(f"{f.id}{f.label}{f.shown}" for f in facts
                                     if not f.key.startswith("today.")).encode()).hexdigest()[:16]
    history = st.session_state.setdefault("ask_history", {}).setdefault(sig, [])

    pick = st.pills("Examples", [TODAY_EXAMPLE, *EXAMPLES] if any(f.key == "today.pct" for f in facts) else EXAMPLES, key="ask_example", label_visibility="collapsed")
    with st.form("ask_form", clear_on_submit=False, border=False):
        question = st.text_input("Question", value=pick or "", max_chars=500,
                                 placeholder="e.g. How much could I lose on a bad day?")
        submitted = st.form_submit_button("Ask", icon=":material/send:", type="primary")

    if submitted and question.strip():
        if choice is None:
            st.warning("Paste your API key above first.", icon=":material/key:")
        else:
            model, key = choice
            with st.spinner("Asking the AI and checking every number… (usually a few seconds; it gives up "
                            "with a clear message after about a minute)"):
                try:
                    client = _visitor_client(model, key) if key else _client(model)
                    out = ask_checked(question.strip(), facts, client, model=model)
                except ImportError:
                    st.error("This AI's Python package isn't installed: `pip install -r requirements-api.txt`.",
                             icon=":material/error:")
                    return
                except Exception as e:     # bad key, network, rate limit, Ollama not running
                    msg = redact(str(e), key)[:300]
                    if type(e).__name__.endswith("Unavailable"):
                        st.error(msg, icon=":material/error:")
                    else:
                        st.error(f"The AI call failed ({type(e).__name__}): {msg}", icon=":material/error:")
                    return
            history.insert(0, (question.strip(), out, facts))     # with the facts it was answered from

    for i, (q, out, used) in enumerate(history[:10]):
        with st.container(border=True):
            st.markdown(f"**{_md(q)}**")
            _show(out, used)
        if i == 0 and len(history) > 1:
            st.caption("Earlier questions")
