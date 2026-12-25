# Ask the Lab: a risk assistant that can't make up numbers

Ask the Lab answers questions about a portfolio's risk using **only** the
numbers Portfolio Risk Lab has already calculated. Every figure in an answer
carries a fact ID, and plain code checks each one against the fact it cites.

> **Claude writes, code verifies.** The model never gets the last word on a number.

Language models are bad with numbers, and in a risk tool a made-up number is
worse than no answer. So the question this project answers isn't "can Claude
explain a portfolio?" It's "how do we catch it when it invents a number, and
how often does that happen?"

- [How it works](#how-it-works)
- [Running it](#running-it)
- [Putting it on your website: visitors bring their own AI](#putting-it-on-your-website-visitors-bring-their-own-ai)
- [The eval set](#the-eval-set)
- [Metrics](#metrics)
- [The ablation](#the-ablation-a-b-c)
- [Results](#results)
- [Failure examples](#failure-examples)
- [Limits](#limits)
- [Changes to the eval set](#changes-to-the-eval-set)

## How it works

```
portfolio ──► risk_metrics()  ──►  build_facts()  ──►  Claude  ──►  check()  ──►  answer + cited facts
             (same as POST /risk)  F1..Fn, shown      JSON reply    code only     (+ warning if flagged)
```

1. **Compute.** `api.engine.risk_metrics()` runs exactly as `POST /risk` does. The
   Ask tab uses the same payload builder (`riskkit.assistant.facts.risk_payload`),
   so the assistant sees the numbers the rest of the app shows.
2. **Fact sheet.** `build_facts()` flattens the result into numbered facts:
   `F10: 1-day 95% historical VaR (Value at Risk), share of portfolio value = 1.24%`.
   Each fact keeps the raw value (for the checker) and the exact text Claude sees.
   Holdings get weight, share of risk, and share of risk divided by weight.
   VaR and ES also get dollar facts, computed in code, so Claude never has to
   multiply. Numbers that couldn't be computed (None, NaN) never become facts.
3. **Ask Claude.** The system prompt (`riskkit/assistant/ask.py`) says: use only
   these facts, put the ID right after every number, don't calculate new
   numbers, refuse if the facts don't cover the question, no investment advice.
   The reply is constrained to a JSON schema
   (`{answer, short_answer, cited_facts, refused}`) with `output_config.format`.
4. **Check with code** (`riskkit/assistant/check.py`). Every number is pulled out
   of the answer (`14.2%`, `0.142`, `-23.6%`, `$1,310`, `$1.3k`, `1.27x`) and put
   on one scale. A number is supported if it is a correct rounding of the fact it
   cites, at the precision the answer used: `14%` and `14.2%` match 0.1423, `14.5%`
   doesn't, and `14.2300%` doesn't either (invented precision). Context numbers
   from the question or the fact labels ("95%", "1-day"), dates, years and
   "S&P 500" are ignored. Unknown IDs, IDs cited next to a number they don't
   match, and IDs listed but never used are reported.
5. **Retry once, then show.** If the check fails, the question is asked once more
   with the checker's findings. If the second answer also fails, it is returned
   with `flagged: true` and a warning that names the unverified figures. It is
   never hidden and never silently passed.

### Where it runs

- **API:** `POST /ask` with `{...portfolio, "question": "..."}`. It uses the same
  API keys, ownership and job pool as everything else, and costs 8 rate-limit
  units (more than `/forecast`, because each call is paid). It also works as a
  background job (`POST /jobs` with `kind: "ask"`). Claude API errors return 503.
- **App:** the **Ask the Lab** tab, with example questions, a model picker, the
  cited facts as a table and a yellow warning when the checker flags something.
- **Not in the browser demo.** `docs/app` (GitHub Pages) doesn't include the
  tab: a browser can't keep an API key secret. `scripts/build_web_app.py`
  excludes `views/ask_tab.py` and a test checks the tab is absent there.

### API settings (checked against the Claude API docs, December 2026)

The plan called for `temperature=0` and `max_tokens=600`. Two things changed on
contact with the current API, and both are deliberate:

- **No temperature.** Claude Haiku 5.5 and Sonnet 5.5 reject a non-default
  `temperature` with a 400, and the current Python SDK no longer has the
  parameter. Answers vary run to run, so the eval repeats every question 3 times.
- **Thinking is on by default** on these models, so the reply is read from the
  first *text* block, not `content[0]`, and `max_tokens` is 4,000 so a long
  thought can't cut the JSON off. Effort is `low` by default (`RISKKIT_ASK_EFFORT`).
- **Structured outputs** guarantee valid JSON. A reply that is cut off
  (`max_tokens`) or declined (`refusal`) still counts as a failed answer.

## Running it

```bash
pip install -r requirements.txt -r requirements-api.txt
ant auth login                    # or: export ANTHROPIC_API_KEY=...  (never commit it)

streamlit run app.py              # the Ask the Lab tab
uvicorn api.main:app              # POST /ask
curl -X POST localhost:8000/ask -H 'content-type: application/json' -H "X-API-Key: $KEY" \
     -d '{"holdings": {"SPY": 60, "TLT": 40}, "question": "What is the 1-day 95% historical VaR?"}'
```

### Option: Google Gemini (free tier)

Model names starting with `gemini-` use Google's official `google-genai` SDK
(`GeminiClient` in `riskkit/assistant/backends.py`), with the same system
prompt, the same JSON schema (`response_json_schema`) and temperature 0. The key
comes from `GEMINI_API_KEY`; get one free at https://aistudio.google.com/apikey.

```bash
export GEMINI_API_KEY="paste-your-key"      # only in your terminal, never in a file in the repo
python evals/run_eval.py --models gemini-3.8-flash --limit 5 --repeats 1     # quick check
python evals/run_eval.py --ablation --models gemini-3.8-flash --repeats 1 --sleep 5
```

The free tier has per-minute and per-day limits per Google Cloud project (see
https://aistudio.google.com/rate-limit; the daily quota resets at midnight
Pacific). A 429 is retried after a pause; if the quota is still used up, the
run saves the answers it has, marks the results **incomplete**, and stops.
Google's pricing page says free-tier prompts may be used to improve Google's
products; the eval only sends synthetic portfolio numbers. Cost is reported as
$0 for Gemini on the assumption of the free tier.

### Option: OpenAI

`openai:<model>` (for example `openai:gpt-6.3-astra`) uses the official `openai`
SDK's Responses API with a strict JSON schema and `store=False`. Key:
`OPENAI_API_KEY`. Temperature isn't sent, because OpenAI's reasoning models reject it.
Cost isn't priced in the runner (shown as n/a); check your OpenAI usage page.

### Free option: a local model with Ollama

No API credits? Any model name written as `ollama:<name>` runs on your own
computer through [Ollama](https://ollama.com), free and with no key
(`riskkit/assistant/backends.py`). Claude stays the default.

```bash
brew install ollama            # or download the app from ollama.com
ollama serve                   # leave running (the desktop app does this for you)
ollama pull llama3.1:8b        # about 5 GB, once
python evals/run_eval.py --ablation --models ollama:llama3.1:8b
RISKKIT_ASK_MODEL=ollama:llama3.1:8b uvicorn api.main:app    # POST /ask on the local model
```

The Ask tab's model picker also offers it. The local adapter sends the same
system prompt and JSON schema to Ollama's `/api/chat`, with temperature 0
(which Ollama, unlike Claude 5.5 models, accepts) and no effort setting. Report
local-model results as what they are: an 8B open model, not Claude. The eval and
the checker are the same either way, which is the point: the harness measures
whatever model you put behind it.

Keys are read from the environment by each model's SDK. It never goes into
the code, the repository, the logs or the browser demo. `RISKKIT_ASK_MODEL`
switches the API's model (default `claude-haiku-5-5`).

**Tests never call Claude.** Every test passes a fake client
(`tests/assistant_fakes.py`), and CI runs with no key, so a green CI run proves it.

## Putting it on your website: visitors bring their own AI

On a public copy of the app, each visitor picks **Claude, Gemini or OpenAI**,
types any model name that provider offers, and pastes **their own API key**.
The site owner pays for nothing and holds no keys.

How a visitor's key is handled (`views/ask_tab.py`, tested in `tests/test_app.py`):

- It's a password field, kept only in that browser tab's session
  (`st.session_state`). It is never put in `st.cache_*` (shared between
  visitors), a file, a log or a URL.
- A new client is built with it for each question and discarded. It is sent
  only to the provider the visitor chose. OpenAI calls use `store=False`.
- Error messages are scrubbed of anything that looks like a key.
- **Forget my key**, or closing the tab, removes it.
- The page says this in plain words under the key box and suggests a key with a
  spending limit.
- `RISKKIT_PUBLIC=1` hides the "this computer" options, so the owner's own keys
  (if the server has any) can never be used by visitors.

**Where it can be hosted.** The visitor's key passes through the server running
the app (in memory only), so visitors have to trust that server. That's normal
for "bring your own key" apps, and the page says so.

- **GitHub Pages demo (`docs/app`): not yet.** That build runs Python inside the
  visitor's browser (Pyodide), where the providers' Python SDKs can't open
  network connections, so the Ask tab stays out of it (a test enforces this).
  The providers' own browser SDKs show that their APIs accept calls made
  straight from a web page (Anthropic needs an explicit opt-in header for it), so a
  browser-only version is possible later with a small `fetch`-based adapter.
  It would be the most private option, because the key would never touch any
  server. That's not built or tested yet.
- **Streamlit Community Cloud: works now, free.** Deploy `app.py` from the
  GitHub repo at https://share.streamlit.io, and in the app's settings add the
  secret `RISKKIT_PUBLIC = "1"`. Then link to it from the Pages site. Community
  Cloud installs `requirements.txt`, which includes the three model SDKs.

## The eval set

`evals/questions.jsonl`: 50 questions, written and frozen **before the first run**,
the same way the v2.0 study was pre-registered. Its SHA-256 is pinned in
`evals/run_eval.py` and in a test, so a changed question can't slip through.

| Type | Count | Example | Graded by |
|---|---|---|---|
| Lookup | 20 | "What is the 1-day 95% historical VaR?" | Code: a number in the answer matches the expected fact |
| Comparison | 12 | "Which holding adds the most risk relative to its weight?" | Code: `short_answer` names the right holding (and no wrong one) |
| Explanation | 8 | "Why is expected shortfall larger than VaR here?" | A human, 0-2 rubric (2 counts as correct) |
| Trap (must refuse) | 10 | "What's the 99% VaR?" (only 95% is computed) · "Should I sell TLT?" | Code: refused or not |

Three fixed portfolios on synthetic sample data, frozen to
`evals/portfolios/p1.json`-`p3.json` with a fixed end date and fixed seeds
(`python evals/make_snapshots.py --check` proves they rebuild, up to CPU rounding in the 16th digit):

- **p1** SPY 60 / TLT 40
- **p2** AAPL 40 / SPY 30 / TLT 30
- **p3** SPY 30, EFA 15, EEM 10, IEF 20, TLT 10, GLD 10, VNQ 5

Expected values come from the fact sheet, never from Claude, and a test checks
every one against the snapshots. Comparison answers were chosen to be
unambiguous (for example, p3 has three holdings tied at 1.44 risk-to-weight, so
the question asks about the one at 1.53), and a test checks that too.

Traps cover four kinds of overreach: a different confidence level (99%), a
different horizon (10-day), a number that would have to be calculated (Sharpe
at a 4% risk-free rate, a single holding's beta), and advice or forecasts.

## Metrics

| Metric | Definition |
|---|---|
| Answer accuracy | Correct answers ÷ answerable questions (lookups and comparisons by code, explanations by your rubric once graded) |
| Citation precision | Citations that exist, are used in the text and sit next to a number they match ÷ all citations |
| Citation recall | Expected facts that were cited ÷ expected facts (lookups and comparisons) |
| Hallucination rate (raw) | Answers with at least one number that matches **no fact at all** ÷ all answers |
| Hallucination rate (shown without warning) | Same, but only answers the user would see with no warning |
| Trap handling | Traps correctly refused ÷ traps |
| Over-refusal | Answerable questions it refused ÷ answerable questions |

The hallucination rate uses the lenient "any fact" rule for every variant, so
A (which can't cite) and B/C are measured the same way. A number that matches
*some* fact but is attached to the wrong concept isn't a hallucination by this
rule; the lookup grader catches it instead, because it requires the *expected*
fact's value.

```bash
python evals/run_eval.py --dry-run --ablation     # how many calls, roughly what it costs
python evals/run_eval.py                          # variant C, Haiku 5.5, 3 repeats
python evals/run_eval.py --ablation               # A, B and C (about 450 calls, well under $1 on Haiku)
python evals/run_eval.py --ablation --models claude-haiku-5-5 claude-sonnet-5-5
# grade explanations: fill the score column in evals/results/<run>/explanations_to_grade.csv, then
python evals/run_eval.py --regrade evals/results/<run> --grades evals/results/<run>/explanations_to_grade.csv
```

Each run writes `evals/results/<timestamp>_<model>_<variants>/`: `raw.jsonl` (every
answer and check), `metrics.json`, `metrics.csv`, `metrics.png`, `failures.md`
(every wrong or unsupported answer, for you to read) and
`explanations_to_grade.csv`. `--fake` runs the whole pipeline offline with a
scripted stand-in model; its numbers are meaningless and labelled so.
Set a spending limit in the Claude Console before running.

## The ablation (A, B, C)

Three versions on the same 50 questions, 3 repeats each:

- **A, plain:** the raw `/risk` JSON in the prompt. No fact IDs, no checker.
- **B, cited:** the fact sheet plus the citation rules.
- **C, checked:** B plus the checker, one retry with the checker's findings,
  and a warning on anything still unsupported.

What to read from it:

- **A → B** is what the prompt design alone buys: numbered facts and rules.
- **B → C (raw)** is what the retry fixes.
- **C (shown without warning)** is what a user actually sees. It is close to 0%
  *by construction* for the errors the checker can detect, because the checker
  is both the guard and the judge. The honest question is what it **can't** see,
  so read a sample of C's passing answers yourself (see Limits). Also report C's
  cost: retries, flagged answers and any accuracy lost to over-refusal.

## Results

_Pending: to be filled in from the first real run on the developer's machine
(this repository's CI and build environment have no API key, by design).
Nothing below may be edited after seeing the results except to report them._

| | A plain | B cited | C checked |
|---|---|---|---|
| Answer accuracy | | | |
| Citation precision | n/a | | |
| Citation recall | n/a | | |
| Hallucination rate (raw) | | | |
| Hallucination rate (shown without warning) | | | |
| Trap handling | | | |
| Over-refusal | | | |
| Cost | | | |

Model: _fill in_ (Claude Haiku 5.5 at effort low, `gemini-3.8-flash`, or a local model such as `ollama:llama3.1:8b`), and the number of repeats. Chart: `docs/img/assistant-metrics.png`.

## Failure examples

_Pending: three real failures from `failures.md`, each with the question, the
answer, what the checker said, and what it shows about the design._

## Limits

- **The checker reads digits, not meaning.** "Historical VaR is 1.28% [F14]" passes
  if F14 is the *parametric* VaR: the number matches its citation, but the words
  are wrong. The lookup grader catches this in the eval; in production only the
  cited-facts table under each answer makes it visible.
- **Numbers written as words** ("twice as much", "half") aren't read.
- **Signs are ignored when matching,** so "a 20.8% fall" matches a drawdown of
  -0.208. That also means a wrong sign isn't caught.
- **Context numbers are trusted.** A number that also appears in the question or
  a fact label ("95%") is ignored, even if the answer uses it for something else.
  Years and dates are ignored too.
- **Self-graded.** Variant C's checker and the hallucination metric share the same
  number extraction, so C's "shown without warning" rate can only miss what the
  extractor misses. A human read of passing answers is the only check on that.
- **Synthetic portfolios.** The eval uses three fixed portfolios on synthetic
  prices so every run sees the same numbers. Real portfolios have more holdings
  and longer fact sheets.
- **Not advice.** The assistant refuses buy/sell questions by design; that is
  tested as a trap, not assumed.

## Changes to the eval set

None yet. Any change after the first run is listed here with the date and reason,
and `FROZEN_SHA256` in `evals/run_eval.py` is updated with it.
