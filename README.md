# Portfolio Risk Lab

[![CI](https://github.com/rizzUmahadi/portfolio-risk-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/rizzUmahadi/portfolio-risk-lab/actions/workflows/ci.yml)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**[Live demo](https://rizzumahadi.github.io/portfolio-risk-lab/app/)** (runs in your browser, no install) · **[Project page](https://rizzumahadi.github.io/portfolio-risk-lab/)**

![Risk dashboard](docs/img/risk-dashboard.png)

An Aladdin-style risk analytics tool in Python. You enter what you own, for example 40% Apple, 30% S&P 500 ETF and 30% Treasury bonds. The app answers three questions:

1. **How risky is this?** It shows volatility, beta, Sharpe, Sortino, correlations, max drawdown, and VaR (historical, parametric and Monte Carlo) with expected shortfall. It also shows which holding is responsible for how much of the risk and how risk changes over time. A **VaR backtest with the Kupiec test** checks whether the VaR model would have held up, and plain-English **key takeaways** flag concentration and tail risk.
2. **Is there a better mix?** It runs mean-variance optimization and risk parity with real-world constraints (weight caps, sector caps), works out rebalancing trades, and runs a walk-forward backtest with transaction costs.
3. **What happens in a crisis?** It replays 2008, the Covid crash and the 2022 rate hikes on today's holdings, and runs custom shocks such as "stocks −20%, rates +2pp" through a two-factor model.

Every result can be downloaded as a multi-sheet **Excel report**.

Built with **yfinance, pandas, NumPy, SciPy, cvxpy, Plotly and Streamlit**. The math lives in a small, tested library (`riskkit/`) that is separate from the UI.

## Quick start

```bash
cd portfolio-risk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt          # or requirements-lock.txt for the exact tested versions
streamlit run app.py
```

The app opens at http://localhost:8501. Prices come from Yahoo Finance and are cached on disk for 12 hours in `~/.cache/riskkit`. If you're offline, choose **Sample data** in the sidebar to use synthetic prices.

Run the tests:

```bash
pip install arch hmmlearn   # optional: reference libraries the tests compare against
pytest -q -n auto   # ~475 tests in parallel (pytest-xdist); plain `pytest -q` runs them one by one.
                    # Closed-form and reference checks, leakage tests, property tests,
                    # a golden-value regression test, API tests, app smoke tests
ruff check .        # lint (also runs in GitHub Actions on every push)
```

## API, Docker and monitoring

```bash
pip install -r requirements.txt -r requirements-api.txt
python -m api.admin create-key alice     # prints an API key once; only its hash is stored
uvicorn api.main:app --reload            # interactive docs at http://localhost:8000/docs

curl -X POST localhost:8000/risk -H 'content-type: application/json' -H "X-API-Key: $KEY" \
     -d '{"holdings": {"SPY": 60, "TLT": 40}, "confidence": 0.99}'
```

Endpoints: `/risk`, `/optimize`, `/stress`, `/forecast/volatility`, `/regimes`, `/ask` (see below); `/jobs` runs any of them in the background (poll `/jobs/{id}`); and for monitoring `/portfolios` (save a portfolio with risk limits), `/portfolios/{id}/check`, `/portfolios/{id}/history` and `/audit`.

How the API stays trustworthy:

- **Real data or an error.** In the default `production` mode the API uses real market data only. If the provider fails it answers 503; it never swaps in synthetic prices. Synthetic data needs `RISKKIT_MODE=demo`, and every demo result says so. Live data more than 4 business days old is flagged as stale.
- **Unmeasurable is not safe.** A limit check whose value is missing, NaN or fails to compute is `unavailable`, never `ok`, and the overall status is the worst of breach, unavailable and ok.
- **Every check is recorded,** including ones that failed to run. `python -m api.monitor` exits 0 if all is well, 1 on a breach and 2 if any check couldn't be completed.
- **Authentication and ownership.** API keys (header `X-API-Key`), stored as SHA-256 hashes. A portfolio belongs to its key's owner; anyone else gets 404. Logins, changes and checks go to an audit log.
- **Bounded load.** A per-key rate limit (429 with `Retry-After`), and one worker pool shared by all heavy calculations, with a queue cap (503 when full). These are in-process, which is right for one API process; several processes would need Redis for both.

Everything in one command:

```bash
docker compose up        # app on :8501, API on :8000, daily limit checks in the monitor container
```

## Live tab

Today's gain or loss, live prices for your holdings, world markets and headlines, redrawn every second. A price
changes when a trade arrives, so each one shows its age, and the page says when the market is closed.

- **On your own computer** it uses Yahoo Finance's stream: no key, unofficial, personal use only.
- **On a public site** (`RISKKIT_PUBLIC=1`) each visitor pastes their own free [Finnhub](https://finnhub.io) key,
  because free market data is licensed to one person. The free plan has no index levels, so index ETFs stand in.

## Ask the Lab: an assistant that can't make up numbers

The **Ask the Lab** tab (and `POST /ask`) answers questions about the portfolio using only the numbers the app has
already calculated. Claude must cite a fact ID after every figure, then plain code checks each number against the
fact it cites; anything it can't verify is shown with a warning. **Claude writes, code verifies.**

A frozen 50-question eval set (lookups, comparisons, explanations and trap questions it must refuse) measures answer
accuracy, citation precision and recall, hallucination rate and trap handling, and an ablation compares a plain
prompt, the cited prompt and the cited prompt plus the checker. Design, metrics and limits: **[docs/ASSISTANT.md](docs/ASSISTANT.md)**.

```bash
pip install -r requirements-api.txt && ant auth login     # or set ANTHROPIC_API_KEY (never commit it)
python evals/run_eval.py --ablation                       # about 450 calls on Claude Haiku 5.5
python evals/run_eval.py --ablation --models ollama:llama3.1:8b   # free: a local model via Ollama, no key
python evals/run_eval.py --ablation --models gemini-3.8-flash --repeats 1 --sleep 5   # Gemini free tier (GEMINI_API_KEY)
```

Visitors can pick **Claude, Gemini or OpenAI** and paste their own API key (kept in their session only, never saved),
so a public copy costs the owner nothing; set `RISKKIT_PUBLIC=1` there. Tests never call a real model (they use fake
clients), and the in-browser GitHub Pages demo has no Ask tab yet (see docs/ASSISTANT.md for hosting options).

## Research: does any of this help?

`research/` is a pre-registered, out-of-sample study of the question the rest of the
project raises: **do volatility forecasts and regime models reduce drawdowns and tail
risk after costs?** It compares five static allocations with four overlays (EWMA,
GARCH and gradient-boosting volatility targeting, and an HMM regime overlay). Each
overlay is tested against the base portfolio *and* against an exposure-matched control,
because holding more cash makes any strategy look safer. Paired block-bootstrap tests
with a Holm correction decide what counts as a real difference.

The plan, the hypotheses and every fixed setting are in [docs/RESEARCH.md](docs/RESEARCH.md).

```bash
python -m research.run --source live     # real data, about 5 minutes; results in research/results/live/
```

The app's **Research** tab shows the results.

**Result (real data, 2007-2026, after costs):** no overlay beat an exposure-matched
control on Sharpe, drawdown or tail risk; their lower tail risk came from holding more
cash, not from timing. GARCH was the most accurate volatility forecaster, but that did not
turn into a better strategy. Diversified risk-based allocation cut the worst drawdown
from -54% (S&P 500) to about -23%, at roughly half the return. Details in
[docs/RESEARCH.md](docs/RESEARCH.md#results-real-data-run-2026-12-13).

## Project layout

```
app.py                 Streamlit entry point: wires the views together
ui.py                  styling, number formatting and chart helpers
api/
  main.py              FastAPI routes
  engine.py            framework-free service layer shared by the routes and the monitor
  schemas.py           request validation (pydantic)
  store.py, monitor.py saved portfolios in SQLite; scheduled limit checks
Dockerfile, docker-compose.yml
views/
  sidebar.py           portfolio input and settings
  context.py           validation, data loading, shared results
  risk_tab.py          risk dashboard
  optimizer_tab.py     optimizer, rebalancer, backtest
  stress_tab.py        historical and custom stress tests
  forecast_tab.py      volatility forecasts and market regimes
  live_tab.py          live prices, today's change, headlines (not in the browser build)
  ask_tab.py           Ask the Lab (not in the browser build)
  cache.py, export.py  cached calculations, Excel report
riskkit/               the maths: no Streamlit imports, fully unit tested
  data.py              yfinance download, disk cache, offline synthetic data
  risk.py              volatility, beta, drawdown, VaR/ES (historical, parametric, Monte Carlo,
                       block bootstrap), risk contribution, factor risk, VaR backtests
  optimize.py          min variance, target vol, max Sharpe, risk parity, HRP, min CVaR,
                       Black-Litterman, turnover limits, constraints, rebalancing
  estimators.py        Ledoit-Wolf covariance shrinkage (identity and constant correlation)
  liquidity.py         days to liquidate, square-root market impact
  forecast.py          walk-forward volatility forecasts (EWMA, GARCH, HAR, gradient boosting),
                       QLIKE and Diebold-Mariano evaluation
  regimes.py           hidden Markov model regimes (filtered, smoothed, walk-forward)
  backtest.py          walk-forward backtest with drift and transaction costs
  stress.py            historical crisis replay, factor betas, custom shock scenarios
  live.py              live price feeds (Yahoo, Finnhub, simulated) and today's gain or loss
  insights.py          rule-based plain-English takeaways
  report.py            Excel export
  assistant/           Ask the Lab: facts.py (numbered fact sheet), ask.py (prompt + Claude call),
                       check.py (code-based number checker)
.github/workflows/     CI: lint + parallel tests on Python 3.10, 3.11, 3.13 (pinned and latest deps), uv cache; see docs/CI.md
evals/                 frozen 50-question assistant eval: questions.jsonl, portfolios/, run_eval.py
research/              pre-registered allocation study (study.py, run.py, supplementary.py, results/)
tests/                 pytest suite; fixtures/ holds a frozen price file and golden values
requirements-lock.txt  exact versions the test suite was verified with
docs/METHOD.md         formulas and caveats (also shown in the app's Methodology tab)
```

## What's calculated, and how

See **[docs/METHOD.md](docs/METHOD.md)** for every formula. The design choices most worth knowing:

- **Risk contribution** uses the Euler decomposition `RCᵢ = wᵢ(Σw)ᵢ/σ_p`, so contributions add up exactly to portfolio volatility.
- **Monte Carlo VaR** simulates log returns (no asset can lose more than 100%) with the same constant-weight assumption as historical VaR, so the two are comparable. It can use a Student-t distribution or a block bootstrap of real days, and it reports a confidence interval for its own simulation noise.
- **Multi-day historical VaR** uses overlapping compounded windows of real returns rather than √time scaling.
- **Max Sharpe with sector caps** scans the constrained efficient frontier, then refines the peak exactly (the usual convex trick breaks under those caps). It matches the closed-form tangency portfolio to 1e-6.
- **Risk parity** is solved as the convex problem `min ½wᵀΣw − Σbᵢ log wᵢ` by coordinate descent, and supports custom risk budgets.
- **Seven optimizers, one set of rules.** Max Sharpe, minimum variance, target volatility, risk parity, hierarchical risk parity, minimum CVaR and Black-Litterman all honour the same weight caps, sector caps and turnover limit.
- **Covariance is shrunk the principled way.** Ledoit-Wolf picks the shrinkage amount from the data; the identity version matches scikit-learn to 1e-10.
- **Black-Litterman** starts from the returns that make your current mix optimal and blends in your views, weighted by how confident you are.
- **Factor risk** splits variance into market, interest-rate and stock-specific parts that add up exactly.
- **Volatility forecasts are tested, not just shown.** GARCH, HAR and gradient boosting compete with EWMA out of sample, scored by QLIKE with a Diebold-Mariano significance test. A leakage test proves no forecast sees the future.
- **Regimes** come from a hidden Markov model. The app separates what you could have known at the time from hindsight, and shows the lag between them.
- **Liquidity** shows how many days it would take to sell each holding at a set share of daily volume, and the market-impact cost from the square-root law.
- **The backtest is walk-forward.** The optimizer only sees data from before each rebalance date, and a unit test enforces this. Costs are charged on every trade, turnover can be capped, and the optimizer's *promised* Sharpe is shown next to what it delivered out of sample.
- **VaR is validated, not just reported.** Four models (historical, normal, Student-t and EWMA) forecast each day's VaR from past data only. The Kupiec test checks the breach count, and the Christoffersen test checks whether breaches cluster.
- **The rebalancer can't overdraw.** Costs are funded inside the portfolio, buys round down, and sells never exceed holdings. Property tests check this on 200 random portfolios.
- **Stress tests** replay actual crisis-window returns. A holding with no history in a window, such as an ETF launched later, is estimated from its equity and rate betas and flagged as *proxied*.

## Limitations (read before an interview)

- Everything is estimated from the past. Correlations jump toward 1 in crises, exactly when diversification matters.
- VaR ignores how bad the tail is. Expected shortfall and the stress tests cover that gap.
- Mean-variance optimization amplifies errors in expected returns. The constraints and shrinkage are there because of this, not as decoration.
- Backtests can still mislead through survivorship bias (today's tickers are the survivors) and through you tweaking settings until the result looks good.
- Custom stress scenarios are linear. Options, credit spreads and liquidity aren't modelled.
- Yahoo Finance data is free and unofficial.

## Screenshots

| Optimizer | Stress tests |
|---|---|
| ![Optimizer](docs/img/optimizer.png) | ![Stress tests](docs/img/stress-tests.png) |
| ![VaR backtest](docs/img/var-backtest.png) | ![Factor risk](docs/img/factor-risk.png) |
| ![Black-Litterman views](docs/img/black-litterman.png) | ![Volatility forecasts](docs/img/forecasts.png) |

![Market regimes](docs/img/regimes.png)

_Screenshots use the built-in synthetic data mode._

## In-browser demo (GitHub Pages)

`docs/app/` runs this same Streamlit app entirely in the visitor's browser with
[stlite](https://github.com/whitphx/stlite) (Streamlit on Pyodide/WebAssembly), so GitHub Pages can host it
with no server. Four things differ from the desktop app, all switched on by `RISKKIT_WEB=1`:

- **Synthetic prices only.** Browsers can't call Yahoo Finance directly.
- **No Ask the Lab tab.** It needs a secret Claude API key, which a browser can't keep.
- **No Live tab.** It needs streaming sockets from Python, which the browser build doesn't have.
- **SciPy instead of cvxpy.** cvxpy has no WebAssembly build, so the optimizers fall back to SciPy
  (HiGHS for the linear programmes, SLSQP for the quadratic ones). `tests/test_web_build.py` checks that
  both backends give the same weights to within 1e-4. Set `RISKKIT_SOLVER=scipy` to use it locally.

GitHub Pages only serves `docs/`, so the app's sources are copied to `docs/app/src/`. After changing the app, run
`python scripts/build_web_app.py`; the test suite fails if the copy is out of date.

## Talking points

- "A 10% position was 30% of the risk." Risk contribution shows where risk actually comes from, not where the money is.
- "The unconstrained optimizer put 100% in one stock, so I added caps and shrinkage." Real portfolios have mandates.
- "Max Sharpe promised a Sharpe of 2 on its training data and delivered far less on the next months." That gap is how to spot estimation error and an overfit backtest.
- "I backtested my VaR model with the Kupiec test, and the breach count matched the confidence level." This shows you validate models instead of just trusting them.
- "Language models are bad at numbers, so I didn't trust the model to check itself. Claude cites a fact ID for every number, then plain code checks each one." See docs/ASSISTANT.md for the measured effect.
- "In 2022, stocks and bonds fell together." Models fitted to calm periods miss this. Historical stress tests catch it.
