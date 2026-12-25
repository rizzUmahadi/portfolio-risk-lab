# Changelog

## 2.4.0 (2026-12-24): live prices

- **Live tab**: today's gain or loss in dollars and percent, live prices for each holding, 15 world markets and headlines. The page redraws every second; every price shows its age, and the page says when the US market is closed. After-hours prices are shown separately and never counted in today's change.
- **Two sources** (`riskkit/live.py`): Yahoo Finance's stream on your own computer (no key, personal use only), and on a public deployment (`RISKKIT_PUBLIC=1`) each visitor's own free Finnhub key, kept in that visitor's session only. If the stream drops, prices are polled instead and the page says so. Background threads stop 90 seconds after the last reader leaves.
- **Ask the Lab knows about today**: the same numbers join the fact sheet, so "How much did I lose today?" gets a checked answer. The three frozen eval fact sheets and the eval prompt are unchanged.
- The Live tab is left out of the in-browser build (`docs/app`), which has no streaming sockets. `yfinance>=1.0` and `websockets` are now explicit requirements.

## 2.3.0 (2026-12-17): Ask the Lab assistant and its eval

- **Ask the Lab**: a Claude-powered assistant that answers only from numbers the app has already calculated. `riskkit/assistant/` turns the risk results into numbered facts, asks Claude (default Claude Haiku 5.5) to cite a fact ID after every number, and checks every number with code. Anything it can't verify is retried once with the checker's findings, then shown with a warning, never hidden.
- **`POST /ask`** uses the existing API keys, ownership, rate limits (8 units per call) and job pool; also available as a background job. Claude API errors return 503. Settings: `RISKKIT_ASK_MODEL`, `RISKKIT_ASK_EFFORT`; the key comes from `ANTHROPIC_API_KEY` (or `ant auth login`) and is never stored.
- **Ask the Lab tab** in the Streamlit app. Left out of the in-browser build (`docs/app`) because a browser can't keep an API key secret; a test checks it.
- **Eval set** (`evals/`): 50 frozen questions (20 lookups, 12 comparisons, 8 explanations, 10 traps) on three portfolios frozen to JSON. `python evals/run_eval.py` reports answer accuracy, citation precision and recall, hallucination rate, trap handling and over-refusal, saves the raw answers, a failures file and a chart; `--ablation` compares a plain prompt (A), the cited prompt (B) and cited plus checker (C). Results are pending the first run with an API key; see `docs/ASSISTANT.md`.
- **Free local option**: any model written as `ollama:<name>` (for example `ollama:llama3.1:8b`) runs through a local Ollama server with no API key, in the eval runner, `POST /ask` (`RISKKIT_ASK_MODEL`) and the Ask tab. Claude stays the default.
- **Google Gemini option**: model names starting with `gemini-` (for example `gemini-3.8-flash`, which has a free tier) use the official `google-genai` SDK with `GEMINI_API_KEY`. Rate-limit errors are retried; if the quota runs out the eval saves partial results marked incomplete. New `--sleep` flag paces calls.
- **Visitors bring their own AI**: the Ask tab lets a visitor choose Claude, Gemini or OpenAI (`openai:<model>`, Responses API, `store=False`), type a model name and paste their own key. The key lives only in that browser session, is never cached, saved, logged or put in a URL, is scrubbed from error messages, and can be forgotten with one click. `RISKKIT_PUBLIC=1` hides the server's own models and keys for a public deployment. The model SDKs are now in `requirements.txt` so Streamlit Community Cloud installs them.
- **Fix: the Ask tab could sit on "Asking the AI…" for minutes.** On a rate-limit error, the Gemini SDK's own hidden retries (5 attempts, up to 60 s apart) stacked on top of ours. Clients used while a person waits (the Ask tab and `POST /ask`) now have a 40-second timeout and no retries, and show a clear error (quota, unknown model, timeout) instead. The eval runner keeps the patient settings. The default Gemini model is now `gemini-3.8-flash`, a free-tier model aimed at high volume.
- `api.engine.risk_metrics` now builds its response with the shared `risk_payload()`; the output is unchanged (the golden API tests pass untouched).
- `anthropic` added to `requirements-api.txt` and the lock file. Tests never call Claude: they use a fake client.

## 2.2.0 (2026-12-17): faster CI

- CI installs dependencies with uv from a wheel cache saved in the GitHub Actions cache (keyed on the requirements files and Python version), instead of pip.
- Tests run in parallel with pytest-xdist (`pytest -n auto`). Each worker is limited to one BLAS/OpenMP thread (`tests/conftest.py` and the CI environment); without that, four workers each starting four math threads made the parallel run about twice as slow as the serial one.
- Local measurements (4-CPU sandbox, median of 3): test suite 5 min 1 s serial to 1 min 57 s parallel; dependency install with a warm cache 12-15 s (pip) to under 1 s (uv). Method and how to read the real GitHub Actions numbers: `docs/CI.md`.
- `pytest-xdist` added to `requirements.txt` and the lock file. No test changes were needed: tests already use `tmp_path` for the SQLite database, heartbeat file and research output.

## 2.1.0 (2026-12-14): in-browser demo and project page

- `docs/` is now a GitHub Pages site: a project page (`docs/index.html`) and the full app running in the visitor's browser (`docs/app/`, Streamlit on Pyodide via stlite, synthetic prices).
- The optimizers can run without cvxpy: a SciPy backend (HiGHS for linear programmes, SLSQP for quadratic ones) is used when cvxpy isn't installed or `RISKKIT_SOLVER=scipy`. New tests pin it to the cvxpy results within 1e-4.
- `scripts/build_web_app.py` copies the app into `docs/app/src/`; a test fails if the copy is stale.
- Fix: dollar amounts in Markdown sentences are escaped, so two of them in one line are no longer rendered as LaTeX.

## 2.0.0 (2026-12-13): real-data results

- The pre-registered study was run on live market data (2007-12-04 to 2026-12-11, 4,786 days) with every setting unchanged. Results are committed in `research/results/live/` and written up against the hypotheses in `docs/RESEARCH.md`; the Research tab now shows them.
- Headline: no volatility or regime overlay beat its exposure-matched control. Their lower tail risk came from holding more cash, not timing. This negative result is reported as found.
- New `research/supplementary.py` (clearly marked as not pre-registered): S&P 500 reference, VaR backtests and volatility forecast accuracy on the same data, using library defaults only.
- No changes to the analytics code: the live results were generated by riskkit 1.6.0 and are identical under 2.0.0.

## 1.6.0 (2026-12-12): research study

- New `research/` package: a pre-registered, walk-forward study of whether volatility targeting (EWMA, GARCH, gradient boosting) and an HMM regime overlay reduce drawdowns and tail risk after costs, compared with five static allocations.
- Each overlay is also compared with an exposure-matched control, so a result can't come from simply holding more cash. Tests use a paired stationary block bootstrap with Holm correction.
- `python -m research.run` writes the tables, equity curves and a generated `REPORT.md`; a new **Research** tab displays them. The plan and every fixed setting are in `docs/RESEARCH.md`, written before any real-data run.
- Real-data results are pending: this environment can't reach market data, so they will be produced on a machine that can. The committed results are from synthetic data and are labelled as such everywhere.
- HMM: expected duration of a state that never exits is now reported as infinite without a warning.

## 1.5.0 (2026-12-12): reliability and security

Fixes from a second external review, each with a test:

- **An unmeasurable risk was reported as "ok".** `value > limit` is False when the value is NaN. Checks now have three states (ok, breach, unavailable); a metric that is missing, not finite or fails to compute is unavailable, with the reason, and the other checks still run. The overall status is the worst one. A check with no limits configured is unavailable, not ok.
- **The API could silently use synthetic prices.** It now has a production mode (default: real data or a 503 error, never a fallback) and a demo mode (synthetic data allowed, every result labelled). Monitored portfolios must use live data in production. Live data more than 4 business days old is flagged as stale.
- **No authentication.** API keys, stored as SHA-256 hashes, with `python -m api.admin create-key / revoke`. Saved portfolios belong to their owner; other owners get 404. An audit log records denied requests, changes and checks.
- **No load control.** Per-key rate limiting (429 + Retry-After) and one bounded worker pool for all heavy calculations, with a queue cap (503). New `/jobs` endpoints run any calculation in the background.
- **Failed monitoring checks were not recorded.** Every attempt is now stored, including errors. The monitor exits 0 / 1 (breach) / 2 (incomplete).
- **Infinite weights were accepted.** NaN and infinity are rejected everywhere in the API. Found while testing this: FastAPI's default 422 response echoed the infinite value back and crashed with a 500; errors are now reported without the echo.
- **Forecasts ignored the lookback silently.** They still default to all shared history (GARCH and HMMs need years), but `history_years` now sets the window and every response reports the window used.
- **The monitor container inherited the web health check** and would show as unhealthy. Each service now has its own check; the monitor's is a heartbeat file written after every run.
- Databases from 1.4 are migrated in place.

## 1.4.0 (2026-12-03): API, Docker and monitoring

- **FastAPI service** (`api/`): `/risk`, `/optimize` (all seven methods), `/stress`, `/forecast/volatility`, `/regimes`. Inputs are validated with pydantic; bad inputs return 422 with a plain message. Interactive docs at `/docs`. The API calls the same `riskkit` functions as the app, and a test checks that its numbers match the library exactly.
- **Monitoring**: save portfolios with risk limits (volatility, VaR, drawdown, beta, largest risk share, GARCH forecast volatility, stressed regime). `POST /portfolios/{id}/check` evaluates them and records the result; `/history` lists past checks. `python -m api.monitor` checks every saved portfolio and exits with code 1 on any breach, for cron or CI. Storage is SQLite.
- **Docker**: one image, with `docker compose up` starting the app, the API and a daily monitor job. It runs as a non-root user with a health check. CI builds the image and calls the API inside it.
- The lock file now includes the API packages.

## 1.3.0 (2026-12-03): forecasting and regimes

- New **Forecasts & regimes** tab.
- **Volatility forecasting**: long-run, rolling, EWMA, GARCH(1,1), HAR and gradient boosting, all walk-forward with quarterly re-fits. Scored out of sample with QLIKE and MSE; Diebold-Mariano tests against EWMA. Next-day forecast from every model, GARCH long-run level and shock half-life.
- **Regimes**: Gaussian hidden Markov model with 2 or 3 states. Today's regime uses filtered probabilities only. Regime statistics (volatility, VaR, average correlation), transition matrix and expected durations. A walk-forward chart compares what was knowable in real time with hindsight.
- GARCH is fitted in-house and matches the `arch` package. The HMM is in-house and matches `hmmlearn`'s likelihood. Both reference packages are test-only dependencies.
- Leakage tests: changing future returns leaves every earlier forecast and filtered probability unchanged.
- The Excel report adds next-day forecasts, the forecast evaluation and regime statistics.

## 1.2.0 (2026-12-03): quant extensions

New methods, each tested against a closed form, a reference implementation or a brute-force answer:

- **Covariance**: Ledoit-Wolf shrinkage toward identity (matches scikit-learn) and toward constant correlation. Constant-correlation Ledoit-Wolf is now the default estimator.
- **Optimizers**: hierarchical risk parity, minimum CVaR (Rockafellar-Uryasev LP), Black-Litterman with confidence-weighted views, and a turnover limit against current weights. All honour weight and sector caps.
- **Monte Carlo**: stationary block bootstrap of real days, as a third distribution next to normal and Student-t.
- **Factor risk**: variance split into market, rates and stock-specific parts.
- **Liquidity**: days to liquidate at a chosen share of volume, and square-root market impact.
- **Backtest**: HRP and minimum CVaR strategies, a turnover cap per rebalance, and the selected covariance estimator.

Accuracy fixes found while building this:

- **Max Sharpe** was the best point on a 40-point grid. It is now refined to the exact peak (matches the closed-form tangency portfolio to 1e-6).
- **Risk parity** could fail to converge when a very low-volatility asset (a T-bill fund) sat next to stocks. The solver is now cyclical coordinate descent, which doesn't depend on scale.
- **Constrained risk parity** could return weights summing to 0.99999, which then breached a cap by 0.001% after renormalising. The projection step now checks the sum too.
- **Sample data**: the synthetic 10-year yield could drift to its floor and stop moving, leaving no rate moves for the factor model or the rate stress tests. It is now mean-reverting.

## 1.1.0 (2026-12-03): correctness release

Fixes from an external code review, each with a regression test:

- **Rebalancer** could leave negative cash after costs and share rounding. Costs are now funded inside the portfolio, buys round down, the most overweight buys are trimmed if needed, and sells never exceed holdings. Property-tested on 200 random portfolios.
- **Monte Carlo VaR** used buy-and-hold over the horizon while historical VaR used constant weights. Both now use constant weights.
- **Monte Carlo VaR** simulated simple returns, so an asset could lose more than 100%. It now simulates log returns.
- **Risk parity** ignored weight and sector caps. It now honours them (closest feasible risk parity) in the optimizer and the backtest.
- **Backtest** silently trained on a shorter window when history was short. It now refuses to run without a full training window.
- **VaR validation** covered only the historical model. It now covers historical, normal, Student-t and EWMA, and adds the Christoffersen independence and conditional-coverage tests.
- **Data**: isolated missing quotes are forward-filled (max 3 days, never before an asset's first price). The app now explains when a young holding shortens the sample.
- **Sharpe and Sortino** now use the standard definition (mean daily excess return over std, × √252).
- **Backtest table** now shows the optimizer's *promised* Sharpe next to the Sharpe it delivered out of sample. The old "in-sample cheat" line was estimated on a different period than it was tested on. It is now the best fixed mix in hindsight over exactly the test period.
- Monte Carlo VaR reports a 95% confidence interval for simulation noise.

Engineering:
- `app.py` split into `views/` modules (one per tab).
- `requirements-lock.txt` pins exact versions; CI tests Python 3.10, 3.11 and 3.13.
- Golden-value regression test on a frozen price file.

## 1.0.0 (2026-12-03)

- First release: risk dashboard, optimizer, rebalancer, backtest, stress tests.
