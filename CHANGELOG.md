# Changelog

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
