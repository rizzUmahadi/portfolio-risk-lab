# Changelog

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
