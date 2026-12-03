# Changelog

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
