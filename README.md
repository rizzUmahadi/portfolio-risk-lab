# Portfolio Risk Lab

![CI](https://github.com/OWNER/REPO/actions/workflows/ci.yml/badge.svg)
![Python](https://img.shields.io/badge/python-3.10%2B-blue)
![License: MIT](https://img.shields.io/badge/license-MIT-green)

**Live demo:** _add your Streamlit Cloud link here_

![Risk dashboard](docs/img/risk-dashboard.png)

An Aladdin-style risk analytics tool in Python. You enter what you own, for example 40% Apple, 30% S&P 500 ETF and 30% Treasury bonds. The app answers three questions:

1. **How risky is this?** It shows volatility, beta, Sharpe, Sortino, correlations, max drawdown, and VaR (historical, parametric and Monte Carlo) with expected shortfall. It also shows which holding is responsible for how much of the risk and how risk changes over time. A **VaR backtest with the Kupiec test** checks whether the VaR model would have held up, and plain-English **key takeaways** flag concentration and tail risk.
2. **Is there a better mix?** It runs mean-variance optimization and risk parity with real-world constraints (weight caps, sector caps), works out rebalancing trades, and runs a walk-forward backtest with transaction costs.
3. **What happens in a crisis?** It replays 2008, the Covid crash and the 2022 rate hikes on today's holdings, and runs custom shocks such as "stocks −20%, rates +2pp" through a two-factor model.

Every result can be downloaded as a multi-sheet **Excel report**.

Built with **yfinance, pandas, NumPy, SciPy, cvxpy, Plotly and Streamlit**. The math lives in a small, tested library (`riskkit/`) that is separate from the UI.

## Quick start

```bash
git clone <your-repo-url> portfolio-risk && cd portfolio-risk
python -m venv .venv && source .venv/bin/activate      # Windows: .venv\Scripts\activate
pip install -r requirements.txt
streamlit run app.py
```

The app opens at http://localhost:8501. Prices come from Yahoo Finance and are cached on disk for 12 hours in `~/.cache/riskkit`. If you're offline, choose **Sample data** in the sidebar to use synthetic prices.

Run the tests:

```bash
pytest -q        # 52 tests: the math against known answers, plus end-to-end app smoke tests
ruff check .     # lint (also runs in GitHub Actions on every push)
```

## Project layout

```
app.py                 Streamlit UI: risk / optimizer / stress / methodology tabs
ui.py                  styling, number formatting and chart helpers
riskkit/
  data.py              yfinance download, disk cache, offline synthetic data
  risk.py              volatility, beta, correlation, drawdown, VaR/ES, risk contribution
  optimize.py          min variance, target vol, max Sharpe, risk parity, constraints, rebalancing
  backtest.py          walk-forward backtest with drift and transaction costs
  stress.py            historical crisis replay, factor betas, custom shock scenarios
  insights.py          rule-based plain-English takeaways
  report.py            Excel export
.github/workflows/     CI: lint + tests on Python 3.10 and 3.12
tests/                 pytest suite
docs/METHOD.md         formulas and caveats (also shown in the app's "Method notes" tab)
```

## What's calculated, and how

See **[docs/METHOD.md](docs/METHOD.md)** for every formula. The design choices most worth knowing:

- **Risk contribution** uses the Euler decomposition `RCᵢ = wᵢ(Σw)ᵢ/σ_p`, so contributions add up exactly to portfolio volatility.
- **Monte Carlo VaR** can use a Student-t distribution, because normal distributions understate crashes. The app shows historical, normal and simulated VaR side by side so you can see the gap.
- **Multi-day historical VaR** uses overlapping compounded windows of real returns rather than √time scaling.
- **Max Sharpe with sector caps** is found by scanning the constrained efficient frontier, because the usual convex trick breaks under those caps.
- **Risk parity** is solved as the convex problem `min ½wᵀΣw − Σbᵢ log wᵢ`, which also supports custom risk budgets.
- **The backtest is walk-forward.** The optimizer only sees data from before each rebalance date, and a unit test enforces this. Costs are charged on every trade, and an in-sample "cheat" line shows how much look-ahead bias inflates results.
- **VaR is validated, not just reported.** Rolling 1-day VaR uses only the previous 250 days and is compared with what happened next. The Kupiec proportion-of-failures test then checks whether the breach rate matches the confidence level, which is how banks backtest VaR.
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

![VaR backtest](docs/img/var-backtest.png)

_Screenshots use the built-in synthetic data mode._

## Deploy it (free)

1. Push this folder to a public GitHub repository.
2. Go to [share.streamlit.io](https://share.streamlit.io), click **Create app**, pick the repository, and set the main file to `app.py`.
3. Put the live link at the top of this README and on your resume, and replace `OWNER/REPO` in the CI badge.

## Talking points

- "A 10% position was 30% of the risk." Risk contribution shows where risk actually comes from, not where the money is.
- "The unconstrained optimizer put 100% in one stock, so I added caps and shrinkage." Real portfolios have mandates.
- "The in-sample backtest beat everything; the walk-forward version didn't." That's how to spot an overfit backtest.
- "I backtested my VaR model with the Kupiec test, and the breach count matched the confidence level." This shows you validate models instead of just trusting them.
- "In 2022, stocks and bonds fell together." Models fitted to calm periods miss this. Historical stress tests catch it.
