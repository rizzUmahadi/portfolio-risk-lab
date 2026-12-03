## How every number is calculated

All metrics use **simple daily returns** of adjusted close prices (dividends included), `r_t = P_t / P_{t-1} - 1`. "Annualised" means scaled by 252 trading days. The portfolio is assumed to hold its target weights every day.

### Risk dashboard

| Metric | Formula | What it tells you |
|---|---|---|
| **Volatility** | `std(daily portfolio returns) × √252` | How much the value typically swings in a year. 15% means a normal year lands within roughly ±15% of the average. |
| **Beta** | `Cov(portfolio, market) / Var(market)` | How strongly you move with the market. 1.2 means about 20% more movement than the market. |
| **Correlation** | Pearson correlation of daily returns | +1 means two holdings move together, 0 unrelated, −1 opposite. High correlations mean diversification isn't helping. |
| **Diversification ratio** | `Σ wᵢσᵢ / σ_portfolio` | 1.0 means no diversification benefit. Higher is better. |
| **Max drawdown** | `min(wealth / running peak − 1)` | The worst fall from a peak to a later low. The pain an investor would actually have felt. |
| **Historical VaR** | `−quantile(past returns, 5%)` | "On the worst 5% of past days, we lost at least this much." Uses no distribution assumption. Multi-day VaR uses overlapping compounded windows, not √time scaling. |
| **Parametric VaR** | `−(μ + σ·z₀.₀₅)` | The textbook bell-curve answer. Shown as a baseline: it usually understates real tail risk. |
| **Monte Carlo VaR** | Simulate N scenarios from the historical mean and covariance (normal or Student-t), compound over the horizon, take the 5% quantile | Can explore scenarios that never happened. Only as good as its assumed distribution. |
| **Expected shortfall (CVaR)** | Average loss on days worse than the VaR | Answers "when it's bad, how bad?" Regulators (Basel FRTB) moved from VaR to ES for this reason. |
| **Risk contribution** | `RCᵢ = wᵢ (Σw)ᵢ / σ_p`, and `Σ RCᵢ = σ_p` | Euler decomposition: which holding is responsible for how much of the volatility. A 10% position can be 30%+ of the risk. |

### Optimizer

- **Inputs.** Expected returns `μ` = average past return × 252; covariance `Σ` = sample covariance × 252, optionally *shrunk* toward its diagonal: `Σ* = (1−δ)Σ + δ·diag(Σ)`.
- **Minimum variance.** `min wᵀΣw` subject to `Σw = 1` and the caps.
- **Target volatility.** `max μᵀw` subject to `wᵀΣw ≤ σ²_target` and the caps (a convex second-order cone problem, solved with cvxpy).
- **Max Sharpe.** Found by tracing the constrained efficient frontier and picking the highest `μᵀw / σ`. (The standard convex reformulation doesn't hold under sector caps, so we scan.)
- **Risk parity.** Each holding contributes the same share of risk. Solved as the convex problem `min ½wᵀΣw − Σ bᵢ log wᵢ` (Spinu 2013), then rescaled. Custom risk budgets `bᵢ` are supported.
- **Constraints.** Long only, min/max weight per holding, and max weight per sector. Infeasible combinations (e.g. 3 assets with a 20% cap) are caught with a clear message.

### Rebalancer

Current weight = `shares × price / total value`. If any holding has drifted further than the tolerance band from its target, trade every holding back to target. Shares are rounded to whole numbers, and cost = `|trade value| × cost (bps)`. Turnover = `Σ|trades| / 2 / value`.

### Backtest

- **Walk-forward.** On each rebalance date the strategy sees only the previous 252 trading days, strictly before that date. A unit test checks this.
- **Drift.** Between rebalances, weights move with prices; they are not reset daily.
- **Costs.** Every trade, including the first purchase, pays `cost_bps` on the amount traded. The table shows the *cost drag*: CAGR with zero costs minus CAGR with costs.
- **In-sample comparison.** The dotted "cheat" line uses Max Sharpe weights computed on the *whole* backtest period. That is look-ahead bias, and the gap between it and the walk-forward line shows how much a naive backtest flatters itself.

### Stress tests

- **Historical replay.** Each holding's actual return from the start to the end of the crisis window is applied to today's weights. Windows: GFC (Oct 2007 to Mar 2009), Lehman (Sep to Nov 2008), 2011 downgrade, Q4 2018, Covid crash (Feb 19 to Mar 23 2020), 2022 rate hikes (Jan to Oct 2022).
- **Missing history.** If a holding didn't exist yet (e.g. an ETF launched in 2012), its move is estimated from its factor betas (below) and flagged as *proxied*.
- **Custom scenarios.** A two-factor model fitted by OLS on daily data: `rᵢ = a + β_eq · r_market + β_rate · Δyield₁₀ᵧ`. The scenario "stocks −20%, rates +2pp" maps to `β_eq × (−0.20) + β_rate × 2`. Any holding's move can be overridden by hand.

## Caveats worth saying out loud in an interview

1. **The past is a sample of one.** Every metric here is estimated from history. Volatility and correlations change by regime: correlations tend to jump toward 1 in a crisis, exactly when diversification is needed.
2. **VaR says nothing about the size of the tail.** A 5% VaR of $2,000 doesn't stop a 1-in-100 day from costing $10,000. That's why expected shortfall and stress tests are shown next to it.
3. **Normal distributions understate crashes.** Daily equity returns have fat tails. Compare the parametric VaR with the historical one, or switch the Monte Carlo to Student-t.
4. **Mean-variance is an "error maximiser".** Expected returns estimated from history are extremely noisy, and the optimizer leans hardest on the assets whose estimates are most overstated. Without constraints it often puts nearly everything in one asset (a unit test demonstrates this). Weight caps, sector caps, shrinkage, or ignoring expected returns entirely (minimum variance, risk parity) all reduce the damage.
5. **Backtests mislead.** They mislead through look-ahead bias (using information you wouldn't have had), overfitting (trying many settings and reporting the best), survivorship bias (today's tickers are the companies that survived), and ignoring costs, taxes and slippage. This app avoids look-ahead and charges costs, but it can't fix survivorship bias or your own parameter-tweaking.
6. **Stress tests are linear.** The custom-scenario model is first order. Options, credit spreads, liquidity and correlation breakdowns aren't modelled. Historical replays capture those effects, but only for crises that already happened.
7. **Data quality.** Yahoo Finance data is free and unofficial. It's fine for a portfolio project, but a production system would use a vendor feed with corporate-action handling.

## Model validation

**VaR backtest.** Each day, 1-day historical VaR is estimated from the previous 250 trading days only, then compared with the next day's actual return. A *breach* is a day that lost more than the VaR. At 95% confidence you expect breaches on about 5% of days.

**Kupiec proportion-of-failures test.** The likelihood ratio `LR = −2 ln[(1−p)^(n−x) p^x] + 2 ln[(1−x/n)^(n−x) (x/n)^x]` follows a χ² distribution with 1 degree of freedom under the null hypothesis that the true breach rate is `p`. A p-value below 0.05 means the model is miscalibrated: there are too many breaches (risk is underestimated) or too few (it is overestimated). This is the same idea as the Basel "traffic light" test banks use for their VaR models.
