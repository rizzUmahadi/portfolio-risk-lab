## How every number is calculated

All metrics use **simple daily returns** of adjusted close prices (dividends included), `r_t = P_t / P_{t-1} - 1`. "Annualised" means scaled by 252 trading days. The portfolio is assumed to hold its target weights every day (constant weights). Every VaR method uses this same assumption, so their numbers are directly comparable.

**Data cleaning.** Isolated missing quotes are carried forward for at most 3 days, and only inside each asset's own history: a newer asset is never back-filled. All statistics then use the days on which *every* holding has a price (complete-case). This keeps the covariance matrix internally consistent. If a young holding shortens the sample, the app says which one and by how much.

### Risk dashboard

| Metric | Formula | What it tells you |
|---|---|---|
| **Sharpe ratio** | `mean(r − r_f) / std(r) × √252`, with the annual risk-free rate converted to a daily rate | Return per unit of risk. Sortino is the same but divides by downside deviation only. |
| **Volatility** | `std(daily portfolio returns) × √252` | How much the value typically swings in a year. 15% means a normal year lands within roughly ±15% of the average. |
| **Beta** | `Cov(portfolio, market) / Var(market)` | How strongly you move with the market. 1.2 means about 20% more movement than the market. |
| **Correlation** | Pearson correlation of daily returns | +1 means two holdings move together, 0 unrelated, −1 opposite. High correlations mean diversification isn't helping. |
| **Diversification ratio** | `Σ wᵢσᵢ / σ_portfolio` | 1.0 means no diversification benefit. Higher is better. |
| **Max drawdown** | `min(wealth / running peak − 1)` | The worst fall from a peak to a later low. The pain an investor would actually have felt. |
| **Historical VaR** | `−quantile(past returns, 5%)` | "On the worst 5% of past days, we lost at least this much." Uses no distribution assumption. Multi-day VaR uses overlapping compounded windows, not √time scaling. |
| **Parametric VaR** | `−(μ + σ·z₀.₀₅)` | The textbook bell-curve answer. Shown as a baseline: it usually understates real tail risk. |
| **Monte Carlo VaR** | Simulate N scenarios of daily asset **log** returns from their historical mean and covariance (normal, or Student-t scaled to the same covariance). Convert with `eˣ − 1`, so no asset can lose more than 100%. Compound the constant-weight portfolio over the horizon and take the 5% quantile. A batch-means 95% confidence interval shows the simulation noise. | Can explore scenarios that never happened. Only as good as its assumed distribution. |
| **Bootstrap VaR** | Stationary block bootstrap (Politis & Romano 1994): build each scenario by stitching together blocks of *real* past days, with random block lengths averaging 5 days. Whole days are drawn, so cross-asset correlation is kept. | No distribution assumed. Keeps fat tails, skew and short-run volatility clustering. Can't produce a day worse than the worst one in the sample. |
| **Expected shortfall (CVaR)** | Average loss on days worse than the VaR | Answers "when it's bad, how bad?" Regulators (Basel FRTB) moved from VaR to ES for this reason. |
| **Factor risk** | Each holding is regressed (OLS) on two factors: market returns and daily changes in the 10-year Treasury yield. Model covariance `Σ = B Σ_f Bᵀ + D`. Portfolio exposure `b = Bᵀw`; factor k contributes `b_k (Σ_f b)_k` and stock-specific risk `Σ wᵢ² Dᵢᵢ`. The parts add up to total variance. | How much of the risk is "the market", how much is interest rates, and how much is specific to the names you picked (the part diversification removes). |
| **Risk contribution** | `RCᵢ = wᵢ (Σw)ᵢ / σ_p`, and `Σ RCᵢ = σ_p` | Euler decomposition: which holding is responsible for how much of the volatility. A 10% position can be 30%+ of the risk. |

### Optimizer

- **Inputs.** Expected returns `μ` = average past return × 252. Covariance `Σ` × 252 from one of three estimators:
  - **Ledoit-Wolf, constant correlation** (default; Ledoit & Wolf 2004, "Honey, I shrunk the sample covariance matrix"): shrinks the sample matrix toward a matrix with every pairwise correlation equal to the average, with the shrinkage amount chosen from the data to minimise expected estimation error.
  - **Ledoit-Wolf, identity** (Ledoit & Wolf 2004, JMVA): shrinks toward a scaled identity. Tested against scikit-learn's implementation to 1e-10.
  - **Sample with manual shrinkage**: `Σ* = (1−δ)Σ + δ·diag(Σ)` with δ chosen by the user.
- **Minimum variance.** `min wᵀΣw` subject to `Σw = 1` and the caps.
- **Target volatility.** `max μᵀw` subject to `wᵀΣw ≤ σ²_target` and the caps (a convex second-order cone problem, solved with cvxpy).
- **Max Sharpe.** The standard convex reformulation doesn't hold under sector caps, so it scans the constrained efficient frontier, then refines between the best point's neighbours with a bounded scalar search. The refinement is exact: the frontier's volatility is convex in the target return, so the Sharpe ratio along it has a single peak. A unit test matches the closed-form tangency portfolio to 1e-6.
- **Risk parity.** Each holding contributes the same share of risk. Solved as the convex problem `min ½wᵀΣw − Σ bᵢ log wᵢ` (Spinu 2013), then rescaled, using cyclical coordinate descent (Griveau-Billion, Richard & Roncalli 2013). Each coordinate step solves a quadratic exactly, so it converges even when assets have wildly different volatilities (T-bills next to single stocks), where a generic solver failed. Custom risk budgets `bᵢ` are supported. If weight or sector caps make exact parity impossible, it finds the feasible portfolio whose risk shares are closest to the budgets (least squares with SLSQP), then projects it exactly onto the constraints. The app reports the remaining gap.
- **Hierarchical risk parity** (López de Prado 2016). Cluster assets by correlation distance `√((1−ρ)/2)`, reorder, then split the list in halves recursively, giving each half weight in inverse proportion to its variance. It never inverts `Σ`, so it stays stable when assets are highly correlated. HRP has no notion of caps, so the result is projected onto the nearest portfolio (least squares) that satisfies them.
- **Minimum CVaR** (Rockafellar & Uryasev 2000). Minimise the average loss on the worst α of historical days. With scenarios `r_s` this is the linear programme `min z + 1/(αS) Σ u_s` subject to `u_s ≥ −r_sᵀw − z`, `u_s ≥ 0`. Unlike variance, it ignores upside swings and only looks at the tail.
- **Black-Litterman** (Black & Litterman 1992; He & Litterman 1999). The prior `π = r_f + δΣw_ref` is the set of returns that makes a reference portfolio optimal. We use your current mix, since market-cap weights aren't available for an arbitrary list of tickers. Views `Pμ = Q` (absolute, or "A beats B by x%") are blended in with `μ = π + τΣPᵀ(PτΣPᵀ + Ω)⁻¹(Q − Pπ)`, `τ = 0.05`. Each view's uncertainty comes from its confidence c: `Ω_kk = (1−c)/c · (PτΣPᵀ)_kk`, so 100% confidence makes the view hold exactly and 50% weighs it equally with the prior. The posterior then goes into Max Sharpe.
- **Turnover limit.** `½ Σ|wᵢ − w_currentᵢ| ≤ cap`, added as a convex constraint, so the optimizer finds the best portfolio within reach rather than trimming a solution afterwards.
- **Constraints.** Long only, min/max weight per holding, and max weight per sector. Infeasible combinations (e.g. 3 assets with a 20% cap) are caught with a clear message.

### Rebalancer

Current weight = `shares × price / total value`. If any holding has drifted further than the tolerance band from its target, trade every holding back to target. Cost = `|trade value| × cost (bps)`. Turnover = `Σ|trades| / 2 / value`.

Guarantees (tested on 200 random portfolios):
- **Costs are funded inside the portfolio.** The amount reinvested is `total − costs`, solved as a fixed point, so trades plus costs always fit.
- **Cash never goes negative.** With whole shares, buys are rounded down. If rounding still leaves a shortfall, the most overweight buy is trimmed one share at a time.
- **No short positions.** A sell can never exceed the shares held.

### Backtest

- **Walk-forward.** On each rebalance date the strategy sees exactly the previous 252 trading days, strictly before that date. If there isn't enough history for a full training window, the backtest stops with an error rather than silently training on less. Unit tests check both rules.
- **Same constraints everywhere.** Weight and sector caps apply to every optimizing strategy, including risk parity.
- **Strategies.** Fixed weights, equal weight, minimum variance, risk parity, HRP, minimum CVaR, Max Sharpe and target volatility, each re-estimated on its own trailing window with the covariance estimator selected above.
- **Turnover cap.** If moving all the way to the new target would trade more than the cap, the portfolio moves only part of the way: `w + k(target − w)` with k set so turnover equals the cap. It cuts costs at the price of lagging the model.
- **Drift.** Between rebalances, weights move with prices; they are not reset daily.
- **Costs.** Every trade, including the first purchase, pays `cost_bps` on the amount traded. The table shows the *cost drag*: CAGR with zero costs minus CAGR with costs.
- **Hindsight comparison.** The dotted line is the best *fixed* mix (Max Sharpe) estimated on exactly the test period, which is look-ahead bias on purpose. It shows what a naive backtest would claim.
- **Promised vs delivered.** Each time an optimizer runs, the Sharpe ratio it expects on its own training window is recorded. The table shows the average of these next to the Sharpe it actually delivered on the following, unseen months. The gap is estimation error and overfitting.

### Liquidity

- **ADV** = average daily traded value (price × shares) over the last 60 trading days.
- **Days to liquidate** = position ÷ (participation × ADV). Participation is the share of each day's volume you're willing to be (default 20%). Selling more than that moves the price against you.
- **Market impact** uses the square-root law, `cost ≈ Y · σ_daily · √(Q / ADV)` with Y = 1 (Torre 1997; Almgren et al. 2005; Tóth et al. 2011). It is an empirical regularity that holds across markets but is only accurate to about a factor of two, so the app labels the result as an estimate. Spread and fees are not included.
- Liquidity depends on size, so the app lets you scale the portfolio (try $1bn) without changing anything else.

### Volatility forecasting

Every model forecasts tomorrow's variance using only data up to today's close. Fitted models are re-estimated every 63 trading days on all earlier data (expanding window), starting after 750 days.

| Model | How it forecasts |
|---|---|
| Long-run average | Sample variance of all past returns (naive baseline) |
| Rolling 63-day | Sample variance of the last quarter (naive baseline) |
| EWMA | RiskMetrics, `h_t = 0.94 h_{t−1} + 0.06 r²_{t−1}`. The industry baseline every other model is compared with. |
| GARCH(1,1) | `h_t = ω + α ε²_{t−1} + β h_{t−1}` (Bollerslev 1986), fitted by Gaussian quasi-maximum likelihood with `α + β < 1`. Matches the `arch` package's estimates to 1e-3. |
| HAR | Corsi (2009): least-squares regression of tomorrow's squared return on today's, the last week's and the last month's average. |
| Gradient boosting | scikit-learn trees on lagged log squared returns, 5/22/63-day realised variance, recent returns (falls raise volatility more than rises) and the EWMA level. Fitted to log squared returns, then converted back with Duan's smearing factor so the forecast is a mean, not a median. |

**Scoring.** The true variance is never observed, so forecasts are scored against the squared return, which is noisy but unbiased. Patton (2011) shows that only some loss functions still rank models correctly with a noisy proxy. MSE and **QLIKE** (`proxy/h + log h`) do. QLIKE is the main score because it penalises under-forecasting risk more than over-forecasting.

**Diebold-Mariano test** (1995). Is a model's lower loss real or luck? `DM = mean(d) / √(LRV/n)` with `d_t` the loss difference against EWMA and a Newey-West long-run variance (5 lags). p < 0.05 means the difference is significant.

**No look-ahead.** A unit test multiplies all returns after a date by 5 and checks that every forecast made before that date is bit-for-bit unchanged.

Typical finding on real data: GARCH and HAR beat EWMA modestly, and gradient boosting doesn't beat them. Daily squared returns are mostly noise, so flexible models have little extra signal to find. The app reports whatever the test says, including "no significant difference".

### Market regimes

A Gaussian **hidden Markov model** (Hamilton 1989) with 2 or 3 states. Each state has its own mean and volatility, and the market switches between states with fixed daily probabilities. It is fitted by the EM (Baum-Welch) algorithm with scaled forward-backward passes and several starting points, and matches `hmmlearn`'s likelihood.

- **Filtered** probability `P(state_t | returns up to t)` is what you could have known that day. The "today" figure uses it.
- **Smoothed** probability `P(state_t | all returns)` uses the future. It's used only to describe what each regime looked like, and is labelled as hindsight.
- **Walk-forward filtered** probabilities re-fit the model once a year on past data only. The chart puts them next to the hindsight line, so you can see how much later a real-time model notices a crisis.
- **Expected duration** of a regime is `1 / (1 − p_stay)`.

### Stress tests

- **Historical replay.** Each holding's actual return from the start to the end of the crisis window is applied to today's weights. Windows: GFC (Oct 2007 to Mar 2009), Lehman (Sep to Nov 2008), 2011 downgrade, Q4 2018, Covid crash (Feb 19 to Mar 23 2020), 2022 rate hikes (Jan to Oct 2022).
- **Missing history.** If a holding didn't exist yet (e.g. an ETF launched in 2012), its move is estimated from its factor betas (below) and flagged as *proxied*.
- **Custom scenarios.** A two-factor model fitted by OLS on daily data: `rᵢ = a + β_eq · r_market + β_rate · Δyield₁₀ᵧ`. The scenario "stocks −20%, rates +2pp" maps to `β_eq × (−0.20) + β_rate × 2`. Any holding's move can be overridden by hand.

### Limit monitoring (API)

Each configured limit gets one of three statuses:

| Status | Meaning |
|---|---|
| ok | The value was measured and is within the limit. |
| breach | The value was measured and is above the limit. |
| unavailable | The value is missing, NaN or infinite, or failed to compute (the reason is stored). |

The portfolio's status is the worst of its checks: breach, then unavailable, then ok. A comparison with NaN is always False, so a naive `value > limit` would report a missing measurement as safe. The inability to measure risk is not evidence that there is none. In production mode the age of the data is itself a check: live prices more than 4 business days old count as a breach of the freshness limit. Every attempt is stored, including ones that could not run at all.

## Caveats worth saying out loud in an interview

1. **The past is a sample of one.** Every metric here is estimated from history. Volatility and correlations change by regime: correlations tend to jump toward 1 in a crisis, exactly when diversification is needed.
2. **VaR says nothing about the size of the tail.** A 5% VaR of $2,000 doesn't stop a 1-in-100 day from costing $10,000. That's why expected shortfall and stress tests are shown next to it.
3. **Normal distributions understate crashes.** Daily equity returns have fat tails. Compare the parametric VaR with the historical one, or switch the Monte Carlo to Student-t.
4. **Mean-variance is an "error maximiser".** Expected returns estimated from history are extremely noisy, and the optimizer leans hardest on the assets whose estimates are most overstated. Without constraints it often puts nearly everything in one asset (a unit test demonstrates this). Weight caps, sector caps, shrinkage, or ignoring expected returns entirely (minimum variance, risk parity) all reduce the damage.
5. **Backtests mislead.** They mislead through look-ahead bias (using information you wouldn't have had), overfitting (trying many settings and reporting the best), survivorship bias (today's tickers are the companies that survived), and ignoring costs, taxes and slippage. This app avoids look-ahead and charges costs, but it can't fix survivorship bias or your own parameter-tweaking.
6. **Liquidity numbers are estimates.** The square-root impact law is accurate to about a factor of two, and volume in a crisis can be a fraction of its 60-day average, exactly when you'd need to sell.
7. **Stress tests are linear.** The custom-scenario model is first order. Options, credit spreads, liquidity and correlation breakdowns aren't modelled. Historical replays capture those effects, but only for crises that already happened.
8. **Data quality.** Yahoo Finance data is free and unofficial. It's fine for a portfolio project, but a production system would use a vendor feed with corporate-action handling.

## Model validation

**VaR backtest.** Each day, four models forecast the next day's 1-day VaR using only past data:

| Model | Forecast |
|---|---|
| Historical | Empirical quantile of the last 250 days |
| Normal | Rolling mean and standard deviation, normal quantile |
| Student-t (5 df) | Same moments, t quantile scaled to unit variance. This is the Monte Carlo engine's distribution, evaluated exactly so the test isn't blurred by simulation noise. |
| EWMA (RiskMetrics) | Exponentially weighted variance, λ = 0.94, normal quantile. It reacts quickly to volatility changes. |

A *breach* is a day that lost more than the forecast. Every model is scored on exactly the same days.

**Kupiec (1995) unconditional coverage.** `LR_uc = −2 ln[(1−p)^(n−x) p^x] + 2 ln[(1−x/n)^(n−x) (x/n)^x] ~ χ²(1)`. It tests whether the breach rate equals `p`.

**Christoffersen (1998) independence.** This test fits a two-state Markov chain to the breach sequence and checks whether a breach today makes one tomorrow more likely. A model can have the right *number* of breaches and still fail here, because breaches bunched together mean the model reacts too slowly to new volatility. **Conditional coverage** combines the two tests: `LR_cc = LR_uc + LR_ind ~ χ²(2)`.

A p-value below 0.05 rejects the model. These are the same ideas behind the Basel "traffic light" framework banks use for their VaR models.

Note: at 95% confidence a unit-variance Student-t quantile (−1.56) is actually *smaller* than the normal one (−1.64). Fat-tailed distributions have thinner "shoulders", so they only predict bigger losses further out, at 99% and beyond. The backtest makes this visible.

## Testing

- **Unit tests** compare the maths with known closed-form answers or reference implementations: inverse-variance weights, the closed-form tangency portfolio, the Euler decomposition summing to volatility, Kupiec p-values, Ledoit-Wolf against scikit-learn, the Rockafellar-Uryasev LP against a brute-force CVaR, Black-Litterman limits (no views gives the prior, a certain view holds exactly), and the √size scaling of market impact.
- **Property tests** check that the rebalancer keeps its invariants on 200 random portfolios.
- **Regression test** compares headline numbers on a frozen price file (`tests/fixtures/prices.csv`) with stored golden values, so a refactor can't change results silently.
- **Leakage tests** perturb future data and check that forecasts and filtered regime probabilities for earlier days don't change.
- **Reference tests** compare GARCH with the `arch` package and the hidden Markov model with `hmmlearn`.
- **App smoke tests** run the whole Streamlit app headlessly for every template portfolio.
- **CI** runs lint and tests on Python 3.10, 3.11 and 3.13, using both pinned and latest-compatible dependencies.
