"""Portfolio construction: mean-variance, risk parity, and rebalancing trades.

All inputs are annualised: `mu` is expected annual return per asset and `cov`
is the annual covariance matrix (daily cov * 252).
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass, field

import cvxpy as cp
import numpy as np
import pandas as pd
from scipy.optimize import minimize

TRADING_DAYS = 252


# --------------------------------------------------------------- estimation

def estimate_inputs(returns: pd.DataFrame, shrinkage: float = 0.0,
                    mu_method: str = "historical") -> tuple[pd.Series, pd.DataFrame]:
    """Annualised expected returns and covariance from daily returns.

    shrinkage in [0, 1] blends the sample covariance toward its diagonal
    (i.e. toward "no correlation"), which makes the optimizer less likely to
    bet heavily on noisy correlation estimates.

    mu_method:
      "historical" - average past return (very noisy; the main reason
                     mean-variance portfolios look great in-sample and disappoint)
      "equal"      - same expected return for every asset, so only risk matters
    """
    sample = returns.cov() * TRADING_DAYS
    target = pd.DataFrame(np.diag(np.diag(sample)), index=sample.index, columns=sample.columns)
    cov = (1 - shrinkage) * sample + shrinkage * target
    if mu_method == "historical":
        mu = returns.mean() * TRADING_DAYS
    elif mu_method == "equal":
        mu = pd.Series(float((returns.mean() * TRADING_DAYS).mean()), index=returns.columns)
    else:
        raise ValueError("mu_method must be 'historical' or 'equal'")
    return mu, cov


# -------------------------------------------------------------- constraints

@dataclass
class Constraints:
    min_weight: float = 0.0              # 0 = long only
    max_weight: float = 1.0              # e.g. 0.10 = "no position above 10%"
    sector_caps: dict[str, float] = field(default_factory=dict)  # {"Tech": 0.30}
    sectors: dict[str, str] = field(default_factory=dict)        # {"AAPL": "Tech"}

    def check_feasible(self, n_assets: int) -> None:
        if self.max_weight * n_assets < 1 - 1e-9:
            raise ValueError(
                f"Infeasible: {n_assets} assets x max {self.max_weight:.0%} each "
                f"can't add up to 100%. Raise the cap or add assets.")
        if self.min_weight * n_assets > 1 + 1e-9:
            raise ValueError("Infeasible: minimum weights add up to more than 100%.")


def _cvx_constraints(w: cp.Variable, tickers: list[str], cons: Constraints) -> list:
    out = [cp.sum(w) == 1, w >= cons.min_weight, w <= cons.max_weight]
    for sector, cap in cons.sector_caps.items():
        idx = [i for i, t in enumerate(tickers) if cons.sectors.get(t) == sector]
        if idx:
            out.append(cp.sum(w[idx]) <= cap)
    return out


def _solve(problem: cp.Problem) -> None:
    with warnings.catch_warnings():
        # "optimal_inaccurate" is accepted below; no need to warn the user about it
        warnings.filterwarnings("ignore", message="Solution may be inaccurate")
        try:
            problem.solve(solver=cp.CLARABEL)
        except cp.error.SolverError:
            problem.solve(solver=cp.SCS)
    if problem.status not in ("optimal", "optimal_inaccurate"):
        raise ValueError(f"Optimizer could not find a solution ({problem.status}). "
                         "The constraints may be infeasible.")


def _clean(w: np.ndarray, tickers: list[str]) -> pd.Series:
    w = np.where(np.abs(w) < 1e-6, 0.0, w)
    return pd.Series(w / w.sum(), index=tickers)


# ----------------------------------------------------------- mean-variance

def min_variance(cov: pd.DataFrame, cons: Constraints | None = None) -> pd.Series:
    cons = cons or Constraints()
    tickers = list(cov.index)
    cons.check_feasible(len(tickers))
    w = cp.Variable(len(tickers))
    sigma = cp.psd_wrap(cov.to_numpy())
    _solve(cp.Problem(cp.Minimize(cp.quad_form(w, sigma)), _cvx_constraints(w, tickers, cons)))
    return _clean(w.value, tickers)


def max_return_for_vol(mu: pd.Series, cov: pd.DataFrame, target_vol: float,
                       cons: Constraints | None = None) -> pd.Series:
    """Highest expected return with portfolio volatility <= target_vol."""
    cons = cons or Constraints()
    tickers = list(cov.index)
    cons.check_feasible(len(tickers))
    w = cp.Variable(len(tickers))
    sigma = cp.psd_wrap(cov.to_numpy())
    constraints = _cvx_constraints(w, tickers, cons) + [cp.quad_form(w, sigma) <= target_vol ** 2]
    _solve(cp.Problem(cp.Maximize(mu.reindex(tickers).to_numpy() @ w), constraints))
    return _clean(w.value, tickers)


def min_variance_for_return(mu: pd.Series, cov: pd.DataFrame, target_return: float,
                            cons: Constraints | None = None) -> pd.Series:
    cons = cons or Constraints()
    tickers = list(cov.index)
    w = cp.Variable(len(tickers))
    sigma = cp.psd_wrap(cov.to_numpy())
    constraints = _cvx_constraints(w, tickers, cons) + [mu.reindex(tickers).to_numpy() @ w >= target_return]
    _solve(cp.Problem(cp.Minimize(cp.quad_form(w, sigma)), constraints))
    return _clean(w.value, tickers)


def portfolio_stats(w: pd.Series, mu: pd.Series, cov: pd.DataFrame, rf: float = 0.0) -> dict:
    wv = w.reindex(cov.index).to_numpy()
    ret = float(mu.reindex(cov.index).to_numpy() @ wv)
    vol = float(np.sqrt(wv @ cov.to_numpy() @ wv))
    return {"return": ret, "vol": vol, "sharpe": (ret - rf) / vol if vol > 0 else np.nan}


def efficient_frontier(mu: pd.Series, cov: pd.DataFrame, cons: Constraints | None = None,
                       n_points: int = 30) -> pd.DataFrame:
    """Trace the frontier from the min-variance portfolio to the max-return one."""
    cons = cons or Constraints()
    tickers = list(cov.index)
    w_min = min_variance(cov, cons)
    r_min = portfolio_stats(w_min, mu, cov)["return"]

    # max achievable return under the constraints (an LP)
    w = cp.Variable(len(tickers))
    _solve(cp.Problem(cp.Maximize(mu.reindex(tickers).to_numpy() @ w),
                      _cvx_constraints(w, tickers, cons)))
    r_max = float(mu.reindex(tickers).to_numpy() @ w.value)

    rows = []
    for target in np.linspace(r_min, r_max, n_points):
        try:
            wt = min_variance_for_return(mu, cov, target, cons)
        except ValueError:
            continue
        s = portfolio_stats(wt, mu, cov)
        rows.append({**s, "weights": wt})
    return pd.DataFrame(rows)


def max_sharpe(mu: pd.Series, cov: pd.DataFrame, cons: Constraints | None = None,
               rf: float = 0.0, n_points: int = 40) -> pd.Series:
    """Tangency portfolio, found by scanning the constrained efficient frontier.

    (The usual convex trick for max-Sharpe breaks with sector caps, so we scan.)
    """
    frontier = efficient_frontier(mu, cov, cons, n_points)
    sharpe = (frontier["return"] - rf) / frontier["vol"]
    return frontier.loc[sharpe.idxmax(), "weights"]


# -------------------------------------------------------------- risk parity

def _risk_parity_unconstrained(c: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Spinu (2013): min 0.5 w'Cw - sum_i b_i log(w_i). Convex, unique solution;
    rescaled to sum to 1 it has risk contributions exactly proportional to b."""
    n = len(b)

    def obj(x):
        return 0.5 * x @ c @ x - b @ np.log(x)

    def grad(x):
        return c @ x - b / x

    x0 = 1 / np.sqrt(np.diag(c))
    x0 = x0 / x0.sum()
    res = minimize(obj, x0, jac=grad, method="L-BFGS-B",
                   bounds=[(1e-10, None)] * n, options={"ftol": 1e-14, "gtol": 1e-12, "maxiter": 5000})
    if not res.success:
        raise ValueError(f"Risk parity did not converge: {res.message}")
    return res.x / res.x.sum()


def _satisfies(w: np.ndarray, tickers: list[str], cons: Constraints, tol: float = 1e-6) -> bool:
    if (w < cons.min_weight - tol).any() or (w > cons.max_weight + tol).any():
        return False
    for sector, cap in cons.sector_caps.items():
        idx = [i for i, t in enumerate(tickers) if cons.sectors.get(t) == sector]
        if idx and w[idx].sum() > cap + tol:
            return False
    return True


def risk_parity(cov: pd.DataFrame, budgets: pd.Series | None = None,
                cons: Constraints | None = None) -> pd.Series:
    """Equal (or budgeted) risk contribution, long only, optionally constrained.

    Without binding constraints this is exact (Spinu's convex formulation).
    When weight or sector caps make exact parity impossible, it finds the
    feasible portfolio whose risk shares are closest to the budgets
    (least squares, SLSQP). `risk_parity_error` reports how far off it is.
    """
    tickers = list(cov.index)
    n = len(tickers)
    b = budgets.reindex(cov.index).to_numpy(dtype=float) if budgets is not None else np.ones(n)
    b = b / b.sum()
    c = cov.to_numpy()
    w = _risk_parity_unconstrained(c, b)
    if cons is None or _satisfies(w, tickers, cons):
        return pd.Series(w, index=cov.index)

    cons.check_feasible(n)

    def obj(x):
        rc = x * (c @ x) / (x @ c @ x)
        return 1e4 * np.sum((rc - b) ** 2)

    constraints = [{"type": "eq", "fun": lambda x: x.sum() - 1}]
    for sector, cap in cons.sector_caps.items():
        idx = [i for i, t in enumerate(tickers) if cons.sectors.get(t) == sector]
        if idx:
            constraints.append({"type": "ineq", "fun": lambda x, idx=idx, cap=cap: cap - x[idx].sum()})
    lo = max(cons.min_weight, 1e-6)
    x0 = np.clip(w, lo, cons.max_weight)
    x0 = np.clip(x0 / x0.sum(), lo, cons.max_weight)
    best = None
    # a couple of starting points; the problem is not convex once constrained
    for start in (x0, np.full(n, 1 / n)):
        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", message="Values in x were outside bounds")
            res = minimize(obj, start, method="SLSQP", bounds=[(lo, cons.max_weight)] * n,
                           constraints=constraints, options={"ftol": 1e-12, "maxiter": 1000})
        # SLSQP often stops on a boundary with "positive directional derivative" while
        # sitting at the optimum, so judge the point found rather than the status flag.
        if _satisfies(res.x, tickers, cons, 1e-4) and abs(res.x.sum() - 1) < 1e-4:
            if best is None or res.fun < best.fun:
                best = res
    if best is None:
        raise ValueError("Constrained risk parity found no feasible solution. Loosen the caps.")
    # Project onto the feasible set (a tiny convex QP) so every constraint
    # holds exactly, not just within the solver's tolerance.
    y = cp.Variable(n)
    _solve(cp.Problem(cp.Minimize(cp.sum_squares(y - best.x)), _cvx_constraints(y, tickers, cons)))
    x = np.clip(y.value, 0, None)
    x = x / x.sum()
    return pd.Series(x, index=cov.index)


def risk_parity_error(w: pd.Series, cov: pd.DataFrame, budgets: pd.Series | None = None) -> float:
    """Largest absolute gap between a holding's risk share and its budget."""
    c = cov.to_numpy()
    x = w.reindex(cov.index).to_numpy()
    rc = x * (c @ x) / (x @ c @ x)
    b = budgets.reindex(cov.index).to_numpy(dtype=float) if budgets is not None else np.ones(len(x))
    return float(np.abs(rc - b / b.sum()).max())


def inverse_volatility(cov: pd.DataFrame) -> pd.Series:
    """Simple risk-parity approximation that ignores correlations."""
    iv = 1 / np.sqrt(np.diag(cov.to_numpy()))
    return pd.Series(iv / iv.sum(), index=cov.index)


# ---------------------------------------------------------------- rebalance

def rebalance_trades(shares: pd.Series, prices: pd.Series, target: pd.Series,
                     cash: float = 0.0, band: float = 0.0, cost_bps: float = 5.0,
                     whole_shares: bool = True) -> tuple[pd.DataFrame, dict]:
    """Trades that bring current holdings back to the target weights.

    shares  - current share counts per ticker (long only, >= 0)
    prices  - latest price per ticker
    target  - target weights (sum to 1)
    cash    - uninvested cash (>= 0) that should be put to work
    band    - tolerance: only rebalance if some position drifted more than this
              (e.g. 0.05 = 5 percentage points). Bands cut trading costs.

    Guarantees: cash after trading and costs is never negative, and no
    position is sold below zero shares. Costs are funded from the portfolio:
    the amount invested is reduced so that trades + costs fit in total value.
    With whole shares, buys are rounded down and, if rounding still leaves a
    shortfall, the most overweight buys are trimmed one share at a time.
    """
    if cash < 0:
        raise ValueError("Cash cannot be negative.")
    tickers = sorted(set(shares.index) | set(target.index))
    shares = shares.reindex(tickers).fillna(0.0).astype(float)
    if (shares < 0).any():
        raise ValueError("Share counts must be zero or positive (no short positions).")
    prices = prices.reindex(tickers).astype(float)
    if prices.isna().any() or (prices <= 0).any():
        bad = list(prices[prices.isna() | (prices <= 0)].index)
        raise ValueError(f"Missing or invalid prices for {bad}")
    target = target.reindex(tickers).fillna(0.0)
    if (target < 0).any() or target.sum() <= 0:
        raise ValueError("Target weights must be non-negative and sum to more than zero.")
    target = target / target.sum()
    c = cost_bps / 1e4

    values = shares * prices
    total = float(values.sum() + cash)
    if total <= 0:
        raise ValueError("Portfolio has no value to rebalance.")
    current_w = values / total
    drift = current_w - target
    needs = bool((drift.abs() > band).any())

    trade_shares = pd.Series(0.0, index=tickers)
    if needs:
        # Fixed point: invest (total - costs) so trades plus costs fit exactly.
        investable = total
        for _ in range(50):
            tv = target * investable - values
            new_investable = total - c * float(tv.abs().sum())
            if abs(new_investable - investable) < 1e-9:
                break
            investable = new_investable
        trade_shares = tv / prices
        trade_shares = np.maximum(trade_shares, -shares)            # never sell more than held
        if whole_shares:
            buy = trade_shares > 0
            trade_shares = trade_shares.where(~buy, np.floor(trade_shares + 1e-9))
            # sells: round to the nearest share, but never beyond what is held
            trade_shares = trade_shares.where(buy, np.maximum(np.round(trade_shares), -shares))

        def cash_left(ts):
            tv_ = ts * prices
            return cash - float(tv_.sum()) - c * float(tv_.abs().sum())

        if whole_shares:
            while cash_left(trade_shares) < -1e-9 and (trade_shares > 0).any():
                new_w = (values + trade_shares * prices) / total
                over = (new_w - target)[trade_shares > 0]
                trade_shares[over.idxmax()] -= 1
        else:
            shortfall = cash_left(trade_shares)
            if shortfall < 0:   # tiny numerical residue: scale buys down
                buys = trade_shares.clip(lower=0)
                buy_value = float((buys * prices).sum())
                trade_shares -= buys * min(1.0, -shortfall / (buy_value * (1 + c)))

    trade_value = trade_shares * prices
    cost = float(trade_value.abs().sum() * c)
    cash_after = cash - float(trade_value.sum()) - cost
    total_after = total - cost          # value left after paying trading costs
    table = pd.DataFrame({
        "price": prices, "shares": shares, "value": values,
        "current_weight": current_w, "target_weight": target, "drift": drift,
        "trade_shares": trade_shares, "trade_value": trade_value,
        "new_weight": (values + trade_value) / total_after,
    })
    table["action"] = np.where(table["trade_shares"] > 0, "BUY",
                               np.where(table["trade_shares"] < 0, "SELL", "HOLD"))
    summary = {
        "total_value": total,
        "rebalance_needed": needs,
        "max_drift": float(drift.abs().max()),
        "max_drift_after": float(((values + trade_value) / total_after - target).abs().max()),
        "turnover": float(trade_value.abs().sum() / total / 2),
        "est_cost": cost,
        "cash_after": cash_after,
    }
    return table, summary
