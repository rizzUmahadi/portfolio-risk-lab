"""Portfolio construction: mean-variance, risk parity, and rebalancing trades.

All inputs are annualised: `mu` is expected annual return per asset and `cov`
is the annual covariance matrix (daily cov * 252).
"""

from __future__ import annotations

import os
import warnings
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
from scipy.optimize import linprog, minimize

try:
    import cvxpy as cp
except ImportError:  # e.g. the in-browser build: Pyodide has no cvxpy
    cp = None

# cvxpy (Clarabel/SCS) is the default solver. Without it, or with
# RISKKIT_SOLVER=scipy, the same problems are solved with SciPy instead:
# HiGHS for the linear programmes and SLSQP for the quadratic ones.
USE_SCIPY = cp is None or os.environ.get("RISKKIT_SOLVER", "").strip().lower() == "scipy"

TRADING_DAYS = 252


# --------------------------------------------------------------- estimation

def estimate_inputs(returns: pd.DataFrame, shrinkage: float = 0.0,
                    mu_method: str = "historical",
                    cov_method: str = "sample") -> tuple[pd.Series, pd.DataFrame]:
    """Annualised expected returns and covariance from daily returns.

    cov_method:
      "sample"       - sample covariance, blended toward its diagonal by
                       `shrinkage` in [0, 1] (manual shrinkage)
      "lw_cc"        - Ledoit-Wolf, constant-correlation target (data-driven)
      "lw_identity"  - Ledoit-Wolf, scaled-identity target (data-driven)

    mu_method:
      "historical" - average past return (very noisy; the main reason
                     mean-variance portfolios look great in-sample and disappoint)
      "equal"      - same expected return for every asset, so only risk matters
    """
    from .estimators import ledoit_wolf_constant_correlation, ledoit_wolf_identity
    if cov_method == "sample":
        sample = returns.cov() * TRADING_DAYS
        target = pd.DataFrame(np.diag(np.diag(sample)), index=sample.index, columns=sample.columns)
        cov = (1 - shrinkage) * sample + shrinkage * target
    elif cov_method == "lw_cc":
        cov = ledoit_wolf_constant_correlation(returns)[0] * TRADING_DAYS
    elif cov_method == "lw_identity":
        cov = ledoit_wolf_identity(returns)[0] * TRADING_DAYS
    else:
        raise ValueError(f"Unknown cov_method {cov_method!r}")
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
    # Turnover limit: one-way turnover  0.5 * sum|w - prev|  <= max_turnover.
    # Only applied when prev_weights is given (e.g. current holdings, or the
    # previous rebalance in a backtest). 0.2 means "trade at most 20% of the book".
    max_turnover: float | None = None
    prev_weights: dict[str, float] = field(default_factory=dict)

    def check_feasible(self, n_assets: int) -> None:
        if self.max_weight * n_assets < 1 - 1e-9:
            raise ValueError(
                f"Infeasible: {n_assets} assets x max {self.max_weight:.0%} each "
                f"can't add up to 100%. Raise the cap or add assets.")
        if self.min_weight * n_assets > 1 + 1e-9:
            raise ValueError("Infeasible: minimum weights add up to more than 100%.")


def _prev_vector(tickers: list[str], cons: Constraints) -> np.ndarray | None:
    if cons.max_turnover is None or not cons.prev_weights:
        return None
    prev = np.array([cons.prev_weights.get(t, 0.0) for t in tickers], dtype=float)
    return prev / prev.sum() if prev.sum() > 0 else None


def _cvx_constraints(w: cp.Variable, tickers: list[str], cons: Constraints) -> list:
    out = [cp.sum(w) == 1, w >= cons.min_weight, w <= cons.max_weight]
    for sector, cap in cons.sector_caps.items():
        idx = [i for i, t in enumerate(tickers) if cons.sectors.get(t) == sector]
        if idx:
            out.append(cp.sum(w[idx]) <= cap)
    prev = _prev_vector(tickers, cons)
    if prev is not None:
        out.append(0.5 * cp.norm1(w - prev) <= cons.max_turnover)
    return out


# ------------------------------------------------------ SciPy solver backend

@dataclass
class _LinSys:
    """Linear constraints on x = [w (n), t (n if a turnover limit is active), extra].
    t_i >= |w_i - prev_i| turns the 1-norm turnover limit into linear rows."""
    n: int
    k: int
    A_ub: np.ndarray
    b_ub: np.ndarray
    A_eq: np.ndarray
    b_eq: np.ndarray
    bounds: list

    @property
    def size(self) -> int:
        return self.A_eq.shape[1]


def _lin_system(tickers: list[str], cons: Constraints, extra_bounds: list | None = None) -> _LinSys:
    extra_bounds = extra_bounds or []
    n = len(tickers)
    prev = _prev_vector(tickers, cons)
    k = n if prev is not None else 0
    nv = n + k + len(extra_bounds)
    rows, rhs = [], []
    for sector, cap in cons.sector_caps.items():
        idx = [i for i, t in enumerate(tickers) if cons.sectors.get(t) == sector]
        if idx:
            r = np.zeros(nv)
            r[idx] = 1.0
            rows.append(r)
            rhs.append(cap)
    if prev is not None:
        for i in range(n):
            r = np.zeros(nv)
            r[i], r[n + i] = 1.0, -1.0
            rows.append(r)
            rhs.append(prev[i])
            r = np.zeros(nv)
            r[i], r[n + i] = -1.0, -1.0
            rows.append(r)
            rhs.append(-prev[i])
        r = np.zeros(nv)
        r[n:2 * n] = 0.5
        rows.append(r)
        rhs.append(cons.max_turnover)
    a_eq = np.zeros((1, nv))
    a_eq[0, :n] = 1.0
    bounds = [(cons.min_weight, cons.max_weight)] * n + [(0.0, None)] * k + list(extra_bounds)
    return _LinSys(n, k, np.array(rows).reshape(-1, nv), np.array(rhs, dtype=float),
                   a_eq, np.array([1.0]), bounds)


def _add_rows(sys: _LinSys, rows: np.ndarray, rhs: np.ndarray) -> _LinSys:
    return _LinSys(sys.n, sys.k, np.vstack([sys.A_ub, rows]), np.concatenate([sys.b_ub, rhs]),
                   sys.A_eq, sys.b_eq, sys.bounds)


def _lp(c: np.ndarray, sys: _LinSys) -> np.ndarray:
    res = linprog(c, A_ub=sys.A_ub if len(sys.b_ub) else None, b_ub=sys.b_ub if len(sys.b_ub) else None,
                  A_eq=sys.A_eq, b_eq=sys.b_eq, bounds=sys.bounds, method="highs")
    if res.status != 0:
        raise ValueError(f"Optimizer could not find a solution ({res.message}). "
                         "The constraints may be infeasible.")
    return res.x


def _qp(P: np.ndarray, q: np.ndarray, sys: _LinSys, quad: tuple[np.ndarray, float] | None = None) -> np.ndarray:
    """min 0.5 x'Px + q'x  s.t. the linear system and optionally x'Qx <= limit (SLSQP)."""
    x0 = _lp(np.zeros(sys.size), sys)  # a feasible start; also detects infeasible constraints
    cons = [{"type": "eq", "fun": lambda x: sys.A_eq @ x - sys.b_eq, "jac": lambda x: sys.A_eq}]
    if len(sys.b_ub):
        cons.append({"type": "ineq", "fun": lambda x: sys.b_ub - sys.A_ub @ x, "jac": lambda x: -sys.A_ub})
    if quad is not None:
        Q, limit = quad
        cons.append({"type": "ineq", "fun": lambda x: np.atleast_1d(limit - x @ Q @ x),
                     "jac": lambda x: (-2 * Q @ x)[None, :]})
    res = minimize(lambda x: 0.5 * x @ P @ x + q @ x, x0, jac=lambda x: P @ x + q,
                   bounds=sys.bounds, constraints=cons, method="SLSQP",
                   options={"ftol": 1e-15, "maxiter": 2000})
    x = res.x
    lo = np.array([b[0] if b[0] is not None else -np.inf for b in sys.bounds])
    hi = np.array([b[1] if b[1] is not None else np.inf for b in sys.bounds])
    ok = (np.all(x >= lo - 1e-7) and np.all(x <= hi + 1e-7)
          and np.all(np.abs(sys.A_eq @ x - sys.b_eq) <= 1e-7)
          and (not len(sys.b_ub) or np.all(sys.A_ub @ x <= sys.b_ub + 1e-7))
          and (quad is None or x @ quad[0] @ x <= quad[1] * (1 + 1e-6) + 1e-12))
    if not ok:
        raise ValueError(f"Optimizer could not find a solution ({res.message}). "
                         "The constraints may be infeasible.")
    return np.clip(x, lo, hi)


def _embed(M: np.ndarray, size: int) -> np.ndarray:
    """Place an n x n matrix in the top-left corner of a size x size zero matrix."""
    out = np.zeros((size, size))
    out[:M.shape[0], :M.shape[1]] = M
    return out


def _pad(v: np.ndarray, size: int) -> np.ndarray:
    out = np.zeros(size)
    out[:len(v)] = v
    return out


def turnover(w: pd.Series, prev: pd.Series) -> float:
    """One-way turnover between two weight vectors: 0.5 * sum |w - prev|."""
    idx = w.index.union(prev.index)
    return float(0.5 * (w.reindex(idx).fillna(0) - prev.reindex(idx).fillna(0)).abs().sum())


def project_to_constraints(w: pd.Series, cons: Constraints) -> pd.Series:
    """Nearest portfolio (least squares) that satisfies every constraint.
    Used for methods that cannot take constraints directly (HRP, risk parity
    under caps), so the user's rules always hold."""
    tickers = list(w.index)
    if abs(w.sum() - 1) < 1e-12 and _satisfies(w.to_numpy(), tickers, cons, 1e-9):
        return w
    cons.check_feasible(len(tickers))
    if USE_SCIPY:
        sys = _lin_system(tickers, cons)
        x = _qp(_embed(2 * np.eye(len(tickers)), sys.size), _pad(-2 * w.to_numpy(), sys.size), sys)[:len(tickers)]
        x = np.clip(x, max(cons.min_weight, 0.0), cons.max_weight)
        return pd.Series(x / x.sum(), index=tickers)
    y = cp.Variable(len(tickers))
    _solve(cp.Problem(cp.Minimize(cp.sum_squares(y - w.to_numpy())), _cvx_constraints(y, tickers, cons)))
    x = np.clip(y.value, max(cons.min_weight, 0.0), cons.max_weight)
    return pd.Series(x / x.sum(), index=tickers)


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
    if USE_SCIPY:
        sys = _lin_system(tickers, cons)
        return _clean(_qp(_embed(2 * cov.to_numpy(), sys.size), np.zeros(sys.size), sys)[:len(tickers)], tickers)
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
    if USE_SCIPY:
        sys = _lin_system(tickers, cons)
        x = _qp(np.zeros((sys.size, sys.size)), _pad(-mu.reindex(tickers).to_numpy(), sys.size), sys,
                quad=(_embed(cov.to_numpy(), sys.size), target_vol ** 2))
        return _clean(x[:len(tickers)], tickers)
    w = cp.Variable(len(tickers))
    sigma = cp.psd_wrap(cov.to_numpy())
    constraints = _cvx_constraints(w, tickers, cons) + [cp.quad_form(w, sigma) <= target_vol ** 2]
    _solve(cp.Problem(cp.Maximize(mu.reindex(tickers).to_numpy() @ w), constraints))
    return _clean(w.value, tickers)


def min_variance_for_return(mu: pd.Series, cov: pd.DataFrame, target_return: float,
                            cons: Constraints | None = None) -> pd.Series:
    cons = cons or Constraints()
    tickers = list(cov.index)
    if USE_SCIPY:
        sys = _lin_system(tickers, cons)
        sys = _add_rows(sys, _pad(-mu.reindex(tickers).to_numpy(), sys.size)[None, :], np.array([-target_return]))
        return _clean(_qp(_embed(2 * cov.to_numpy(), sys.size), np.zeros(sys.size), sys)[:len(tickers)], tickers)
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
    if USE_SCIPY:
        sys = _lin_system(tickers, cons)
        x = _lp(_pad(-mu.reindex(tickers).to_numpy(), sys.size), sys)
        r_max = float(mu.reindex(tickers).to_numpy() @ x[:len(tickers)])
    else:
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
    """Tangency portfolio under arbitrary convex constraints.

    The usual convex reformulation of max-Sharpe breaks with sector caps, so:
    1. scan the constrained efficient frontier on a grid of target returns;
    2. refine between the best point's neighbours with a bounded scalar search.
    Step 2 is exact, not heuristic: the frontier's volatility sigma(r) is convex
    in the target return r, so (r - rf) / sigma(r) is quasi-concave on r > rf and
    has a single peak inside the bracket.
    """
    from scipy.optimize import minimize_scalar

    frontier = efficient_frontier(mu, cov, cons, n_points)
    sharpe = (frontier["return"] - rf) / frontier["vol"]
    i = int(np.argmax(sharpe.to_numpy()))
    best_w, best_s = frontier.loc[frontier.index[i], "weights"], float(sharpe.iloc[i])
    if best_s <= 0 or len(frontier) < 3:
        return best_w
    a = frontier["return"].iloc[max(i - 1, 0)]
    b = frontier["return"].iloc[min(i + 1, len(frontier) - 1)]
    lo, hi = min(a, b), max(a, b)
    if hi - lo < 1e-12:
        return best_w
    found = {}

    def neg_sharpe(r):
        try:
            w = min_variance_for_return(mu, cov, r, cons)
        except ValueError:
            return np.inf
        st = portfolio_stats(w, mu, cov)
        found[r] = w
        return -(st["return"] - rf) / st["vol"]

    res = minimize_scalar(neg_sharpe, bounds=(lo, hi), method="bounded",
                          options={"xatol": 1e-8 * max(1.0, abs(hi))})
    if res.x in found and -res.fun > best_s:
        return found[res.x]
    return best_w


# -------------------------------------------------------------- risk parity

def _risk_parity_unconstrained(c: np.ndarray, b: np.ndarray, tol: float = 1e-12,
                               max_iter: int = 10_000) -> np.ndarray:
    """Spinu (2013): the minimiser of 0.5 w'Cw - sum_i b_i log(w_i) is unique, and
    rescaled to sum to 1 it has risk contributions exactly proportional to b.

    Solved by cyclical coordinate descent (Griveau-Billion, Richard & Roncalli 2013):
    each coordinate's first-order condition c_ii x_i^2 + a_i x_i - b_i = 0 has one
    positive root, so every step is exact. Unlike a generic quasi-Newton solver it
    does not care how differently scaled the assets are (e.g. T-bills next to stocks).
    """
    c = c / np.mean(np.diag(c))          # scale-free; the answer is renormalised anyway
    n = len(b)
    x = 1 / np.sqrt(np.diag(c))
    for _ in range(max_iter):
        x_old = x.copy()
        for i in range(n):
            a = c[i] @ x - c[i, i] * x[i]
            x[i] = (-a + np.sqrt(a * a + 4 * c[i, i] * b[i])) / (2 * c[i, i])
        if np.max(np.abs(x - x_old) / x) < tol:
            break
    w = x / x.sum()
    rc = w * (c @ w)
    if np.max(np.abs(rc / rc.sum() - b)) > 1e-8:
        raise ValueError("Risk parity did not converge.")
    return w


def _satisfies(w: np.ndarray, tickers: list[str], cons: Constraints, tol: float = 1e-6) -> bool:
    if (w < cons.min_weight - tol).any() or (w > cons.max_weight + tol).any():
        return False
    for sector, cap in cons.sector_caps.items():
        idx = [i for i, t in enumerate(tickers) if cons.sectors.get(t) == sector]
        if idx and w[idx].sum() > cap + tol:
            return False
    prev = _prev_vector(tickers, cons)
    if prev is not None and 0.5 * np.abs(w - prev).sum() > cons.max_turnover + tol:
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
    prev = _prev_vector(tickers, cons)
    if prev is not None:
        constraints.append({"type": "ineq",
                            "fun": lambda x: cons.max_turnover - 0.5 * np.abs(x - prev).sum()})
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
    x = project_to_constraints(pd.Series(best.x, index=cov.index), cons).to_numpy()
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


# ------------------------------------------------------------ minimum CVaR

def min_cvar(returns: pd.DataFrame, alpha: float = 0.05, cons: Constraints | None = None,
             target_return: float | None = None) -> pd.Series:
    """Portfolio with the lowest historical CVaR (expected shortfall).

    Rockafellar & Uryasev (2000): with S return scenarios r_s,
        min  z + 1/(alpha*S) * sum_s u_s
        s.t. u_s >= -r_s.w - z,  u_s >= 0,  plus the usual constraints
    is a linear programme whose optimum z is the VaR and whose objective is
    the CVaR. Unlike variance, it only cares about the worst days.
    target_return is an annualised floor on the average return.
    """
    cons = cons or Constraints()
    tickers = list(returns.columns)
    cons.check_feasible(len(tickers))
    r = returns.to_numpy()
    s_count = r.shape[0]
    if USE_SCIPY:
        n = len(tickers)
        sys = _lin_system(tickers, cons, extra_bounds=[(None, None)] + [(0.0, None)] * s_count)
        base = n + sys.k
        # u_s >= -r_s.w - z   <=>   -r_s.w - z - u_s <= 0
        rows = np.zeros((s_count, sys.size))
        rows[:, :n] = -r
        rows[:, base] = -1.0
        rows[np.arange(s_count), base + 1 + np.arange(s_count)] = -1.0
        rhs = np.zeros(s_count)
        if target_return is not None:
            rows = np.vstack([rows, _pad(-returns.mean().to_numpy() * TRADING_DAYS, sys.size)])
            rhs = np.append(rhs, -target_return)
        sys = _add_rows(sys, rows, rhs)
        c = np.zeros(sys.size)
        c[base] = 1.0
        c[base + 1:] = 1.0 / (alpha * s_count)
        return _clean(_lp(c, sys)[:n], tickers)
    w = cp.Variable(len(tickers))
    z = cp.Variable()
    u = cp.Variable(s_count, nonneg=True)
    constraints = _cvx_constraints(w, tickers, cons) + [u >= -r @ w - z]
    if target_return is not None:
        constraints.append(returns.mean().to_numpy() * TRADING_DAYS @ w >= target_return)
    _solve(cp.Problem(cp.Minimize(z + cp.sum(u) / (alpha * s_count)), constraints))
    return _clean(w.value, tickers)


def ru_cvar(portfolio_returns: np.ndarray, alpha: float) -> float:
    """Rockafellar-Uryasev CVaR of a return sample (the quantity min_cvar minimises)."""
    losses = -np.asarray(portfolio_returns)
    z = np.quantile(losses, 1 - alpha, method="inverted_cdf")
    return float(z + np.maximum(losses - z, 0).mean() / alpha)


# ------------------------------------------------ hierarchical risk parity

def hierarchical_risk_parity(returns: pd.DataFrame, cov: pd.DataFrame | None = None,
                             linkage_method: str = "single",
                             cons: Constraints | None = None) -> pd.Series:
    """Hierarchical Risk Parity, Lopez de Prado (2016).

    1. Cluster assets by correlation distance d = sqrt((1 - rho) / 2).
    2. Reorder the covariance matrix so similar assets sit together.
    3. Split the ordered list in halves recursively, giving each half weight in
       inverse proportion to its (inverse-variance) cluster variance.
    It never inverts the covariance matrix, so it is robust when assets are
    highly correlated, which is where mean-variance breaks down.
    """
    from scipy.cluster.hierarchy import leaves_list, linkage
    from scipy.spatial.distance import squareform

    cov = cov if cov is not None else returns.cov()
    tickers = list(cov.index)
    if len(tickers) == 1:
        return pd.Series(1.0, index=tickers)
    corr = returns[tickers].corr().to_numpy()
    dist = np.sqrt(np.clip((1 - corr) / 2, 0, None))
    np.fill_diagonal(dist, 0)
    order = leaves_list(linkage(squareform(dist, checks=False), method=linkage_method))
    c = cov.to_numpy()

    def cluster_var(idx):
        sub = c[np.ix_(idx, idx)]
        ivp = 1 / np.diag(sub)
        ivp = ivp / ivp.sum()
        return ivp @ sub @ ivp

    w = np.ones(len(tickers))
    clusters = [list(order)]
    while clusters:
        nxt = []
        for cl in clusters:
            if len(cl) <= 1:
                continue
            half = len(cl) // 2
            left, right = cl[:half], cl[half:]
            v_l, v_r = cluster_var(left), cluster_var(right)
            a = 1 - v_l / (v_l + v_r)
            w[left] *= a
            w[right] *= 1 - a
            nxt += [left, right]
        clusters = nxt
    out = pd.Series(w / w.sum(), index=tickers)
    return project_to_constraints(out, cons) if cons is not None else out


# ------------------------------------------------------- Black-Litterman

def implied_returns(cov: pd.DataFrame, reference_weights: pd.Series, risk_aversion: float = 2.5,
                    rf: float = 0.0) -> pd.Series:
    """Reverse optimisation: the expected returns that would make the
    reference portfolio optimal for a mean-variance investor. pi = rf + delta * Sigma w."""
    w = reference_weights.reindex(cov.index).fillna(0.0)
    return rf + risk_aversion * cov @ w


@dataclass
class View:
    """An investor view. Absolute: `asset` returns `value` a year.
    Relative: `asset` beats `versus` by `value` a year.
    confidence in (0, 1]: 1 = certain, small = barely moves the prior."""
    asset: str
    value: float
    confidence: float = 0.5
    versus: str | None = None


def black_litterman(cov: pd.DataFrame, pi: pd.Series, views: list[View],
                    tau: float = 0.05) -> pd.Series:
    """Posterior expected returns (He & Litterman 1999 form):
        mu = pi + tau*S*P' (P*tau*S*P' + Omega)^-1 (Q - P*pi)
    Omega is diagonal; each view's uncertainty is set from its confidence c as
    omega = (1 - c) / c * (P tau S P')_kk, so c = 1 gives omega = 0 (the view
    holds exactly) and c = 0.5 weights the view and the prior equally.
    """
    tickers = list(cov.index)
    if not views:
        return pi.reindex(tickers)
    P = np.zeros((len(views), len(tickers)))
    Q = np.zeros(len(views))
    conf = np.zeros(len(views))
    for k, v in enumerate(views):
        if v.asset not in tickers or (v.versus and v.versus not in tickers):
            raise ValueError(f"View refers to an asset not in the portfolio: {v}")
        if not 0 < v.confidence <= 1:
            raise ValueError("View confidence must be in (0, 1].")
        P[k, tickers.index(v.asset)] = 1.0
        if v.versus:
            P[k, tickers.index(v.versus)] = -1.0
        Q[k] = v.value
        conf[k] = v.confidence
    ts = tau * cov.to_numpy()
    pts = P @ ts @ P.T
    omega = np.diag((1 - conf) / conf * np.diag(pts))
    adj = ts @ P.T @ np.linalg.solve(pts + omega, Q - P @ pi.reindex(tickers).to_numpy())
    return pd.Series(pi.reindex(tickers).to_numpy() + adj, index=tickers)
