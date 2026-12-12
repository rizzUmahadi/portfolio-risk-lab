"""Market regimes with a Gaussian hidden Markov model.

Daily returns are modelled as coming from one of K hidden states ("calm",
"stressed", ...), each with its own mean and volatility, and the market
switches between states with fixed probabilities (Hamilton 1989). Parameters
are fitted by the EM (Baum-Welch) algorithm with scaled forward-backward passes.

Two kinds of state probability, and the difference matters:
  filtered  P(state_t | returns up to t)    what you could have known that day
  smoothed  P(state_t | all returns)        hindsight; nicer charts, but it
                                            uses the future, so never trade on it
"""

from __future__ import annotations

import numpy as np
import pandas as pd

TRADING_DAYS = 252
_SCALE = 100.0          # fit in percent for numerical stability


def _emissions(x: np.ndarray, means: np.ndarray, variances: np.ndarray) -> np.ndarray:
    return np.exp(-0.5 * (x[:, None] - means) ** 2 / variances) / np.sqrt(2 * np.pi * variances)


def _forward(b: np.ndarray, pi: np.ndarray, A: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Scaled forward pass: alpha[t] = P(state_t | x_0..t). Returns (alpha, c)
    where c[t] = P(x_t | x_0..t-1), so log-likelihood = sum(log c).
    Written with plain Python floats: for 2-3 states that is several times
    faster than a NumPy call per day."""
    n, k = b.shape
    bl, Al = b.tolist(), A.tolist()
    rng = range(k)
    alpha = [[0.0] * k for _ in range(n)]
    c = [0.0] * n
    a = [pi[j] * bl[0][j] for j in rng]
    for t in range(n):
        if t:
            prev = alpha[t - 1]
            bt = bl[t]
            a = [sum(prev[i] * Al[i][j] for i in rng) * bt[j] for j in rng]
        s = sum(a)
        c[t] = s
        alpha[t] = [v / s for v in a]
    return np.array(alpha), np.array(c)


def _backward(b: np.ndarray, A: np.ndarray, c: np.ndarray) -> np.ndarray:
    n, k = b.shape
    bl, Al, cl = b.tolist(), A.tolist(), c.tolist()
    rng = range(k)
    beta = [[1.0] * k for _ in range(n)]
    for t in range(n - 2, -1, -1):
        nb, bt1, ct = beta[t + 1], bl[t + 1], cl[t + 1]
        v = [bt1[j] * nb[j] for j in rng]
        beta[t] = [sum(Al[i][j] * v[j] for j in rng) / ct for i in rng]
    return np.array(beta)


def _em(x: np.ndarray, pi, A, means, variances, max_iter: int, tol: float):
    """Baum-Welch iterations. Returns (loglik, pi, A, means, variances) where the
    log-likelihood belongs to the returned parameters."""
    prev = -np.inf
    for _ in range(max_iter):
        b = _emissions(x, means, variances) + 1e-300
        alpha, c = _forward(b, pi, A)
        ll = float(np.log(c).sum())
        if ll - prev < tol:
            break
        prev = ll
        beta = _backward(b, A, c)
        gamma = alpha * beta
        gamma /= gamma.sum(axis=1, keepdims=True)
        xi = (alpha[:-1, :, None] * A[None] * (b[1:] * beta[1:])[:, None, :]
              / c[1:, None, None]).sum(axis=0)
        pi = gamma[0]
        A = xi / xi.sum(axis=1, keepdims=True)
        w = gamma.sum(axis=0)
        means = gamma.T @ x / w
        variances = np.maximum((gamma * (x[:, None] - means) ** 2).sum(axis=0) / w, 1e-6)
    else:
        b = _emissions(x, means, variances) + 1e-300
        ll = float(np.log(_forward(b, pi, A)[1]).sum())
    return ll, pi, A, means, variances


def fit_hmm(returns: pd.Series | np.ndarray, n_states: int = 2, n_init: int = 5,
            max_iter: int = 2000, tol: float = 1e-7, seed: int = 0,
            init_params: dict | None = None) -> dict:
    """Maximum-likelihood Gaussian HMM. States are ordered by volatility, so
    state 0 is always the calmest.

    Several starting points guard against local optima: each gets a short EM
    run, and only the best is iterated to convergence (log-likelihood change
    below `tol`, in percent-return units). `init_params` warm-starts from an
    earlier fit, which the walk-forward refits use."""
    x = np.asarray(returns, dtype=float) * _SCALE
    n = len(x)
    if n < 100 * n_states:
        raise ValueError(f"A {n_states}-state model needs at least {100 * n_states} days.")
    rng = np.random.default_rng(seed)
    starts = []
    if init_params is not None:
        starts.append((init_params["pi"], init_params["A"], init_params["means"] * _SCALE,
                       (init_params["vols"] * _SCALE) ** 2))
    else:
        for init in range(n_init):
            # split days by quantiles of |x|, so states start with different volatility
            q = np.quantile(np.abs(x), np.linspace(0, 1, n_states + 1))
            lab = np.clip(np.searchsorted(q, np.abs(x), side="right") - 1, 0, n_states - 1)
            means = np.array([x[lab == s].mean() for s in range(n_states)])
            variances = np.array([x[lab == s].var() + 1e-6 for s in range(n_states)])
            if init:
                variances = variances * rng.uniform(0.5, 2.0, n_states)
                means = means + rng.normal(0, 0.1, n_states)
            A = np.full((n_states, n_states), 0.05 / max(n_states - 1, 1))
            np.fill_diagonal(A, 0.95)
            starts.append((np.full(n_states, 1 / n_states), A, means, variances))
    short = [_em(x, *st, max_iter=30 if len(starts) > 1 else 0, tol=tol) for st in starts]
    ll, pi, A, means, variances = max(short, key=lambda r: r[0])
    ll, pi, A, means, variances = _em(x, pi, A, means, variances, max_iter, tol)

    order = np.argsort(variances)
    A = A[np.ix_(order, order)]
    return {
        "n_states": n_states,
        "pi": pi[order],
        "A": A,
        "means": means[order] / _SCALE,
        "vols": np.sqrt(variances[order]) / _SCALE,
        "loglik": ll + n * np.log(_SCALE),     # in decimal-return units
        "expected_duration": _durations(A),
    }


def _durations(A: np.ndarray) -> np.ndarray:
    """Expected stay in each state, 1 / (1 - p_stay); infinite if the state never exits."""
    stay = np.diag(A)
    with np.errstate(divide="ignore"):
        return np.where(stay < 1, 1 / (1 - stay), np.inf)


def state_probabilities(returns: pd.Series, params: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(filtered, smoothed) state probabilities, one column per state."""
    x = np.asarray(returns, dtype=float)
    b = _emissions(x, params["means"], params["vols"] ** 2) + 1e-300
    alpha, c = _forward(b, params["pi"], params["A"])
    beta = _backward(b, params["A"], c)
    smooth = alpha * beta
    smooth /= smooth.sum(axis=1, keepdims=True)
    cols = state_names(params["n_states"])
    return (pd.DataFrame(alpha, index=returns.index, columns=cols),
            pd.DataFrame(smooth, index=returns.index, columns=cols))


def state_names(k: int) -> list[str]:
    return {1: ["All"], 2: ["Calm", "Stressed"], 3: ["Calm", "Normal", "Stressed"]}.get(
        k, [f"State {i}" for i in range(k)])


def walk_forward_filtered(returns: pd.Series, n_states: int = 2, min_train: int = 750,
                          refit_every: int = 252) -> pd.DataFrame:
    """Filtered probabilities with no look-ahead at all: parameters are re-fitted
    every `refit_every` days on data before that date only."""
    r = returns.dropna()
    out = []
    p = None
    for start in range(min_train, len(r), refit_every):
        # warm start from last year's fit: same answer as a cold start when the
        # likelihood has one peak, and much faster
        p = fit_hmm(r.iloc[:start], n_states, init_params=p)
        stop = min(start + refit_every, len(r))
        filt, _ = state_probabilities(r.iloc[:stop], p)
        out.append(filt.iloc[start:stop])
    return pd.concat(out)


def regime_summary(portfolio_returns: pd.Series, asset_returns: pd.DataFrame,
                   probs: pd.DataFrame) -> pd.DataFrame:
    """Statistics of the portfolio and its holdings inside each regime, using the
    most likely state for each day."""
    state = probs.idxmax(axis=1)
    rows = {}
    for name in probs.columns:
        days = state.index[state == name]
        pr = portfolio_returns.reindex(days).dropna()
        ar = asset_returns.reindex(days).dropna()
        if len(pr) < 20:
            rows[name] = {"Share of days": len(pr) / len(state)}
            continue
        corr = ar.corr().to_numpy() if ar.shape[1] > 1 else np.array([[1.0]])
        off = corr[~np.eye(len(corr), dtype=bool)]
        rows[name] = {
            "Share of days": len(pr) / len(state),
            "Annual return": float(pr.mean() * TRADING_DAYS),
            "Volatility": float(pr.std() * np.sqrt(TRADING_DAYS)),
            "VaR 95% (1-day)": float(-np.quantile(pr, 0.05)),
            "Worst day": float(pr.min()),
            "Avg correlation": float(off.mean()) if off.size else np.nan,
        }
    return pd.DataFrame(rows).T
