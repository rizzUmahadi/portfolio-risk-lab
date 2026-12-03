"""Covariance estimators.

The sample covariance is noisy when there are few observations per asset, and
optimizers amplify that noise. Shrinkage blends it with a simple, stable
"target" matrix; Ledoit and Wolf derived the blend weight that minimises the
expected estimation error, so nothing has to be tuned by hand.

All functions take daily returns and return a *daily* covariance matrix plus
the shrinkage intensity actually used (0 = pure sample, 1 = pure target).
"""

from __future__ import annotations

import numpy as np
import pandas as pd


def _demeaned(returns: pd.DataFrame) -> np.ndarray:
    x = returns.to_numpy(dtype=float)
    return x - x.mean(axis=0)


def ledoit_wolf_identity(returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Ledoit & Wolf (2004), "A well-conditioned estimator for large-dimensional
    covariance matrices". Target: scaled identity (average variance on the
    diagonal, zero correlation). Matches scikit-learn's `LedoitWolf`."""
    x = _demeaned(returns)
    n, p = x.shape
    emp_cov = x.T @ x / n
    mu = np.trace(emp_cov) / p
    x2 = x ** 2
    beta_ = float(np.sum(x2.T @ x2))
    delta_ = float(np.sum((x.T @ x) ** 2)) / n ** 2
    beta = (beta_ / n - delta_) / (p * n)
    delta = (delta_ - 2 * mu * np.trace(emp_cov) + p * mu ** 2) / p
    beta = min(beta, delta)
    shrink = 0.0 if beta == 0 else beta / delta
    cov = (1 - shrink) * emp_cov + shrink * mu * np.eye(p)
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns), float(shrink)


def ledoit_wolf_constant_correlation(returns: pd.DataFrame) -> tuple[pd.DataFrame, float]:
    """Ledoit & Wolf (2003), "Honey, I shrunk the sample covariance matrix".
    Target: every pair has the same (average) correlation, each asset keeps its
    own variance. Better suited to stocks than the identity target because it
    keeps the volatility differences between assets."""
    x = _demeaned(returns)
    t, n = x.shape
    sample = x.T @ x / t
    var = np.diag(sample).copy()
    sd = np.sqrt(var)
    r_bar = (np.sum(sample / np.outer(sd, sd)) - n) / (n * (n - 1))
    prior = r_bar * np.outer(sd, sd)
    np.fill_diagonal(prior, var)

    y = x ** 2
    phi_mat = y.T @ y / t - 2 * (x.T @ x) * sample / t + sample ** 2
    phi = phi_mat.sum()
    term1 = (x ** 3).T @ x / t
    help_ = x.T @ x / t
    term2 = np.diag(help_)[:, None] * sample
    term3 = help_ * var[None, :]
    term4 = var[:, None] * sample
    theta = term1 - term2 - term3 + term4
    np.fill_diagonal(theta, 0)
    rho = np.trace(phi_mat) + r_bar * np.sum(np.outer(1 / sd, sd) * theta)
    gamma = np.linalg.norm(sample - prior, "fro") ** 2
    kappa = (phi - rho) / gamma if gamma > 0 else 0.0
    shrink = float(max(0.0, min(1.0, kappa / t)))
    cov = shrink * prior + (1 - shrink) * sample
    return pd.DataFrame(cov, index=returns.columns, columns=returns.columns), shrink


COV_METHODS = {
    "sample": "Sample (manual shrinkage)",
    "lw_cc": "Ledoit-Wolf, constant correlation",
    "lw_identity": "Ledoit-Wolf, identity",
}
