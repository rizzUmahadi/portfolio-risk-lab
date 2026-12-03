import numpy as np
import pandas as pd
import pytest

from riskkit import optimize as opt
from riskkit import risk

T = ["A", "B", "C"]


def _cov(vols, corr=0.0):
    vols = np.asarray(vols)
    c = np.full((len(vols), len(vols)), corr)
    np.fill_diagonal(c, 1.0)
    names = T[: len(vols)]
    return pd.DataFrame(np.outer(vols, vols) * c, index=names, columns=names)


def test_min_variance_uncorrelated_is_inverse_variance():
    cov = _cov([0.1, 0.2])
    w = opt.min_variance(cov)
    inv_var = np.array([1 / 0.01, 1 / 0.04])
    assert np.allclose(w.to_numpy(), inv_var / inv_var.sum(), atol=1e-4)


def test_weights_sum_to_one_and_respect_caps():
    mu = pd.Series([0.05, 0.10, 0.20], index=T)
    cov = _cov([0.1, 0.2, 0.4], corr=0.2)
    cons = opt.Constraints(max_weight=0.4)
    w = opt.max_return_for_vol(mu, cov, target_vol=0.5, cons=cons)
    assert w.sum() == pytest.approx(1.0)
    assert (w <= 0.4 + 1e-6).all() and (w >= -1e-6).all()


def test_unconstrained_optimizer_concentrates_constraints_spread():
    mu = pd.Series([0.05, 0.06, 0.30], index=T)
    cov = _cov([0.2, 0.2, 0.2], corr=0.3)
    loose = opt.max_return_for_vol(mu, cov, target_vol=0.3)
    assert loose["C"] > 0.99          # everything in the best-looking asset
    capped = opt.max_return_for_vol(mu, cov, 0.3, opt.Constraints(max_weight=0.5))
    assert capped["C"] == pytest.approx(0.5, abs=1e-4)


def test_sector_cap_respected():
    mu = pd.Series([0.20, 0.18, 0.04], index=T)
    cov = _cov([0.25, 0.25, 0.05], corr=0.1)
    cons = opt.Constraints(sector_caps={"Tech": 0.3}, sectors={"A": "Tech", "B": "Tech", "C": "Bonds"})
    w = opt.max_sharpe(mu, cov, cons)
    assert w["A"] + w["B"] <= 0.3 + 1e-4


def test_target_vol_is_met():
    mu = pd.Series([0.05, 0.10, 0.20], index=T)
    cov = _cov([0.1, 0.2, 0.4], corr=0.2)
    w = opt.max_return_for_vol(mu, cov, target_vol=0.15)
    assert opt.portfolio_stats(w, mu, cov)["vol"] <= 0.15 + 1e-5


def test_infeasible_cap_raises():
    cov = _cov([0.1, 0.2, 0.3])
    with pytest.raises(ValueError, match="Infeasible"):
        opt.min_variance(cov, opt.Constraints(max_weight=0.2))


def test_risk_parity_equalizes_contributions_with_correlation():
    cov = pd.DataFrame([[0.04, 0.006, 0.0], [0.006, 0.09, 0.01], [0.0, 0.01, 0.01]],
                       index=T, columns=T)
    w = opt.risk_parity(cov)
    rc = risk.risk_contributions(w, cov)["pct_of_risk"]
    assert np.allclose(rc, 1 / 3, atol=1e-5)
    assert w.sum() == pytest.approx(1.0)


def test_risk_parity_uncorrelated_is_inverse_vol():
    cov = _cov([0.1, 0.2, 0.4])
    assert np.allclose(opt.risk_parity(cov), opt.inverse_volatility(cov), atol=1e-6)


def test_risk_budgets():
    cov = _cov([0.1, 0.2, 0.4], corr=0.3)
    budgets = pd.Series([0.5, 0.25, 0.25], index=T)
    w = opt.risk_parity(cov, budgets)
    rc = risk.risk_contributions(w, cov)["pct_of_risk"]
    assert np.allclose(rc, budgets, atol=1e-5)


def test_frontier_is_monotone():
    mu = pd.Series([0.05, 0.10, 0.20], index=T)
    cov = _cov([0.1, 0.2, 0.4], corr=0.2)
    f = opt.efficient_frontier(mu, cov, n_points=10)
    assert (np.diff(f["return"]) >= -1e-6).all()
    assert (np.diff(f["vol"]) >= -1e-6).all()


def test_shrinkage_moves_toward_diagonal():
    rng = np.random.default_rng(0)
    rets = pd.DataFrame(rng.multivariate_normal([0, 0], [[1, .8], [.8, 1]], 500) * 0.01,
                        columns=["A", "B"])
    _, c0 = opt.estimate_inputs(rets, 0.0)
    _, c1 = opt.estimate_inputs(rets, 1.0)
    assert c1.loc["A", "B"] == 0
    assert c1.loc["A", "A"] == pytest.approx(c0.loc["A", "A"])


def test_rebalance_trades_restore_target():
    shares = pd.Series({"A": 100, "B": 50})
    prices = pd.Series({"A": 30.0, "B": 20.0})       # values 3000 / 1000 -> 75% / 25%
    target = pd.Series({"A": 0.5, "B": 0.5})
    table, s = opt.rebalance_trades(shares, prices, target, whole_shares=False, cost_bps=10)
    assert np.allclose(table["new_weight"], [0.5, 0.5])
    assert table.loc["A", "action"] == "SELL" and table.loc["B", "action"] == "BUY"
    assert s["est_cost"] == pytest.approx(2000 * 10 / 1e4, rel=1e-3)
    assert s["turnover"] == pytest.approx(0.25, rel=1e-3)
    assert s["cash_after"] == pytest.approx(0.0, abs=1e-6)


def test_rebalance_band_skips_small_drift():
    shares = pd.Series({"A": 51, "B": 49})
    prices = pd.Series({"A": 1.0, "B": 1.0})
    target = pd.Series({"A": 0.5, "B": 0.5})
    table, s = opt.rebalance_trades(shares, prices, target, band=0.05)
    assert not s["rebalance_needed"]
    assert (table["trade_shares"] == 0).all()


def test_rebalance_adds_new_ticker():
    table, s = opt.rebalance_trades(pd.Series({"A": 10}), pd.Series({"A": 10.0, "B": 5.0}),
                                    pd.Series({"A": 0.5, "B": 0.5}), cost_bps=0)
    assert table.loc["B", "trade_shares"] == 10
    assert s["cash_after"] == pytest.approx(0.0)


def test_rebalance_costs_never_overdraw_cash():
    # Review finding: rounding + costs used to leave negative cash.
    # With costs, 10 shares of B no longer fit, so only 9 are bought.
    table, s = opt.rebalance_trades(pd.Series({"A": 10}), pd.Series({"A": 10.0, "B": 5.0}),
                                    pd.Series({"A": 0.5, "B": 0.5}), cost_bps=5)
    assert table.loc["B", "trade_shares"] == 9
    assert s["cash_after"] >= 0


@pytest.mark.parametrize("seed", range(200))
def test_rebalance_invariants_random(seed):
    rng = np.random.default_rng(seed)
    n = rng.integers(2, 7)
    names = [f"T{i}" for i in range(n)]
    shares = pd.Series(rng.integers(0, 500, n).astype(float), index=names)
    prices = pd.Series(rng.uniform(1, 900, n), index=names)
    target = pd.Series(rng.dirichlet(np.ones(n)), index=names)
    cash = float(rng.choice([0.0, rng.uniform(0, 5000)]))
    if (shares * prices).sum() + cash < 1:
        cash = 1000.0
    whole = bool(rng.integers(0, 2))
    table, s = opt.rebalance_trades(shares, prices, target, cash=cash, band=0.0,
                                    cost_bps=float(rng.uniform(0, 50)), whole_shares=whole)
    assert s["cash_after"] >= -1e-6                       # never overdrawn
    assert (table["shares"] + table["trade_shares"] >= -1e-9).all()   # never short
    if whole:
        assert np.allclose(table["trade_shares"], table["trade_shares"].round())
    else:
        assert s["max_drift_after"] < 1e-6 + 1e-3        # fractional: lands on target


def test_rebalance_rejects_bad_inputs():
    with pytest.raises(ValueError):
        opt.rebalance_trades(pd.Series({"A": 1}), pd.Series({"A": 10.0}), pd.Series({"A": 1.0}), cash=-5)
    with pytest.raises(ValueError):
        opt.rebalance_trades(pd.Series({"A": -1}), pd.Series({"A": 10.0}), pd.Series({"A": 1.0}))
    with pytest.raises(ValueError):
        opt.rebalance_trades(pd.Series({"A": 1}), pd.Series({"A": 0.0}), pd.Series({"A": 1.0}))


def test_constrained_risk_parity_respects_caps():
    cov = _cov([0.05, 0.20, 0.40], corr=0.2)
    free = opt.risk_parity(cov)
    assert free["A"] > 0.6                                 # low-vol asset dominates unconstrained
    cons = opt.Constraints(max_weight=0.5)
    w = opt.risk_parity(cov, cons=cons)
    assert w.max() <= 0.5 + 1e-6 and w.sum() == pytest.approx(1.0)
    # still far closer to parity than equal weights
    eq = pd.Series(1 / 3, index=T)
    assert opt.risk_parity_error(w, cov) < opt.risk_parity_error(eq, cov)


def test_constrained_risk_parity_unchanged_when_caps_not_binding():
    cov = _cov([0.1, 0.12, 0.15], corr=0.3)
    assert np.allclose(opt.risk_parity(cov), opt.risk_parity(cov, cons=opt.Constraints(max_weight=0.9)))


def test_constrained_risk_parity_sector_cap():
    cov = _cov([0.05, 0.06, 0.30], corr=0.1)
    cons = opt.Constraints(sector_caps={"Bonds": 0.6}, sectors={"A": "Bonds", "B": "Bonds", "C": "Tech"})
    w = opt.risk_parity(cov, cons=cons)
    assert w["A"] + w["B"] <= 0.6 + 1e-6


def test_risk_parity_with_very_differently_scaled_assets():
    # Regression: the old quasi-Newton solver failed ("ABNORMAL") when a
    # T-bill-like asset sat next to equities. Coordinate descent is scale-free.
    vols = np.array([0.20, 0.12, 0.005])
    corr = np.array([[1, -0.3, 0.1], [-0.3, 1, 0.4], [0.1, 0.4, 1]])
    cov = pd.DataFrame(np.outer(vols, vols) * corr, index=list("ABC"), columns=list("ABC"))
    w = opt.risk_parity(cov)
    rc = w * (cov @ w)
    assert np.allclose(rc / rc.sum(), 1 / 3, atol=1e-8)
    assert w.sum() == pytest.approx(1.0)


def test_max_sharpe_matches_closed_form_tangency():
    # Interior solution, so the long-only answer equals Sigma^-1 (mu - rf), normalised.
    mu = pd.Series([0.08, 0.10, 0.12], index=list("ABC"))
    vol = np.array([0.15, 0.20, 0.25])
    corr = np.array([[1, 0.3, 0.2], [0.3, 1, 0.4], [0.2, 0.4, 1]])
    cov = pd.DataFrame(np.outer(vol, vol) * corr, index=mu.index, columns=mu.index)
    exact = np.linalg.solve(cov.to_numpy(), mu.to_numpy() - 0.02)
    exact /= exact.sum()
    w = opt.max_sharpe(mu, cov, rf=0.02)
    assert np.allclose(w.to_numpy(), exact, atol=1e-6)
