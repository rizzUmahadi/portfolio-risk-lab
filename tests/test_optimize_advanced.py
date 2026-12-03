import numpy as np
import pandas as pd
import pytest

from riskkit import optimize as opt
from riskkit import risk


def _rets(n=1500, seed=0, vols=(0.01, 0.02, 0.015), corr=0.3):
    rng = np.random.default_rng(seed)
    k = len(vols)
    c = np.full((k, k), corr)
    np.fill_diagonal(c, 1)
    cov = np.outer(vols, vols) * c
    names = [f"A{i}" for i in range(k)]
    return pd.DataFrame(rng.multivariate_normal(np.full(k, 3e-4), cov, n), columns=names)


# ---------------------------------------------------------------- CVaR

def test_min_cvar_matches_brute_force_two_assets():
    r = _rets(vols=(0.01, 0.02))[["A0", "A1"]]
    # fat-tail one asset so CVaR and variance disagree
    r.loc[r.index[::50], "A0"] -= 0.04
    w = opt.min_cvar(r, alpha=0.05)
    grid = np.linspace(0, 1, 2001)
    cvars = [opt.ru_cvar(r.to_numpy() @ np.array([g, 1 - g]), 0.05) for g in grid]
    best = grid[int(np.argmin(cvars))]
    assert w["A0"] == pytest.approx(best, abs=2e-3)
    assert opt.ru_cvar(r.to_numpy() @ w.to_numpy(), 0.05) <= min(cvars) + 1e-9


def test_min_cvar_respects_constraints_and_return_target():
    r = _rets()
    cons = opt.Constraints(max_weight=0.5)
    w = opt.min_cvar(r, 0.05, cons, target_return=float(r.mean().max() * 252 * 0.9))
    assert w.max() <= 0.5 + 1e-6 and w.sum() == pytest.approx(1)
    assert float(r.mean() @ w * 252) >= r.mean().max() * 252 * 0.9 - 1e-6


# ----------------------------------------------------------------- HRP

def test_hrp_two_uncorrelated_assets_is_inverse_variance():
    r = _rets(vols=(0.01, 0.03), corr=0.0, n=20_000)[["A0", "A1"]]
    w = opt.hierarchical_risk_parity(r)
    iv = 1 / r.var()
    assert np.allclose(w, iv / iv.sum(), atol=1e-12)


def test_hrp_symmetric_blocks_get_equal_weight():
    # two identical, uncorrelated blocks of two highly correlated assets
    vols = np.full(4, 0.01)
    c = np.array([[1, .9, 0, 0], [.9, 1, 0, 0], [0, 0, 1, .9], [0, 0, .9, 1]])
    cov = pd.DataFrame(np.outer(vols, vols) * c, index=list("ABCD"), columns=list("ABCD"))
    rng = np.random.default_rng(0)
    r = pd.DataFrame(rng.multivariate_normal(np.zeros(4), cov, 5000), columns=list("ABCD"))
    w = opt.hierarchical_risk_parity(r, cov)
    assert np.allclose(w, 0.25, atol=1e-12)


def test_hrp_does_not_overweight_a_cloned_asset():
    # Adding a near-duplicate of A0 should split A0's weight, not double it.
    r = _rets(corr=0.2)
    base = opt.hierarchical_risk_parity(r)
    r2 = r.assign(A0_clone=r["A0"] + np.random.default_rng(1).normal(0, 1e-4, len(r)))
    w2 = opt.hierarchical_risk_parity(r2)
    assert w2["A0"] + w2["A0_clone"] < 1.5 * base["A0"]


# -------------------------------------------------------- Black-Litterman

def _bl_setup():
    cov = pd.DataFrame([[0.04, 0.01, 0.0], [0.01, 0.09, 0.02], [0.0, 0.02, 0.0225]],
                       index=list("XYZ"), columns=list("XYZ"))
    w_ref = pd.Series({"X": 0.5, "Y": 0.3, "Z": 0.2})
    return cov, w_ref


def test_implied_returns_make_reference_portfolio_optimal():
    cov, w_ref = _bl_setup()
    pi = opt.implied_returns(cov, w_ref, risk_aversion=3.0)
    w_star = np.linalg.solve(3.0 * cov.to_numpy(), pi.to_numpy())   # unconstrained MV optimum
    assert np.allclose(w_star, w_ref.to_numpy())


def test_black_litterman_no_views_returns_prior():
    cov, w_ref = _bl_setup()
    pi = opt.implied_returns(cov, w_ref)
    assert np.allclose(opt.black_litterman(cov, pi, []), pi)


def test_black_litterman_certain_view_holds_exactly():
    cov, w_ref = _bl_setup()
    pi = opt.implied_returns(cov, w_ref)
    mu = opt.black_litterman(cov, pi, [opt.View("Y", 0.15, confidence=1.0)])
    assert mu["Y"] == pytest.approx(0.15)
    rel = opt.black_litterman(cov, pi, [opt.View("X", 0.03, confidence=1.0, versus="Z")])
    assert rel["X"] - rel["Z"] == pytest.approx(0.03)


def test_black_litterman_confidence_interpolates():
    cov, w_ref = _bl_setup()
    pi = opt.implied_returns(cov, w_ref)
    lo = opt.black_litterman(cov, pi, [opt.View("Y", 0.20, 0.1)])["Y"]
    mid = opt.black_litterman(cov, pi, [opt.View("Y", 0.20, 0.5)])["Y"]
    hi = opt.black_litterman(cov, pi, [opt.View("Y", 0.20, 0.9)])["Y"]
    assert pi["Y"] < lo < mid < hi < 0.20
    # c = 0.5 puts the view and the prior on equal footing: halfway for a single-asset view
    assert mid == pytest.approx((pi["Y"] + 0.20) / 2)


def test_black_litterman_view_spills_over_to_correlated_assets():
    cov, w_ref = _bl_setup()
    pi = opt.implied_returns(cov, w_ref)
    mu = opt.black_litterman(cov, pi, [opt.View("Y", pi["Y"] + 0.05, 0.8)])
    assert mu["Z"] > pi["Z"]          # Z is positively correlated with Y
    assert mu["X"] > pi["X"]


def test_black_litterman_rejects_unknown_asset():
    cov, w_ref = _bl_setup()
    with pytest.raises(ValueError):
        opt.black_litterman(cov, opt.implied_returns(cov, w_ref), [opt.View("NOPE", 0.1)])


# ------------------------------------------------------------- turnover

def test_turnover_cap_limits_trading():
    mu = pd.Series({"A0": 0.05, "A1": 0.30, "A2": 0.06})
    cov = _rets().cov() * 252
    prev = {"A0": 0.6, "A1": 0.1, "A2": 0.3}
    free = opt.max_return_for_vol(mu, cov, 0.5)
    capped = opt.max_return_for_vol(mu, cov, 0.5, opt.Constraints(max_turnover=0.1, prev_weights=prev))
    assert opt.turnover(free, pd.Series(prev)) > 0.1
    assert opt.turnover(capped, pd.Series(prev)) <= 0.1 + 1e-6
    assert capped["A1"] > prev["A1"]          # still moves toward the better asset


def test_turnover_cap_ignored_without_previous_weights():
    cov = _rets().cov() * 252
    a = opt.min_variance(cov)
    b = opt.min_variance(cov, opt.Constraints(max_turnover=0.01))
    assert np.allclose(a, b)


def test_project_to_constraints_is_feasible_and_minimal():
    w = pd.Series({"A": 0.7, "B": 0.2, "C": 0.1})
    p = opt.project_to_constraints(w, opt.Constraints(max_weight=0.5))
    assert p.max() <= 0.5 + 1e-7 and p.sum() == pytest.approx(1)
    assert p["A"] == pytest.approx(0.5, abs=1e-6)
    assert p["B"] == pytest.approx(0.3, abs=1e-6) and p["C"] == pytest.approx(0.2, abs=1e-6)


def test_risk_parity_with_turnover_cap():
    cov = _rets(vols=(0.005, 0.02, 0.03)).cov() * 252
    prev = {"A0": 0.2, "A1": 0.4, "A2": 0.4}
    w = opt.risk_parity(cov, cons=opt.Constraints(max_turnover=0.1, prev_weights=prev))
    assert opt.turnover(w, pd.Series(prev)) <= 0.1 + 1e-6
    assert opt.risk_parity_error(w, cov) < opt.risk_parity_error(pd.Series(prev), cov)
    _ = risk
