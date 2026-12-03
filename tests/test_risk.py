import numpy as np
import pandas as pd
import pytest

from riskkit import risk


def _dates(n):
    return pd.bdate_range("2020-01-01", periods=n)


def test_beta_of_levered_asset_is_two():
    rng = np.random.default_rng(0)
    m = pd.Series(rng.normal(0, 0.01, 500), index=_dates(500))
    assert risk.beta(2 * m, m) == pytest.approx(2.0)
    assert risk.beta(m, m) == pytest.approx(1.0)


def test_annualized_vol_matches_formula():
    r = pd.Series([0.01, -0.01] * 50)
    expected = r.std(ddof=1) * np.sqrt(252)
    assert risk.annualized_vol(r) == pytest.approx(expected)


def test_max_drawdown_known_path():
    prices = pd.Series([100, 120, 60, 90, 130], index=_dates(5), dtype=float)
    r = prices.pct_change().dropna()
    dd = risk.max_drawdown(r)
    assert dd.max_drawdown == pytest.approx(-0.5)        # 120 -> 60
    assert dd.peak_date == prices.index[1]
    assert dd.trough_date == prices.index[2]
    assert dd.recovery_date == prices.index[4]            # back above 120 at 130


def test_drawdown_counts_loss_on_first_day():
    r = pd.Series([-0.1, 0.05], index=_dates(2))
    assert risk.max_drawdown(r).max_drawdown == pytest.approx(-0.1)


def test_historical_var_and_es():
    r = pd.Series(np.linspace(-0.10, 0.09, 20))   # -10%, -9%, ..., +9%
    var = risk.historical_var(r, alpha=0.05)
    es = risk.historical_es(r, alpha=0.05)
    assert var == pytest.approx(-np.quantile(r, 0.05))
    assert es >= var                                   # ES is always at least VaR
    assert es == pytest.approx(0.10)                    # only the -10% day is beyond


def test_monte_carlo_var_close_to_parametric_for_normal_data():
    rng = np.random.default_rng(1)
    cov = np.array([[1.0, 0.3], [0.3, 1.0]]) * 0.01 ** 2
    data = rng.multivariate_normal([0, 0], cov, size=5000)
    rets = pd.DataFrame(data, columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    mc_var, mc_es, sims = risk.monte_carlo_var(rets, w, n_sims=200_000, dist="normal")
    p_var = risk.parametric_var(risk.portfolio_returns(rets, w))
    assert mc_var == pytest.approx(p_var, rel=0.03)
    assert mc_es > mc_var


def test_student_t_has_fatter_tail_than_normal():
    rng = np.random.default_rng(2)
    rets = pd.DataFrame(rng.normal(0, 0.01, (2000, 2)), columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    var_n = risk.monte_carlo_var(rets, w, alpha=0.005, n_sims=200_000, dist="normal")[0]
    var_t = risk.monte_carlo_var(rets, w, alpha=0.005, n_sims=200_000, dist="t", df=4)[0]
    assert var_t > var_n


def test_risk_contributions_sum_to_vol_and_equal_when_symmetric():
    cov = pd.DataFrame(np.eye(3) * 0.04, index=list("ABC"), columns=list("ABC"))
    w = pd.Series(1 / 3, index=list("ABC"))
    rc = risk.risk_contributions(w, cov)
    port_vol = np.sqrt(w @ cov @ w)
    assert rc["vol_contribution"].sum() == pytest.approx(port_vol)
    assert rc["pct_of_risk"].sum() == pytest.approx(1.0)
    assert np.allclose(rc["pct_of_risk"], 1 / 3)


def test_small_weight_can_be_large_share_of_risk():
    # 10% in a very volatile asset, 90% in a quiet one
    cov = pd.DataFrame([[0.6 ** 2, 0], [0, 0.03 ** 2]], index=["X", "Bond"], columns=["X", "Bond"])
    rc = risk.risk_contributions(pd.Series({"X": 0.1, "Bond": 0.9}), cov)
    assert rc.loc["X", "pct_of_risk"] > 0.8   # 10% of money, ~83% of risk


def test_diversification_ratio_is_one_for_perfect_correlation():
    vols = np.array([0.2, 0.3])
    cov = pd.DataFrame(np.outer(vols, vols), index=["A", "B"], columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    assert risk.diversification_ratio(w, cov) == pytest.approx(1.0)


def test_risk_report_runs_on_sample_data():
    from riskkit.data import sample_prices
    prices = sample_prices(["AAPL", "SPY", "TLT"], "2018-01-01", "2023-12-31")
    w = pd.Series({"AAPL": 0.4, "SPY": 0.3, "TLT": 0.3})
    rep = risk.risk_report(prices, w, prices["SPY"], portfolio_value=100_000, n_sims=2000)
    assert 0 < rep["ann_vol"] < 1
    assert rep["drawdown"].max_drawdown < 0
    assert rep["risk_contrib"]["pct_of_risk"].sum() == pytest.approx(1.0)
    # bonds should be the least correlated with Apple
    assert rep["corr"].loc["AAPL", "TLT"] < rep["corr"].loc["AAPL", "SPY"]
