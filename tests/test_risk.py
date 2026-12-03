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


def test_kupiec_accepts_correct_rate_and_rejects_wrong_one():
    _, p_ok = risk.kupiec_pof(1000, 50, 0.05)
    _, p_bad = risk.kupiec_pof(1000, 100, 0.05)
    assert p_ok == pytest.approx(1.0)
    assert p_bad < 0.001


def test_kupiec_zero_exceptions():
    lr, p = risk.kupiec_pof(500, 0, 0.05)
    assert lr > 0 and p < 0.001


def test_var_backtest_on_iid_normal_is_calibrated():
    rng = np.random.default_rng(5)
    r = pd.Series(rng.normal(0, 0.01, 3000), index=_dates(3000))
    res = risk.var_backtest(r, alpha=0.05, window=250)
    assert res["exception_rate"] == pytest.approx(0.05, abs=0.012)
    assert res["kupiec_pvalue"] > 0.01
    # VaR on day t must only use data before day t
    t = res["var"].index[0]
    pos = r.index.get_loc(t)
    assert res["var"].iloc[0] == pytest.approx(-np.quantile(r.iloc[pos - 250:pos], 0.05), rel=1e-6)


def test_sortino_ignores_upside():
    up = pd.Series([0.02, -0.01] * 100)
    more_up = pd.Series([0.05, -0.01] * 100)
    # adding upside raises return but not downside deviation
    assert risk.sortino_ratio(more_up) > risk.sortino_ratio(up)


def test_tracking_error_zero_for_identical_series():
    rng = np.random.default_rng(0)
    b = pd.Series(rng.normal(0, 0.01, 300), index=_dates(300))
    assert risk.tracking_error(b, b) == pytest.approx(0.0)
    assert risk.rolling_beta(2 * b, b, 60).iloc[-1] == pytest.approx(2.0)


def test_performance_table_shape():
    rng = np.random.default_rng(1)
    b = pd.Series(rng.normal(0.0003, 0.01, 500), index=_dates(500))
    p = 0.5 * b + pd.Series(rng.normal(0, 0.003, 500), index=_dates(500))
    t = risk.performance_table(p, b, 0.02)
    assert list(t.columns) == ["Portfolio", "Benchmark"]
    assert t.loc["Beta", "Benchmark"] == pytest.approx(1.0)
    assert t.loc["Beta", "Portfolio"] == pytest.approx(0.5, abs=0.05)


def test_parametric_es_matches_closed_form():
    from scipy.stats import norm
    rng = np.random.default_rng(9)
    r = pd.Series(rng.normal(0, 0.01, 200_000))
    es = risk.parametric_es(r, 0.05)
    assert es == pytest.approx(r.std() * norm.pdf(norm.ppf(0.05)) / 0.05, rel=0.01)
    assert es > risk.parametric_var(r, 0.05)
