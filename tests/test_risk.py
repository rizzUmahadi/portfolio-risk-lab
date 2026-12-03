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


def test_var_backtest_covers_every_model():
    # Review finding: only the historical model used to be validated.
    rng = np.random.default_rng(6)
    r = pd.Series(rng.normal(0, 0.01, 2000), index=_dates(2000))
    res = risk.var_backtest(r, 0.05)
    assert set(res["table"].index) == {"Historical", "Normal", "Student-t", "EWMA"}
    for model in res["table"].index:          # all are well specified for iid normal data
        assert res["table"].loc[model, "Kupiec p-value"] > 0.01, model
    # every model is scored on exactly the same days
    assert res["exceptions"].notna().all().all()


def test_var_backtest_flags_volatility_regime_change():
    # calm then turbulent: static-window models lag, EWMA adapts quickly
    rng = np.random.default_rng(7)
    r = pd.Series(np.r_[rng.normal(0, 0.005, 1000), rng.normal(0, 0.02, 400)], index=_dates(1400))
    tbl = risk.var_backtest(r, 0.05)["table"]
    assert tbl.loc["Normal", "Breaches"] > tbl.loc["EWMA", "Breaches"]


def test_christoffersen_detects_clustering():
    iid = pd.Series(np.random.default_rng(1).random(2000) < 0.05)
    clustered = pd.Series(np.zeros(2000, dtype=bool))
    for start in range(100, 2000, 200):   # ten clusters of ten breaches in a row
        clustered.iloc[start:start + 10] = True
    assert risk.christoffersen_independence(iid)[1] > 0.05
    assert risk.christoffersen_independence(clustered)[1] < 0.001


def test_monte_carlo_cannot_lose_more_than_100_percent():
    # Review finding: normal / t *simple* returns could fall below -100%.
    rng = np.random.default_rng(3)
    rets = pd.DataFrame(np.clip(rng.normal(0, 0.25, (500, 2)), -0.9, None), columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    sims = risk.simulate_portfolio_returns(rets, w, n_sims=50_000, horizon_days=21, dist="t", df=3)
    assert sims.min() >= -1.0


def test_monte_carlo_uses_constant_weights_like_historical():
    # Review finding: MC was buy-and-hold over the horizon while historical VaR
    # compounds constant-weight daily portfolio returns. With one asset up 1%
    # every day and one down 1%, a daily-rebalanced 50/50 mix earns ~0 each day,
    # whereas buy-and-hold drifts. Both engines must now agree.
    n = 300
    rets = pd.DataFrame({"A": np.full(n, 0.01), "B": np.full(n, -0.01)}, index=_dates(n))
    w = pd.Series({"A": 0.5, "B": 0.5})
    hist_10d = (1 + risk.portfolio_returns(rets, w)).rolling(10).apply(np.prod, raw=True).dropna() - 1
    sims = risk.simulate_portfolio_returns(rets, w, n_sims=2000, horizon_days=10, dist="normal")
    log_mix = 0.5 * np.expm1(np.log1p(0.01)) + 0.5 * np.expm1(np.log1p(-0.01))
    assert np.allclose(sims, (1 + log_mix) ** 10 - 1, atol=1e-4)   # 1e-12 jitter in the Cholesky
    assert np.allclose(hist_10d, (1 + log_mix) ** 10 - 1, atol=1e-9)
    buy_and_hold = 0.5 * 1.01 ** 10 + 0.5 * 0.99 ** 10 - 1
    assert abs(sims.mean() - buy_and_hold) > 1e-4


def test_mc_confidence_interval_shrinks_with_more_scenarios():
    rng = np.random.default_rng(4)
    rets = pd.DataFrame(rng.normal(0, 0.01, (1000, 2)), columns=["A", "B"])
    w = pd.Series({"A": 0.5, "B": 0.5})
    small = risk.simulate_portfolio_returns(rets, w, n_sims=2_000)
    big = risk.simulate_portfolio_returns(rets, w, n_sims=200_000)
    lo_s, hi_s = risk.quantile_confidence_interval(small, 0.05)
    lo_b, hi_b = risk.quantile_confidence_interval(big, 0.05)
    assert hi_b - lo_b < (hi_s - lo_s) / 4
    assert lo_b < -np.quantile(big, 0.05) < hi_b


def test_sharpe_standard_definition():
    r = pd.Series([0.01, -0.005, 0.002, 0.004] * 100)
    rf = 0.02
    d = (1 + rf) ** (1 / 252) - 1
    assert risk.sharpe_ratio(r, rf) == pytest.approx((r - d).mean() / r.std() * np.sqrt(252))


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


# ------------------------------------------------------- block bootstrap

def test_bootstrap_resamples_only_historical_days():
    r = pd.DataFrame({"A": [0.01, -0.02, 0.03, 0.0], "B": [0.0, 0.01, -0.01, 0.02]})
    w = pd.Series({"A": 0.5, "B": 0.5})
    sims = risk.simulate_portfolio_returns(r, w, n_sims=500, horizon_days=1, dist="bootstrap")
    assert set(np.round(sims, 12)) <= set(np.round((r @ w).to_numpy(), 12))


def test_block_bootstrap_keeps_autocorrelation():
    # AR(1) returns with strong positive autocorrelation: multi-day variance is
    # much larger than horizon x daily variance. iid resampling misses that.
    rng = np.random.default_rng(0)
    n, phi = 20_000, 0.6
    e = rng.normal(0, 0.01, n)
    x = np.zeros(n)
    for t in range(1, n):
        x[t] = phi * x[t - 1] + e[t]
    r = pd.DataFrame({"A": x})
    w = pd.Series({"A": 1.0})
    h = 10
    true_var = pd.Series(x).rolling(h).sum().var()
    iid = risk.bootstrap_portfolio_returns(r, w, 40_000, h, block_length=1.0)
    block = risk.bootstrap_portfolio_returns(r, w, 40_000, h, block_length=50.0)
    assert abs(np.log1p(block).var() / true_var - 1) < abs(np.log1p(iid).var() / true_var - 1)
    assert np.log1p(iid).var() < 0.5 * true_var


def test_stationary_bootstrap_block_length():
    rng = np.random.default_rng(1)
    idx = risk.stationary_bootstrap_indices(10_000, 2000, 50, 8.0, rng)
    continues = (np.diff(idx, axis=1) == 1).mean()
    assert continues == pytest.approx(1 - 1 / 8, abs=0.01)


# --------------------------------------------------------- factor risk

def test_factor_decomposition_recovers_exposures_and_sums():
    rng = np.random.default_rng(2)
    n = 5000
    f = pd.DataFrame({"Mkt": rng.normal(0, 0.01, n), "Rates": rng.normal(0, 0.05, n)})
    assets = pd.DataFrame({
        "Stock": 1.2 * f["Mkt"] + rng.normal(0, 0.008, n),
        "Bond": -0.07 * f["Rates"] + rng.normal(0, 0.001, n),
    })
    w = pd.Series({"Stock": 0.6, "Bond": 0.4})
    res = risk.factor_risk_decomposition(assets, f, w)
    assert res["exposures"]["Mkt"] == pytest.approx(0.72, abs=0.02)
    assert res["exposures"]["Rates"] == pytest.approx(-0.028, abs=0.002)
    assert res["pct_of_variance"].sum() == pytest.approx(1.0)
    # the factor model's vol should be close to the realised vol
    assert res["model_vol"] == pytest.approx(res["sample_vol"], rel=0.05)


def test_factor_decomposition_pure_factor_has_no_specific_risk():
    rng = np.random.default_rng(3)
    f = pd.DataFrame({"Mkt": rng.normal(0, 0.01, 2000)})
    assets = pd.DataFrame({"ETF": 1.0 * f["Mkt"]})
    res = risk.factor_risk_decomposition(assets, f, pd.Series({"ETF": 1.0}))
    assert res["pct_of_variance"]["Specific (stock-level)"] == pytest.approx(0.0, abs=1e-12)
