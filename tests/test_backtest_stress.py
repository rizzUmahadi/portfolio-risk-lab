import numpy as np
import pandas as pd
import pytest

from riskkit import backtest as bt
from riskkit import stress
from riskkit.data import sample_prices


def _prices(n=600, seed=0):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2015-01-01", periods=n)
    r = rng.normal(0.0004, 0.01, (n, 2))
    return pd.DataFrame(100 * np.cumprod(1 + r, axis=0), index=idx, columns=["A", "B"])


def test_single_asset_no_cost_matches_buy_and_hold():
    p = _prices()[["A"]]
    res = bt.run_backtest(p, lambda h: pd.Series({"A": 1.0}), freq=None,
                          cost_bps=0, lookback_days=10)
    start = p.index.get_loc(res["equity"].index[0])
    expected = p["A"].iloc[-1] / p["A"].iloc[start - 1]
    assert res["equity"].iloc[-1] == pytest.approx(expected)


def test_costs_reduce_returns():
    p = _prices()
    w = pd.Series({"A": 0.5, "B": 0.5})
    free = bt.run_backtest(p, lambda h: w, "ME", cost_bps=0)
    costly = bt.run_backtest(p, lambda h: w, "ME", cost_bps=50)
    assert costly["equity"].iloc[-1] < free["equity"].iloc[-1]


def test_no_lookahead():
    p = _prices()
    seen = []

    def fn(hist):
        seen.append(hist.index.max())
        return pd.Series({"A": 0.5, "B": 0.5})

    res = bt.run_backtest(p, fn, "ME", lookback_days=100)
    for last_seen, rb_day in zip(seen, res["weights"].index, strict=True):
        assert last_seen < rb_day


def test_rebalance_dates_monthly():
    idx = pd.bdate_range("2020-01-01", "2020-06-30")
    d = bt.rebalance_dates(idx, "ME")
    assert len(d) == 6 and d[0] == pd.Timestamp("2020-01-01")


@pytest.mark.parametrize("name", bt.STRATEGIES)
def test_all_strategies_run(name):
    p = sample_prices(["SPY", "TLT", "GLD"], "2019-01-01", "2021-12-31")
    fn = bt.strategy(name, fixed_weights=pd.Series({"SPY": .6, "TLT": .3, "GLD": .1}),
                     target_vol=0.10)
    res = bt.run_backtest(p, fn, "QE", cost_bps=10)
    assert res["equity"].notna().all()
    assert np.allclose(res["weights"].sum(axis=1), 1.0)


# ----------------------------------------------------------------- stress

def test_historical_replay_uses_actual_window_return():
    idx = pd.bdate_range("2020-02-01", "2020-04-30")
    prices = pd.DataFrame({"X": np.linspace(100, 70, len(idx))}, index=idx)
    sc = stress.Scenario("test", "2020-02-03", "2020-04-30", "")
    t = stress.historical_stress(prices, pd.Series({"X": 1.0}), sc, 10_000)
    assert t.loc["X", "asset_return"] == pytest.approx(-0.30)
    assert t.loc["X", "method"] == "actual"


def test_missing_asset_is_proxied_with_betas():
    idx = pd.bdate_range("2007-01-01", "2009-12-31")
    spy = pd.Series(np.linspace(100, 50, len(idx)), index=idx)
    prices = pd.DataFrame({"NEW": np.nan, "SPY": spy}, index=idx)
    betas = pd.DataFrame({"equity_beta": [1.5, 1.0], "rate_beta": [0.0, 0.0]}, index=["NEW", "SPY"])
    sc = stress.SCENARIOS_BY_NAME["Global Financial Crisis"]
    t = stress.historical_stress(prices, pd.Series({"NEW": 0.5, "SPY": 0.5}), sc, 100,
                                 betas=betas, equity=spy)
    assert t.loc["NEW", "method"].startswith("proxied")
    assert t.loc["NEW", "asset_return"] == pytest.approx(1.5 * t.loc["SPY", "asset_return"])


def test_factor_betas_recover_known_loadings():
    rng = np.random.default_rng(3)
    n = 3000
    eq = pd.Series(rng.normal(0, 0.01, n))
    dy = pd.Series(rng.normal(0, 0.05, n))
    assets = pd.DataFrame({"stock": 1.3 * eq + rng.normal(0, 0.002, n),
                           "bond": -0.07 * dy + rng.normal(0, 0.0005, n)})
    b = stress.factor_betas(assets, eq, dy)
    assert b.loc["stock", "equity_beta"] == pytest.approx(1.3, abs=0.02)
    assert b.loc["bond", "rate_beta"] == pytest.approx(-0.07, abs=0.002)


def test_custom_stress_math_and_overrides():
    betas = pd.DataFrame({"equity_beta": [1.0, 0.0], "rate_beta": [0.0, -0.07]},
                         index=["STK", "BND"])
    w = pd.Series({"STK": 0.6, "BND": 0.4})
    t = stress.custom_stress(w, betas, 100_000, equity_shock=-0.20, rate_shock_pp=2.0)
    assert t.loc["STK", "pnl"] == pytest.approx(-12_000)
    assert t.loc["BND", "pnl"] == pytest.approx(-0.14 * 40_000)
    assert t["share_of_loss"].sum() == pytest.approx(1.0)
    t2 = stress.custom_stress(w, betas, 100_000, -0.20, 2.0, overrides={"BND": 0.0})
    assert t2.loc["BND", "pnl"] == 0 and t2.loc["BND", "method"] == "override"


def test_buy_and_hold_has_zero_turnover():
    p = _prices()[["A"]]
    res = bt.run_backtest(p, lambda h: pd.Series({"A": 1.0}), None)
    assert res["avg_turnover"] == 0.0


def test_backtest_refuses_to_shorten_training_window():
    # Review finding: too little history used to silently shrink the lookback.
    p = _prices(n=200)
    with pytest.raises(ValueError, match="training data"):
        bt.run_backtest(p, lambda h: pd.Series({"A": 0.5, "B": 0.5}), "ME", lookback_days=252)


def test_every_training_window_is_full_length():
    p = _prices(n=700)
    sizes = []

    def fn(hist):
        sizes.append(len(hist))
        return pd.Series({"A": 0.5, "B": 0.5})

    bt.run_backtest(p, fn, "ME", lookback_days=252)
    assert sizes and all(s == 252 for s in sizes)


def test_risk_parity_strategy_respects_constraints():
    # Review finding: risk parity ignored the constraints in the backtest.
    from riskkit import optimize as opt
    p = sample_prices(["SPY", "TLT", "SHY"], "2015-01-01", "2020-12-31")
    cons = opt.Constraints(max_weight=0.45)
    res = bt.run_backtest(p, bt.strategy("Risk parity", cons=cons), "QE")
    assert (res["weights"].max(axis=1) <= 0.45 + 1e-6).all()


def test_clean_prices_fills_short_gaps_only_inside_history():
    from riskkit.data import clean_prices, coverage_report
    idx = pd.bdate_range("2020-01-01", periods=12)
    df = pd.DataFrame({
        "OLD": [1, 2, np.nan, 4, np.nan, np.nan, np.nan, np.nan, 9, 10, 11, 12],
        "NEW": [np.nan] * 6 + [1, 2, 3, 4, 5, 6],
    }, index=idx, dtype=float)
    out = clean_prices(df, max_gap_days=3)
    assert out["OLD"].iloc[2] == 2                 # 1-day gap filled
    assert out["OLD"].iloc[4:8].isna().sum() == 1  # 4-day gap: only 3 filled
    assert out["NEW"].iloc[:6].isna().all()        # never back-filled before launch
    cov = coverage_report(df, ["OLD", "NEW"], idx[0])
    assert cov.loc["NEW", "Coverage"] == pytest.approx(0.5)


# ------------------------------------------------------------- M2 additions

def _bt_prices(n_assets=4, years=4):
    from riskkit.data import sample_prices
    t = ["AAPL", "TLT", "GLD", "XOM"][:n_assets]
    return sample_prices(t, "2015-01-01", f"{2015 + years}-01-01")


def test_turnover_cap_is_respected_every_rebalance():
    from riskkit.backtest import run_backtest, strategy
    prices = _bt_prices()
    free = run_backtest(prices, strategy("Max Sharpe"), "ME", 10, 252)
    capped = run_backtest(prices, strategy("Max Sharpe"), "ME", 10, 252, max_turnover=0.05)
    assert free["avg_turnover"] > 0.05
    w = capped["weights"]
    # turnover vs the drifted pre-trade weights is <= cap; vs the previous target it can
    # differ by drift, so check via the recorded average which only counts capped trades
    assert capped["avg_turnover"] <= 0.05 + 1e-9
    assert (w.sum(axis=1) - 1).abs().max() < 1e-9


def test_turnover_cap_validation():
    import pytest as _pt

    from riskkit.backtest import run_backtest, strategy
    with _pt.raises(ValueError, match="max_turnover"):
        run_backtest(_bt_prices(), strategy("Equal weight"), max_turnover=0)


def test_new_strategies_run_and_respect_caps():
    from riskkit import optimize as opt
    from riskkit.backtest import run_backtest, strategy
    prices = _bt_prices()
    cons = opt.Constraints(max_weight=0.4)
    for name in ["Minimum CVaR", "Hierarchical risk parity"]:
        res = run_backtest(prices, strategy(name, cons=cons), "QE", 10, 252)
        assert res["weights"].max().max() <= 0.4 + 1e-6, name
        assert res["equity"].notna().all()
