import numpy as np
import pandas as pd
import pytest

from riskkit.data import sample_prices, sample_volumes
from riskkit.liquidity import dollar_adv, liquidity_profile, sqrt_impact


def _flat(n=100, price=50.0, shares=1_000_000, vol=0.02, seed=0):
    idx = pd.bdate_range("2024-01-01", periods=n)
    rng = np.random.default_rng(seed)
    p = pd.DataFrame({"A": price * np.cumprod(1 + vol * rng.standard_normal(n))}, index=idx)
    v = pd.DataFrame({"A": np.full(n, shares)}, index=idx)
    return p, v


def test_dollar_adv_is_price_times_volume():
    p, v = _flat()
    assert dollar_adv(p, v, 60)["A"] == pytest.approx((p["A"] * 1e6).tail(60).mean())


def test_impact_scales_with_square_root_of_size():
    c1 = sqrt_impact(1e6, 1e8, 0.02)
    c4 = sqrt_impact(4e6, 1e8, 0.02)
    assert c4 / c1 == pytest.approx(2.0)
    # 1% of ADV with 2% daily vol -> 0.02 * 0.1 = 20 bps
    assert c1 == pytest.approx(0.002)


def test_days_to_liquidate_is_linear_in_size():
    p, v = _flat()
    w = pd.Series({"A": 1.0})
    adv = dollar_adv(p, v)["A"]
    small = liquidity_profile(w, adv, p, v, participation=0.2)
    big = liquidity_profile(w, 3 * adv, p, v, participation=0.2)
    assert small["table"].loc["A", "Days to liquidate"] == pytest.approx(5.0)
    assert big["table"].loc["A", "Days to liquidate"] == pytest.approx(15.0)
    assert big["days_all"] == 15
    # in 5 days you can sell 5 * 20% * ADV = one ADV, i.e. a third of the position
    assert big["liquidated"][5] == pytest.approx(1 / 3)
    assert big["liquidated"][20] == pytest.approx(1.0)


def test_zero_volume_means_never_liquid():
    p, v = _flat()
    v["A"] = 0
    out = liquidity_profile(pd.Series({"A": 1.0}), 1e6, p, v)
    assert np.isinf(out["table"].loc["A", "Days to liquidate"])
    assert out["liquidated"][20] == 0


def test_validation():
    p, v = _flat()
    with pytest.raises(ValueError, match="Participation"):
        liquidity_profile(pd.Series({"A": 1.0}), 1e6, p, v, participation=0)
    with pytest.raises(ValueError, match="No volume"):
        liquidity_profile(pd.Series({"B": 1.0}), 1e6, p.rename(columns={"A": "B"}), v)


def test_sample_volumes_shape_and_etf_more_liquid_than_reit():
    p = sample_prices(["SPY", "VNQ", "^TNX"], "2023-01-01", "2024-01-01")
    v = sample_volumes(p)
    assert list(v.columns) == ["SPY", "VNQ"]
    adv = dollar_adv(p[["SPY", "VNQ"]], v)
    assert adv["SPY"] > 10 * adv["VNQ"]
