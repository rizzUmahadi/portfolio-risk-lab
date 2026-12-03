"""Volatility forecasting and regime detection: correctness, reference
implementations and, above all, no look-ahead."""
import numpy as np
import pandas as pd
import pytest

from riskkit import forecast as fc
from riskkit import regimes as rg


def _garch_sample(n=3000, omega=2e-6, alpha=0.08, beta=0.90, seed=1):
    rng = np.random.default_rng(seed)
    h = omega / (1 - alpha - beta)
    r = np.empty(n)
    for t in range(n):
        r[t] = np.sqrt(h) * rng.standard_normal()
        h = omega + alpha * r[t] ** 2 + beta * h
    return pd.Series(r, index=pd.bdate_range("2008-01-01", periods=n))


def _hmm_sample(n=3000, seed=3):
    rng = np.random.default_rng(seed)
    A = np.array([[0.98, 0.02], [0.05, 0.95]])
    s, xs, st = 0, [], []
    for _ in range(n):
        s = rng.choice(2, p=A[s])
        st.append(s)
        xs.append(rng.normal([0.0005, -0.001][s], [0.007, 0.025][s]))
    return pd.Series(xs, index=pd.bdate_range("2010-01-01", periods=n)), np.array(st)


# ------------------------------------------------------------------ GARCH

def test_garch_recovers_true_parameters():
    p = fc.fit_garch(_garch_sample())
    assert p["alpha"] == pytest.approx(0.08, abs=0.03)
    assert p["beta"] == pytest.approx(0.90, abs=0.04)
    assert p["persistence"] < 1


def test_garch_matches_arch_package():
    arch = pytest.importorskip("arch")
    r = _garch_sample()
    mine = fc.fit_garch(r)
    ref = arch.arch_model(r.to_numpy() * 100, mean="Constant", vol="GARCH", p=1, q=1,
                          dist="normal").fit(disp="off")
    assert mine["alpha"] == pytest.approx(ref.params["alpha[1]"], abs=1e-3)
    assert mine["beta"] == pytest.approx(ref.params["beta[1]"], abs=1e-3)
    assert mine["omega"] * 1e4 == pytest.approx(ref.params["omega"], rel=1e-2)
    assert mine["loglik"] == pytest.approx(ref.loglikelihood + len(r) * np.log(100), abs=0.05)


def test_garch_filter_is_the_recursion():
    e = np.random.default_rng(0).normal(size=40) * 0.01
    h = fc._garch_filter(e, 1e-6, 0.1, 0.85, 1e-4)
    ref = [1e-4]
    for t in range(40):
        ref.append(1e-6 + 0.1 * e[t] ** 2 + 0.85 * ref[-1])
    assert np.allclose(h, ref, rtol=1e-12)


# ---------------------------------------------------------- walk-forward

def test_no_lookahead_changing_the_future_leaves_past_forecasts_unchanged():
    r = _garch_sample(1400)
    f1 = fc.walk_forward_forecasts(r, min_train=750, refit_every=63)
    r2 = r.copy()
    cut = r.index[1100]
    r2[r2.index >= cut] *= 5          # a crash that hasn't happened yet
    f2 = fc.walk_forward_forecasts(r2, min_train=750, refit_every=63)
    before = f1.index[f1.index <= cut]          # forecast for `cut` is made before it
    pd.testing.assert_frame_equal(f1.loc[before], f2.loc[before])
    assert not np.allclose(f1.iloc[-1], f2.iloc[-1])


def test_forecasts_are_positive_and_cover_the_test_period():
    r = _garch_sample(1200)
    f = fc.walk_forward_forecasts(r, min_train=750, refit_every=100)
    assert f.index[0] == r.index[750] and f.index[-1] == r.index[-1]
    assert (f.dropna() > 0).all().all()
    assert list(f.columns) == fc.MODELS


def test_garch_beats_constant_variance_on_garch_data():
    r = _garch_sample(3000)
    f = fc.walk_forward_forecasts(r, models=["Long-run average", "EWMA (0.94)", "GARCH(1,1)"])
    tbl = fc.evaluate_forecasts(f, r)
    assert tbl.index[0] == "GARCH(1,1)"
    assert tbl.loc["Long-run average", "QLIKE"] > tbl.loc["GARCH(1,1)", "QLIKE"]


def test_too_little_history_raises():
    with pytest.raises(ValueError, match="at least"):
        fc.walk_forward_forecasts(_garch_sample(500))


# ---------------------------------------------------------- loss and DM test

def test_qlike_is_minimised_at_the_true_variance():
    rng = np.random.default_rng(0)
    true_h = 1e-4
    proxy = true_h * rng.chisquare(1, 200_000)
    losses = {h: fc.qlike(proxy, np.full_like(proxy, h)).mean() for h in [0.5e-4, 1e-4, 2e-4]}
    assert min(losses, key=losses.get) == 1e-4


def test_diebold_mariano_detects_a_real_difference_and_not_noise():
    rng = np.random.default_rng(1)
    a = rng.normal(0, 1, 2000)
    stat, p = fc.diebold_mariano(a, a + 0.2 + rng.normal(0, 0.1, 2000))
    assert stat < 0 and p < 1e-6
    _, p_same = fc.diebold_mariano(a, a + rng.normal(0, 0.1, 2000))
    assert p_same > 0.01


# ------------------------------------------------------------------ HMM

def test_hmm_recovers_states_and_parameters():
    x, true_states = _hmm_sample()
    p = rg.fit_hmm(x)
    assert p["vols"][0] == pytest.approx(0.007, rel=0.05)
    assert p["vols"][1] == pytest.approx(0.025, rel=0.08)
    assert p["A"][0, 0] == pytest.approx(0.98, abs=0.01)
    _, smooth = rg.state_probabilities(x, p)
    accuracy = ((smooth["Stressed"] > 0.5).astype(int).to_numpy() == true_states).mean()
    assert accuracy > 0.93


@pytest.mark.filterwarnings("ignore::DeprecationWarning")
def test_hmm_matches_hmmlearn_likelihood():
    hmm = pytest.importorskip("hmmlearn.hmm")
    x, _ = _hmm_sample()
    mine = rg.fit_hmm(x)
    ref = hmm.GaussianHMM(2, "full", n_iter=2000, tol=1e-10, random_state=0)
    xs = (x.to_numpy() * 100).reshape(-1, 1)
    ref.fit(xs)
    assert mine["loglik"] >= ref.score(xs) + len(x) * np.log(100) - 1e-3


def test_filtered_probabilities_do_not_use_the_future():
    x, _ = _hmm_sample(1500)
    p = rg.fit_hmm(x)
    f_all, _ = rg.state_probabilities(x, p)
    f_part, _ = rg.state_probabilities(x.iloc[:1000], p)
    pd.testing.assert_frame_equal(f_all.iloc[:1000], f_part)


def test_walk_forward_filtered_uses_only_past_parameters():
    x, _ = _hmm_sample(1300)
    wf = rg.walk_forward_filtered(x, min_train=750, refit_every=250)
    x2 = x.copy()
    x2.iloc[1100:] *= 4
    wf2 = rg.walk_forward_filtered(x2, min_train=750, refit_every=250)
    pd.testing.assert_frame_equal(wf.iloc[: 1000 - 750], wf2.iloc[: 1000 - 750])
    assert wf.index[0] == x.index[750]


def test_regime_summary_shows_higher_vol_in_stress():
    x, _ = _hmm_sample()
    p = rg.fit_hmm(x)
    _, smooth = rg.state_probabilities(x, p)
    assets = pd.DataFrame({"A": x, "B": x * 0.5 + 0.001})
    tbl = rg.regime_summary(x, assets, smooth)
    assert tbl.loc["Stressed", "Volatility"] > 2 * tbl.loc["Calm", "Volatility"]
    assert tbl["Share of days"].sum() == pytest.approx(1.0)


def test_next_day_forecast_matches_garch_recursion():
    r = _garch_sample(1500)
    nd = fc.next_day_forecast(r, models=["EWMA (0.94)", "GARCH(1,1)"])
    p = fc.fit_garch(r)
    assert nd["GARCH(1,1)"] == pytest.approx(fc.garch_variance_path(r.to_numpy(), p)[-1], rel=1e-9)
    ew = r.pow(2).iloc[:30].mean()
    for x in r.to_numpy()[:-1]:
        ew = 0.94 * ew + 0.06 * x ** 2
    ew = 0.94 * ew + 0.06 * r.iloc[-1] ** 2
    assert nd["EWMA (0.94)"] == pytest.approx(ew, rel=1e-9)
