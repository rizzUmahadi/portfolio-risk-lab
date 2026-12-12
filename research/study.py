"""Does dynamic risk forecasting reduce drawdowns and tail risk after costs?

A pre-specified, out-of-sample comparison of static allocations with
forecast-driven and regime-driven overlays. Everything that could be tuned is
fixed in `StudyConfig` before the study runs on real data (see docs/RESEARCH.md),
so the results can't be the product of trying settings until one wins.

Design
------
* Universe: liquid asset-class ETFs (stocks, bonds, credit, real estate, gold),
  chosen for their asset class, not their past returns, which limits
  survivorship bias. Plus cash earning the 3-month T-bill rate.
* Walk-forward: every month each strategy sees only the previous `lookback`
  trading days. Costs are charged on every trade, including moves into cash.
* Overlays scale a risk-parity base portfolio between 0% and 100% invested
  (no leverage); the rest sits in cash. The risk target is the base portfolio's
  own realised volatility over the training window, so on average the overlays
  are about fully invested and the comparison is like for like.
* Controls: holding less risk mechanically lowers drawdown and tail loss, so
  each overlay is also compared with the base portfolio held at the overlay's
  own average invested share, rebalanced monthly. If an overlay beats that
  control, the gain came from *when* it cut risk, not from holding more cash.
* Tests: paired stationary block bootstrap of the differences (Sharpe, max
  drawdown, expected shortfall), Holm-corrected across the overlays.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np
import pandas as pd

from riskkit import backtest as bt
from riskkit import forecast as fc
from riskkit import optimize as opt
from riskkit import regimes as rg
from riskkit.risk import historical_es, max_drawdown, stationary_bootstrap_indices

CASH = "CASH"
TD = 252


@dataclass(frozen=True)
class StudyConfig:
    universe: tuple[str, ...] = ("SPY", "EFA", "EEM", "IEF", "TLT", "LQD", "VNQ", "GLD")
    start: str = "2004-12-01"          # data start; the first test month is `lookback` days later
    lookback: int = 756                 # 3 years of daily data for every model
    cov_window: int = 252               # covariance for the static optimizers: last year only
    freq: str = "ME"                    # rebalance monthly
    cost_bps: float = 10.0              # per dollar traded
    shrinkage: float = 0.2
    max_weight: float = 0.40            # cap for the optimizing strategies
    hmm_stress_exposure: float = 0.5    # invested share when certainly in the stressed regime
    garch_horizon: int = 21             # forecast the average variance over the next month
    n_boot: int = 2000
    block: float = 21.0                 # mean bootstrap block length (days)
    seed: int = 0
    crises: tuple[tuple[str, str, str], ...] = (
        ("Global financial crisis", "2008-09-01", "2009-03-09"),
        ("Euro crisis / US downgrade", "2011-07-22", "2011-10-03"),
        ("Covid crash", "2020-02-19", "2020-03-23"),
        ("2022 rate shock", "2022-01-03", "2022-10-12"),
    )
    baseline: str = "Risk parity"
    overlays: tuple[str, ...] = ("Vol target (EWMA)", "Vol target (GARCH)",
                                 "Vol target (gradient boosting)", "HMM regime")
    statics: tuple[str, ...] = ("Equal weight (buy & hold)", "Equal weight", "Minimum variance",
                                "Risk parity", "Minimum CVaR")
    extra: dict = field(default_factory=dict)


# ------------------------------------------------------------------ data

def cash_returns(index: pd.DatetimeIndex, tbill_yield_pct: pd.Series | None, default_rate: float = 0.02):
    """Daily cash return from the 13-week T-bill yield (percent, annual). Each day
    earns the yield known at the previous close."""
    if tbill_yield_pct is None or tbill_yield_pct.dropna().empty:
        return pd.Series(default_rate / TD, index=index)
    y = tbill_yield_pct.reindex(index).ffill().bfill()
    return (y.shift(1).bfill() / 100 / TD).clip(lower=0)


def add_cash(prices: pd.DataFrame, cash_r: pd.Series) -> pd.DataFrame:
    out = prices.copy()
    out[CASH] = (1 + cash_r.reindex(out.index).fillna(0)).cumprod()
    return out


# ------------------------------------------------------------- strategies

def _risky(hist: pd.DataFrame) -> pd.DataFrame:
    return hist.drop(columns=[CASH], errors="ignore")


def _with_cash(w: pd.Series, columns, exposure: float = 1.0) -> pd.Series:
    out = pd.Series(0.0, index=columns)
    out[w.index] = w.to_numpy() * exposure
    if CASH in out.index:
        out[CASH] = 1.0 - out.drop(CASH).sum()
    return out


def _cov(hist: pd.DataFrame, cfg: StudyConfig) -> pd.DataFrame:
    return opt.estimate_inputs(hist.tail(cfg.cov_window), cfg.shrinkage)[1]


def garch_avg_variance(port_r: pd.Series, horizon: int) -> float:
    """Average daily variance over the next `horizon` days from GARCH(1,1):
    E[h_{t+k}] = s2 + p^(k-1) (h_{t+1} - s2), p = alpha + beta."""
    p = fc.fit_garch(port_r.to_numpy())
    h1 = fc.garch_variance_path(port_r.to_numpy(), p)[-1]
    pers = p["persistence"]
    s2 = p["omega"] / max(1 - pers, 1e-6)
    k = np.arange(horizon)
    return float(np.mean(s2 + pers ** k * (h1 - s2)))


class Overlay:
    """Risk-parity base scaled by exposure = min(1, target vol / forecast vol), or
    by the HMM stressed-regime probability. Remembers the last HMM fit as a warm
    start (parameters only: the fit itself uses only the current window)."""

    def __init__(self, kind: str, cfg: StudyConfig):
        self.kind, self.cfg = kind, cfg
        self._hmm: dict | None = None
        self.exposures: dict[pd.Timestamp, float] = {}

    def __call__(self, hist: pd.DataFrame) -> pd.Series:
        risky = _risky(hist)
        base = opt.risk_parity(_cov(risky, self.cfg))
        port = risky @ base                     # base portfolio over the training window
        target_var = float(port.var())
        if self.kind == "Vol target (EWMA)":
            f = fc.next_day_forecast(port, models=["EWMA (0.94)"])["EWMA (0.94)"]
        elif self.kind == "Vol target (GARCH)":
            f = garch_avg_variance(port, self.cfg.garch_horizon)
        elif self.kind == "Vol target (gradient boosting)":
            f = fc.next_day_forecast(port, models=["Gradient boosting"], seed=self.cfg.seed)["Gradient boosting"]
        elif self.kind == "HMM regime":
            f = None
        else:
            raise ValueError(self.kind)
        if f is None:
            self._hmm = rg.fit_hmm(port, 2, init_params=self._hmm)
            p_stress = float(rg.state_probabilities(port, self._hmm)[0].iloc[-1, -1])
            exposure = 1 - (1 - self.cfg.hmm_stress_exposure) * p_stress
        else:
            exposure = float(min(1.0, np.sqrt(target_var / f))) if f > 0 else 1.0
        self.exposures[hist.index[-1]] = exposure
        return _with_cash(base, hist.columns, exposure)


def fixed_exposure(cfg: StudyConfig, exposure: float):
    """Control: the risk-parity base at a constant invested share."""
    def fn(hist):
        return _with_cash(opt.risk_parity(_cov(_risky(hist), cfg)), hist.columns, exposure)
    return fn


def static_strategy(name: str, cfg: StudyConfig):
    cons = opt.Constraints(max_weight=cfg.max_weight)

    def fn(hist):
        risky = _risky(hist)
        if name == "Equal weight":
            w = pd.Series(1 / risky.shape[1], index=risky.columns)
        elif name == "Minimum variance":
            w = opt.min_variance(_cov(risky, cfg), cons)
        elif name == "Risk parity":
            w = opt.risk_parity(_cov(risky, cfg))
        elif name == "Minimum CVaR":
            w = opt.min_cvar(risky.tail(cfg.cov_window), 0.05, cons)
        else:
            raise ValueError(name)
        return _with_cash(w, hist.columns)
    return fn


class Memo:
    """Same targets for the net and gross-of-cost runs: targets depend only on
    the training window, so they are computed once per rebalance date."""

    def __init__(self, fn):
        self.fn, self.cache = fn, {}

    def __call__(self, hist):
        key = hist.index[-1]
        if key not in self.cache:
            self.cache[key] = self.fn(hist)
        return self.cache[key]


# ---------------------------------------------------------------- metrics

def metrics(r: pd.Series, cash_r: pd.Series) -> dict:
    ex = r - cash_r.reindex(r.index).fillna(0)
    downside = np.sqrt(np.mean(np.minimum(ex, 0) ** 2))
    dd = max_drawdown(r).max_drawdown
    cagr = float((1 + r).prod() ** (TD / len(r)) - 1)
    return {
        "CAGR": cagr,
        "Volatility": float(r.std() * np.sqrt(TD)),
        "Sharpe": float(ex.mean() / r.std() * np.sqrt(TD)),
        "Sortino": float(ex.mean() / downside * np.sqrt(TD)) if downside > 0 else np.nan,
        "Max drawdown": float(dd),
        "Calmar": float(cagr / -dd) if dd < 0 else np.nan,
        "ES 95% (1-day)": float(historical_es(r, 0.05)),
        "Worst month": float((1 + r).resample("ME").prod().min() - 1),
    }


def _stat(name: str, r: np.ndarray, c: np.ndarray) -> float:
    if name == "Sharpe":
        ex = r - c
        return ex.mean() / r.std() * np.sqrt(TD)
    if name == "Max drawdown":
        w = np.cumprod(1 + r)
        return float((w / np.maximum.accumulate(w) - 1).min())
    if name == "ES 95% (1-day)":
        q = np.quantile(r, 0.05)
        return float(-r[r <= q].mean())
    raise ValueError(name)


def paired_bootstrap(a: pd.Series, b: pd.Series, cash_r: pd.Series, cfg: StudyConfig) -> dict:
    """Difference a - b for each statistic, with a 95% interval and a two-sided
    p-value from a paired stationary block bootstrap (same resampled days for
    both strategies, so their correlation is respected). For max drawdown and
    ES, a positive difference in drawdown (less negative) / negative in ES is better."""
    idx = a.index.intersection(b.index)
    ra, rb, c = a.loc[idx].to_numpy(), b.loc[idx].to_numpy(), cash_r.reindex(idx).fillna(0).to_numpy()
    rng = np.random.default_rng(cfg.seed)
    ii = stationary_bootstrap_indices(len(idx), cfg.n_boot, len(idx), cfg.block, rng)
    out = {}
    for s in ("Sharpe", "Max drawdown", "ES 95% (1-day)"):
        point = _stat(s, ra, c) - _stat(s, rb, c)
        boot = np.array([_stat(s, ra[k], c[k]) - _stat(s, rb[k], c[k]) for k in ii])
        # centred bootstrap: distribution of (boot - point) approximates (estimate - truth)
        p = float(np.mean(np.abs(boot - point) >= abs(point)))
        lo, hi = np.quantile(boot, [0.025, 0.975])
        out[s] = {"diff": float(point), "ci_low": float(lo), "ci_high": float(hi), "p_value": p}
    return out


def holm(pvals: dict[str, float]) -> dict[str, float]:
    """Holm-Bonferroni adjusted p-values (controls the family-wise error rate)."""
    items = sorted(pvals.items(), key=lambda kv: kv[1])
    m, running, out = len(items), 0.0, {}
    for i, (k, p) in enumerate(items):
        running = max(running, min(1.0, (m - i) * p))
        out[k] = running
    return out


# ------------------------------------------------------------------- run

def run_study(prices: pd.DataFrame, cash_r: pd.Series, cfg: StudyConfig | None = None,
              progress=None) -> dict:
    """prices: daily adjusted closes for cfg.universe. Returns every table."""
    cfg = cfg or StudyConfig()
    px = add_cash(prices[list(cfg.universe)].dropna(), cash_r)
    rets_index = px.index[1:]
    cash_d = cash_r.reindex(rets_index).fillna(0)
    freq = cfg.freq
    strategies: dict[str, object] = {}
    for name in cfg.statics:
        if name == "Equal weight (buy & hold)":
            strategies[name] = ("never", static_strategy("Equal weight", cfg))
        else:
            strategies[name] = (freq, static_strategy(name, cfg))
    overlays = {k: Overlay(k, cfg) for k in cfg.overlays}
    for name, ov in overlays.items():
        strategies[name] = (freq, ov)

    curves, rows, net_r = {}, {}, {}
    for i, (name, (f, fn)) in enumerate(strategies.items()):
        if progress:
            progress(i, len(strategies), name)
        memo = Memo(fn)
        fr = None if f == "never" else f
        net = bt.run_backtest(px, memo, fr, cfg.cost_bps, cfg.lookback)
        gross = bt.run_backtest(px, memo, fr, 0.0, cfg.lookback)
        r = net["daily_returns"]
        m = metrics(r, cash_d)
        m["Cost drag (CAGR)"] = metrics(gross["daily_returns"], cash_d)["CAGR"] - m["CAGR"]
        m["Avg turnover / rebalance"] = net["avg_turnover"]
        w = net["weights"]
        m["Avg invested"] = float(1 - w[CASH].mean()) if CASH in w else 1.0
        rows[name], curves[name], net_r[name] = m, net["equity"], r

    # exposure-matched controls (the invested share is a summary of the overlay's
    # whole test period, so the control is a yardstick, not a tradable strategy)
    controls = {}
    for name in cfg.overlays:
        x = round(rows[name]["Avg invested"], 4)
        cname = f"{cfg.baseline} at {x:.0%} invested (control for {name})"
        memo = Memo(fixed_exposure(cfg, x))
        net = bt.run_backtest(px, memo, freq, cfg.cost_bps, cfg.lookback)
        m = metrics(net["daily_returns"], cash_d)
        m["Cost drag (CAGR)"] = np.nan
        m["Avg turnover / rebalance"] = net["avg_turnover"]
        m["Avg invested"] = x
        rows[cname] = m
        controls[name] = net["daily_returns"]

    summary = pd.DataFrame(rows).T
    base = net_r[cfg.baseline]
    trows = []
    for vs, label in (("base", f"vs {cfg.baseline}"), ("control", "vs exposure-matched control")):
        tests, pv = {}, {}
        for name in cfg.overlays:
            ref = base if vs == "base" else controls[name]
            tests[name] = paired_bootstrap(net_r[name], ref, cash_d, cfg)
            pv[name] = tests[name]["Sharpe"]["p_value"]
        holm_p = holm(pv)
        for name, t in tests.items():
            for s, v in t.items():
                trows.append({"Strategy": name, "Compared with": label, "Statistic": s, "Difference": v["diff"],
                              "95% CI low": v["ci_low"], "95% CI high": v["ci_high"], "p-value": v["p_value"],
                              "Holm p-value (Sharpe)": holm_p[name] if s == "Sharpe" else np.nan})
    crisis = {}
    all_r = {**net_r, **{f"Control for {k}": v for k, v in controls.items()}}
    for label, a, b in cfg.crises:
        col = {}
        for name in net_r:
            seg = all_r[name].loc[a:b]
            col[name] = float((1 + seg).prod() - 1) if len(seg) > 5 else np.nan
        crisis[label] = col
    exposure = pd.DataFrame({k: pd.Series(v.exposures) for k, v in overlays.items()})
    equity = pd.DataFrame(curves)
    return {
        "config": asdict(cfg),
        "test_period": [str(equity.index[0].date()), str(equity.index[-1].date())],
        "n_days": len(equity),
        "summary": summary,
        "tests": pd.DataFrame(trows),
        "crises": pd.DataFrame(crisis),
        "equity": equity,
        "exposure": exposure,
    }
