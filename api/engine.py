"""Framework-free service layer: turns validated requests into riskkit results.

The Streamlit app and this API share the same maths (riskkit) and the same
data rules (clean_prices, complete-case returns), so their numbers match.
"""

from __future__ import annotations

import math
import time
from dataclasses import dataclass
from functools import lru_cache

import numpy as np
import pandas as pd

from riskkit import forecast as fc
from riskkit import optimize as opt
from riskkit import regimes as rg
from riskkit import risk, stress
from riskkit.assistant.ask import ask_checked
from riskkit.assistant.backends import ProviderUnavailable, make_client
from riskkit.assistant.facts import build_facts, risk_payload
from riskkit.data import RATES_TICKER, clean_prices, get_prices, sector_of

from . import settings
from .schemas import AskIn, Limits, OptimizeIn, PortfolioIn, RegimesIn, RiskIn, StressIn

HISTORY_START = "2006-01-01"
MIN_DAYS = 60
CACHE_SECONDS = 6 * 3600


class InputError(ValueError):
    """The request is valid JSON but can't be computed (unknown ticker, too little data...)."""


class DataUnavailable(RuntimeError):
    """Real market data could not be loaded, or is too old to trust."""


class AssistantUnavailable(RuntimeError):
    """The Claude API can't be reached: no SDK, no credentials, or an API error."""


# ------------------------------------------------------------------ data

@lru_cache(maxsize=32)
def _load(tickers: tuple[str, ...], source: str, bucket: int) -> tuple[pd.DataFrame, str]:
    raw, used = get_prices(list(tickers), HISTORY_START, None, source)
    return clean_prices(raw), used


def load_prices(tickers: list[str], source: str) -> tuple[pd.DataFrame, str]:
    """source is "live" or "sample". Live never falls back to synthetic data."""
    if source == "sample" and not settings.is_demo():
        raise InputError("Synthetic sample data is only available when the server runs in demo mode "
                         "(RISKKIT_MODE=demo). Use source='live'.")
    try:
        # `bucket` changes every CACHE_SECONDS, which expires the cache
        prices, used = _load(tuple(sorted(set(tickers))), source, int(time.time() // CACHE_SECONDS))
    except InputError:
        raise
    except Exception as e:      # network errors, provider changes, empty downloads...
        raise DataUnavailable(f"Market data could not be loaded: {e}") from e
    if used != source:          # defensive: get_prices must never switch source here
        raise DataUnavailable("Market data provider returned a different source than requested.")
    return prices, used


def data_age_business_days(last: pd.Timestamp, today: pd.Timestamp | None = None) -> int:
    today = (today or pd.Timestamp.today()).normalize()
    return max(0, len(pd.bdate_range(last.normalize(), today)) - 1)


@dataclass
class Portfolio:
    weights: pd.Series
    prices_all: pd.DataFrame
    asset_prices: pd.DataFrame        # risk window, complete case
    benchmark: str
    value: float
    source: str
    data_age_days: int
    history_years: int | None = None


def load_portfolio(p: PortfolioIn) -> Portfolio:
    w = pd.Series(p.holdings, dtype=float)
    w = w / w.sum()
    tickers = list(w.index)
    prices_all, used = load_prices(tickers + [p.benchmark, RATES_TICKER], p.source)
    missing = [t for t in tickers + [p.benchmark] if t not in prices_all or prices_all[t].dropna().empty]
    if missing:
        raise InputError(f"No price data for: {', '.join(missing)}")
    start = pd.Timestamp.today().normalize() - pd.DateOffset(years=p.lookback_years)
    asset_prices = prices_all.loc[prices_all.index >= start, tickers].dropna()
    if len(asset_prices) < MIN_DAYS:
        raise InputError("Not enough overlapping price history for these holdings.")
    age = data_age_business_days(asset_prices.index[-1])
    return Portfolio(w, prices_all, asset_prices, p.benchmark, p.portfolio_value, used, age,
                     p.history_years)


def _meta(pf: Portfolio, history: pd.Series | None = None) -> dict:
    out = {"mode": settings.mode(), "source": pf.source,
           "demo": pf.source == "sample",
           "start": pf.asset_prices.index[0].date().isoformat(),
           "end": pf.asset_prices.index[-1].date().isoformat(), "days": len(pf.asset_prices),
           "data_age_business_days": pf.data_age_days,
           "stale": pf.source == "live" and pf.data_age_days > settings.max_data_age_days(),
           "weights": pf.weights.to_dict()}
    if history is not None:     # forecasts and regimes use their own, longer window
        out["model_history"] = {"start": history.index[0].date().isoformat(),
                                "end": history.index[-1].date().isoformat(), "days": len(history)}
    return out


def clean(obj):
    """Make results JSON-safe: numpy scalars to Python, NaN/inf to None."""
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in obj]
    if isinstance(obj, pd.Series):
        return clean(obj.to_dict())
    if isinstance(obj, pd.DataFrame):
        return clean(obj.to_dict(orient="index"))
    if isinstance(obj, (pd.Timestamp,)):
        return obj.isoformat()
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# ------------------------------------------------------------------ endpoints

def risk_metrics(req: RiskIn) -> dict:
    pf = load_portfolio(req)
    bench = pf.prices_all.loc[pf.asset_prices.index, pf.benchmark]
    rep = risk.risk_report(pf.asset_prices, pf.weights, bench, pf.value, alpha=1 - req.confidence,
                           horizon_days=req.horizon_days, n_sims=req.n_sims, mc_dist=req.mc_dist)
    return clean({"meta": _meta(pf), **risk_payload(rep, req.confidence, req.horizon_days, req.mc_dist)})


# ------------------------------------------------------------------ assistant

_client = None


def claude_client():
    """The model client for RISKKIT_ASK_MODEL, created on first use. For Claude
    it reads ANTHROPIC_API_KEY (or an `ant auth login` profile) from the
    server's environment; the key is never stored, logged or returned. For
    ollama:<name> it talks to a local Ollama server; for gemini-* it reads GEMINI_API_KEY. Tests replace this function."""
    global _client
    if _client is None:
        try:
            _client = make_client(settings.ask_model(), interactive=True)
        except ProviderUnavailable as e:
            raise AssistantUnavailable(str(e)) from e
        except ImportError as e:
            raise AssistantUnavailable("The assistant needs the anthropic package: pip install anthropic") from e
    return _client


def ask(req: AskIn) -> dict:
    """Compute exactly what POST /risk returns, number it as facts, ask Claude,
    then check every number in the answer with code."""
    risk_json = risk_metrics(req)
    facts = build_facts(risk_json, req.portfolio_value, req.benchmark)
    try:
        out = ask_checked(req.question, facts, claude_client(), settings.ask_model(), settings.ask_effort())
    except AssistantUnavailable:
        raise
    except ProviderUnavailable as e:
        raise AssistantUnavailable(str(e)) from e
    except Exception as e:
        if type(e).__module__.split(".")[0] in ("anthropic", "openai", "google"):
            raise AssistantUnavailable(f"Model API error ({type(e).__name__}). Try again later.") from e
        raise
    by_id = {f.id: f for f in facts}
    return clean({
        "meta": risk_json["meta"], "question": req.question,
        "answer": out["answer"], "short_answer": out["short_answer"], "refused": out["refused"],
        "cited_facts": [{"id": i, "label": by_id[i].label, "shown": by_id[i].shown, "value": by_id[i].value}
                        for i in out["check"]["cited"] if i in by_id],
        "check": {k: out["check"][k] for k in ("ok", "supported", "unsupported", "bad_citations",
                                                "missing_citations")},
        "flagged": out["flagged"], "warning": out["warning"], "error": out["error"],
        "attempts": out["attempts"], "model": out["model"], "usage": out["usage"],
    })


_METHODS = {"max_sharpe": "Max Sharpe", "min_variance": "Minimum variance", "target_vol": "Target volatility",
            "risk_parity": "Risk parity", "hrp": "Hierarchical risk parity", "min_cvar": "Minimum CVaR",
            "black_litterman": "Black-Litterman"}


def optimize(req: OptimizeIn) -> dict:
    pf = load_portfolio(req)
    rets = pf.asset_prices.pct_change(fill_method=None).dropna()
    sectors = {t: req.sectors.get(t, sector_of(t)) for t in pf.weights.index}
    cons = opt.Constraints(min_weight=req.min_weight, max_weight=req.max_weight,
                           sector_caps=req.sector_caps, sectors=sectors, max_turnover=req.max_turnover,
                           prev_weights=pf.weights.to_dict() if req.max_turnover else {})
    mu, cov = opt.estimate_inputs(rets, req.shrinkage, req.mu_method, req.cov_method)
    m = req.method
    if m == "black_litterman":
        pi = opt.implied_returns(cov, pf.weights, req.risk_aversion, req.rf)
        try:
            mu = opt.black_litterman(cov, pi, [opt.View(v.asset.upper(), v.value, v.confidence,
                                                        v.versus.upper() if v.versus else None)
                                               for v in req.views])
        except ValueError as e:
            raise InputError(str(e)) from e
    if m in ("max_sharpe", "black_litterman"):
        w = opt.max_sharpe(mu, cov, cons, rf=req.rf)
    elif m == "min_variance":
        w = opt.min_variance(cov, cons)
    elif m == "target_vol":
        w = opt.max_return_for_vol(mu, cov, req.target_vol, cons)
    elif m == "risk_parity":
        w = opt.risk_parity(cov, cons=cons)
    elif m == "hrp":
        w = opt.hierarchical_risk_parity(rets, cov, cons=cons)
    else:
        w = opt.min_cvar(rets, req.cvar_alpha, cons)
    cur = opt.portfolio_stats(pf.weights, mu, cov, req.rf)
    new = opt.portfolio_stats(w, mu, cov, req.rf)
    return clean({
        "meta": _meta(pf), "method": _METHODS[m], "weights": w.round(6),
        "expected_return": new["return"], "volatility": new["vol"], "sharpe": new["sharpe"],
        "current": {"expected_return": cur["return"], "volatility": cur["vol"], "sharpe": cur["sharpe"]},
        "turnover_from_current": opt.turnover(w, pf.weights),
        "expected_returns_used": mu,
    })


def stress_test(req: StressIn) -> dict:
    pf = load_portfolio(req)
    pa = pf.prices_all
    rets = pf.asset_prices.pct_change(fill_method=None).dropna()
    eq_r = pa[pf.benchmark].pct_change(fill_method=None)
    dy = pa[RATES_TICKER].diff()
    betas = stress.factor_betas(rets, eq_r, dy)
    hist = stress.run_all_historical(pa, pf.weights, pf.value, betas, pa[pf.benchmark], pa[RATES_TICKER])
    out = {"meta": _meta(pf), "historical": hist, "factor_betas": betas}
    if req.equity_shock is not None or req.rate_shock_pp is not None:
        t = stress.custom_stress(pf.weights, betas, pf.value, req.equity_shock or 0.0, req.rate_shock_pp or 0.0)
        out["custom"] = {"portfolio_return": t["pnl"].sum() / pf.value, "pnl": t["pnl"].sum(),
                         "by_holding": t[["asset_return", "pnl"]]}
    return clean(out)


def _full_history(pf: Portfolio) -> tuple[pd.Series, pd.DataFrame]:
    """Model history: all shared history, or the last `history_years` if requested."""
    px = pf.prices_all[list(pf.weights.index)].dropna()
    if pf.history_years is not None:
        px = px.loc[px.index >= px.index[-1] - pd.DateOffset(years=pf.history_years)]
    ar = px.pct_change(fill_method=None).dropna()
    return (ar @ pf.weights.reindex(ar.columns)).rename("portfolio"), ar


def vol_forecast(req: PortfolioIn) -> dict:
    pf = load_portfolio(req)
    pr, _ = _full_history(pf)
    try:
        nd = fc.next_day_forecast(pr)
        g = fc.fit_garch(pr.to_numpy())
    except ValueError as e:
        raise InputError(str(e)) from e
    return clean({"meta": _meta(pf, pr), "as_of": pr.index[-1].date().isoformat(),
                  "next_day_vol_annualised": np.sqrt(nd * 252),
                  "garch": {k: g[k] for k in ("omega", "alpha", "beta", "persistence", "long_run_vol")}})


def regimes(req: RegimesIn) -> dict:
    pf = load_portfolio(req)
    pr, ar = _full_history(pf)
    try:
        p = rg.fit_hmm(pr, req.n_states)
    except ValueError as e:
        raise InputError(str(e)) from e
    filt, smooth = rg.state_probabilities(pr, p)
    names = rg.state_names(req.n_states)
    return clean({
        "meta": _meta(pf, pr), "as_of": pr.index[-1].date().isoformat(),
        "current_probabilities": filt.iloc[-1],
        "states": {n: {"annual_vol": p["vols"][i] * np.sqrt(252), "daily_mean": p["means"][i],
                       "expected_duration_days": p["expected_duration"][i]} for i, n in enumerate(names)},
        "transition_matrix": pd.DataFrame(p["A"], index=names, columns=names),
        "summary_hindsight": rg.regime_summary(pr, ar, smooth),
    })


# ------------------------------------------------------------------ monitoring

STATUSES = ("ok", "breach", "unavailable")


def _status(value, limit) -> str:
    """An unmeasurable value is never "ok": the inability to measure risk is not
    evidence of the absence of risk."""
    if value is None or not isinstance(value, (int, float)) or not math.isfinite(value):
        return "unavailable"
    return "breach" if value > limit else "ok"


def overall_status(checks: list[dict]) -> str:
    """Worst status wins: breach > unavailable > ok. No checks at all is unavailable."""
    if not checks:
        return "unavailable"
    states = {c["status"] for c in checks}
    return "breach" if "breach" in states else ("unavailable" if "unavailable" in states else "ok")


def check_limits(portfolio: PortfolioIn, limits: Limits) -> dict:
    """Evaluate every configured limit. Each check reports value, limit and a status
    of ok, breach or unavailable. A metric that fails to compute, or comes out NaN or
    infinite, is "unavailable" with the reason, and makes the whole result unavailable
    unless something is already in breach. Stale live data is also unavailable."""
    pf = load_portfolio(portfolio)
    checks: list[dict] = []

    def add(name, compute, limit):
        try:
            value = compute()
            value = None if value is None else float(value)
            status, reason = _status(value, limit), None
            if status == "unavailable":
                reason = "value could not be measured (missing or not finite)"
        except Exception as e:      # one failing metric must not hide the others
            value, status, reason = None, "unavailable", f"{type(e).__name__}: {e}"
        row = {"check": name, "value": value if value is None or math.isfinite(value) else None,
               "limit": limit, "status": status}
        if reason:
            row["reason"] = reason
        checks.append(row)

    max_age = settings.max_data_age_days()
    if pf.source == "live":
        add("data_age_business_days", lambda: pf.data_age_days, max_age)

    rep_cache: dict = {}

    def rep():
        if "r" not in rep_cache:
            bench = pf.prices_all.loc[pf.asset_prices.index, pf.benchmark]
            rep_cache["r"] = risk.risk_report(pf.asset_prices, pf.weights, bench, pf.value, alpha=0.05,
                                              horizon_days=1, n_sims=2_000, mc_dist="normal")
        return rep_cache["r"]

    if limits.max_volatility is not None:
        add("volatility", lambda: rep()["ann_vol"], limits.max_volatility)
    if limits.max_var_95 is not None:
        add("var_95_1d", lambda: rep()["hist_var"], limits.max_var_95)
    if limits.max_drawdown is not None:
        add("max_drawdown", lambda: -rep()["drawdown"].max_drawdown, limits.max_drawdown)
    if limits.max_beta is not None:
        add("beta", lambda: rep()["beta"], limits.max_beta)
    if limits.max_single_risk_share is not None:
        add("largest_risk_share", lambda: rep()["risk_contrib"]["pct_of_risk"].max(),
            limits.max_single_risk_share)
    if limits.max_forecast_vol is not None or limits.alert_on_stressed_regime:
        pr, _ = _full_history(pf)
        if limits.max_forecast_vol is not None:
            add("garch_forecast_vol",
                lambda: np.sqrt(fc.next_day_forecast(pr, models=["GARCH(1,1)"])["GARCH(1,1)"] * 252),
                limits.max_forecast_vol)
        if limits.alert_on_stressed_regime:
            add("p_stressed_regime",
                lambda: rg.state_probabilities(pr, rg.fit_hmm(pr, 2))[0].iloc[-1, -1], 0.5)

    status = overall_status(checks)
    return clean({"as_of": pf.asset_prices.index[-1].date().isoformat(), "mode": settings.mode(),
                  "source": pf.source, "demo": pf.source == "sample", "status": status,
                  "breaches": sum(c["status"] == "breach" for c in checks),
                  "unavailable": sum(c["status"] == "unavailable" for c in checks),
                  "checks": checks})


def failed_check(error: Exception) -> dict:
    """The record stored when a check could not run at all (data outage, bad ticker...)."""
    return {"as_of": None, "mode": settings.mode(), "status": "error", "breaches": 0,
            "unavailable": 0, "checks": [], "error": f"{type(error).__name__}: {error}"}
