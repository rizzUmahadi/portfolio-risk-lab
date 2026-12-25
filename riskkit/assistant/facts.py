"""Turn risk results into a numbered fact sheet.

Claude can only cite what has an ID, so numbering the facts is what makes
citations checkable. Each fact keeps the raw value (for the checker) and the
exact text Claude sees (`shown`).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import pandas as pd

METHOD_NAMES = {"historical": "historical", "parametric": "parametric (normal)", "monte_carlo": "Monte Carlo"}


@dataclass(frozen=True)
class Fact:
    id: str          # "F3"
    label: str       # "Annual volatility"
    value: float     # 0.1423, the raw number
    shown: str       # "14.2%", exactly what Claude sees
    unit: str = "ratio"   # pct | ratio | usd | count
    key: str = ""         # stable name, e.g. "var.historical" or "holding.SPY.weight"


# ------------------------------------------------------------------ payload

def _num(x):
    """Python float, or None for missing / NaN / inf."""
    if x is None:
        return None
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def risk_payload(rep: dict, confidence: float, horizon_days: int, mc_dist: str) -> dict:
    """The risk part of the POST /risk response, built from risk.risk_report().

    Shared by the API (api.engine.risk_metrics) and the Ask tab, so the
    assistant sees exactly the numbers the rest of the app shows."""
    lo, hi = rep["mc_var_ci"]
    rc = rep["risk_contrib"]
    return {
        "annual_return": rep["ann_return"], "annual_volatility": rep["ann_vol"],
        "sharpe_rf0": rep["sharpe"], "beta": rep["beta"],
        "max_drawdown": rep["drawdown"].max_drawdown,
        "diversification_ratio": rep["diversification_ratio"],
        "average_correlation": rep["avg_corr"],
        "var": {"confidence": confidence, "horizon_days": horizon_days,
                "historical": rep["hist_var"], "parametric": rep["param_var"],
                "monte_carlo": rep["mc_var"], "monte_carlo_ci95": [lo, hi],
                "monte_carlo_dist": mc_dist},
        "expected_shortfall": {"historical": rep["hist_es"], "parametric": rep["param_es"],
                               "monte_carlo": rep["mc_es"]},
        "risk_contributions": rc[["weight", "pct_of_risk"]].rename(columns={"pct_of_risk": "share_of_risk"}),
    }


def to_json(obj):
    """JSON-safe copy: numpy to Python, DataFrames to dicts, NaN/inf to None."""
    if isinstance(obj, dict):
        return {str(k): to_json(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_json(v) for v in obj]
    if isinstance(obj, pd.DataFrame):
        return to_json(obj.to_dict(orient="index"))
    if isinstance(obj, pd.Series):
        return to_json(obj.to_dict())
    if isinstance(obj, np.generic):
        obj = obj.item()
    if isinstance(obj, float) and not math.isfinite(obj):
        return None
    return obj


# ------------------------------------------------------------------ formatting

def fmt(value: float, unit: str, decimals: int) -> str:
    if unit == "pct":
        return f"{value * 100:.{decimals}f}%"
    if unit == "usd":
        return f"{'-' if value < 0 else ''}${abs(value):,.{decimals}f}"
    if unit == "count":
        return f"{value:,.0f}"
    return f"{value:.{decimals}f}"


# (key, label, unit, decimals). Labels say what Claude needs to describe the
# number correctly; anything numeric in a label is context, not a fact.
_TOP = [
    ("annual_return", "Annualised return (average over the sample)", "pct", 1),
    ("annual_volatility", "Annualised volatility", "pct", 1),
    ("sharpe_rf0", "Sharpe ratio (risk-free rate 0)", "ratio", 2),
    ("beta", "Beta versus the benchmark", "ratio", 2),
    ("max_drawdown", "Maximum drawdown (worst peak-to-trough fall in the sample)", "pct", 1),
    ("diversification_ratio", "Diversification ratio (weighted average volatility / portfolio volatility)",
     "ratio", 2),
    ("average_correlation", "Average pairwise correlation between holdings", "ratio", 2),
]


def build_facts(risk: dict, portfolio_value: float | None = None, benchmark: str | None = None,
                extra: list[tuple[str, str, float, str, int]] = ()) -> list[Fact]:
    """Turn the /risk JSON into numbered facts. Skip None values (numbers we
    couldn't compute): a missing number never becomes a fact, so Claude has
    nothing to cite and must say it isn't available.

    `risk` is the POST /risk response (or risk_payload() run through to_json).
    With `portfolio_value`, VaR and ES also get dollar facts, computed here in
    code so Claude never has to multiply.

    `extra` rows (key, label, value, unit, decimals), such as today's change from
    riskkit.live, go last, so the IDs of the risk facts never depend on them."""
    rows: list[tuple[str, str, float, str, int]] = []   # key, label, value, unit, decimals

    def add(key, label, value, unit, decimals):
        v = _num(value)
        if v is not None:
            rows.append((key, label, v, unit, decimals))

    meta = risk.get("meta") or {}
    bench = benchmark or meta.get("benchmark")
    for key, label, unit, dec in _TOP:
        if key == "beta" and bench:
            label = f"Beta versus {bench}"
        add(key, label, risk.get(key), unit, dec)
    if _num(meta.get("days")) is not None:
        add("days", "Trading days in the sample", meta["days"], "count", 0)
    value = _num(portfolio_value if portfolio_value is not None else meta.get("portfolio_value"))
    if value is not None:
        add("portfolio_value", "Portfolio value", value, "usd", 0)

    var = risk.get("var") or {}
    es = risk.get("expected_shortfall") or {}
    conf = _num(var.get("confidence"))
    hz = var.get("horizon_days")
    tag = (f"{hz}-day {conf:.0%}" if conf is not None and hz is not None else "").strip()
    dist = var.get("monte_carlo_dist")
    for name in ("historical", "parametric", "monte_carlo"):
        method = METHOD_NAMES[name] + (f" ({dist})" if name == "monte_carlo" and dist else "")
        for block, short, long in ((var, "VaR", "Value at Risk"), (es, "ES", "expected shortfall")):
            v = _num(block.get(name))
            k = "var" if short == "VaR" else "es"
            add(f"{k}.{name}", f"{tag} {method} {short} ({long}), share of portfolio value", v, "pct", 2)
            if value is not None and v is not None:
                add(f"{k}.{name}.usd", f"{tag} {method} {short} in dollars", v * value, "usd", 0)
    ci = var.get("monte_carlo_ci95") or [None, None]
    if len(ci) == 2:
        add("var.monte_carlo.ci_low", f"{tag} Monte Carlo VaR, 95% confidence interval lower end", ci[0], "pct", 2)
        add("var.monte_carlo.ci_high", f"{tag} Monte Carlo VaR, 95% confidence interval upper end", ci[1], "pct", 2)

    rc = risk.get("risk_contributions") or {}
    if isinstance(rc, pd.DataFrame):
        rc = to_json(rc)
    for t, r in rc.items():
        w, s = _num(r.get("weight")), _num(r.get("share_of_risk"))
        add(f"holding.{t}.weight", f"{t} weight in the portfolio", w, "pct", 1)
        add(f"holding.{t}.share_of_risk", f"{t} share of portfolio risk (volatility contribution)", s, "pct", 1)
        if w and s is not None:
            add(f"holding.{t}.risk_to_weight", f"{t} share of risk divided by its weight", s / w, "ratio", 2)

    for row in extra:
        add(*row)

    return [Fact(f"F{i}", label.strip(), v, fmt(v, unit, dec), unit, key)
            for i, (key, label, v, unit, dec) in enumerate(rows, start=1)]


def fact_sheet(facts: list[Fact]) -> str:
    """The text Claude sees: one fact per line."""
    return "\n".join(f"{f.id}: {f.label} = {f.shown}" for f in facts)


def by_key(facts: list[Fact]) -> dict[str, Fact]:
    return {f.key: f for f in facts}
