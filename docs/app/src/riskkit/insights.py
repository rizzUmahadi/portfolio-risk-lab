"""Turn the numbers into a few plain-English takeaways, ranked by importance.

Each insight is (severity, text) where severity is "high", "medium" or "info".
The rules are simple thresholds; they are meant to point the reader at the
right chart, not to give advice.
"""

from __future__ import annotations

import pandas as pd

SEVERITY_ORDER = {"high": 0, "medium": 1, "info": 2}


def portfolio_insights(rep: dict, weights: pd.Series, sectors: dict[str, str],
                       benchmark: str, var_bt: dict | None = None) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    rc = rep["risk_contrib"]

    # 1. risk concentration: a holding whose share of risk far exceeds its share of money
    gap = (rc["pct_of_risk"] - rc["weight"]).sort_values(ascending=False)
    top = gap.index[0]
    if rc.loc[top, "pct_of_risk"] > 1.5 * rc.loc[top, "weight"] and rc.loc[top, "pct_of_risk"] > 0.25:
        out.append(("high", f"**{top}** is {rc.loc[top, 'weight']:.0%} of the money but "
                            f"{rc.loc[top, 'pct_of_risk']:.0%} of the risk."))

    # 2. single-name / sector concentration
    biggest = weights.idxmax()
    if weights.max() > 0.25 and sectors.get(biggest) not in ("Equity ETF", "Bonds"):
        out.append(("medium", f"**{biggest}** alone is {weights.max():.0%} of the portfolio. "
                              "A single-company position that large is a concentrated bet."))
    sec = weights.groupby(pd.Series(sectors)).sum().sort_values(ascending=False)
    if len(sec) > 1 and sec.iloc[0] > 0.5 and sec.index[0] not in ("Equity ETF",):
        out.append(("medium", f"{sec.iloc[0]:.0%} sits in one sector (**{sec.index[0]}**)."))

    # 3. diversification
    if len(weights) > 1:
        if rep["avg_corr"] > 0.7:
            out.append(("high", f"Holdings are highly correlated (average {rep['avg_corr']:.2f}), "
                                "so diversification is doing little."))
        elif rep["avg_corr"] < 0.3:
            out.append(("info", f"Low average correlation ({rep['avg_corr']:.2f}): holdings "
                                "tend not to fall together on normal days."))

    # 4. market sensitivity
    b = rep["beta"]
    if b > 1.15:
        out.append(("medium", f"Beta of {b:.2f}: the portfolio amplifies {benchmark}'s moves "
                              f"by about {b - 1:.0%}."))
    elif b < 0.85:
        out.append(("info", f"Beta of {b:.2f}: the portfolio moves about {1 - b:.0%} less "
                            f"than {benchmark}."))

    # 5. tails
    if rep["hist_var"] > 1.2 * rep["param_var"]:
        out.append(("medium", "Historical VaR is well above the bell-curve estimate: returns have "
                              "fat tails, so normal-distribution risk numbers understate losses."))
    if rep["drawdown"].max_drawdown < -0.25:
        out.append(("high", f"The worst peak-to-trough fall was {rep['drawdown'].max_drawdown:.0%}. "
                            "Ask whether you could hold through that."))

    # 6. model validation
    if var_bt and var_bt["n_obs"] >= 100 and var_bt["kupiec_pvalue"] < 0.05:
        out.append(("high", f"VaR backtest failed: {var_bt['n_exceptions']} breaches vs "
                            f"{var_bt['expected']:.0f} expected. {var_bt['verdict']}."))

    out.sort(key=lambda s: SEVERITY_ORDER[s[0]])
    return out[:5]
