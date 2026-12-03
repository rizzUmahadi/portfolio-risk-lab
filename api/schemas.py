"""Request and response models. Validation happens here, before any maths runs."""

from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator


class PortfolioIn(BaseModel):
    holdings: dict[str, float] = Field(
        ..., description="Ticker to weight. Weights are rescaled to sum to 1.",
        examples=[{"SPY": 60, "TLT": 40}])
    portfolio_value: float = Field(100_000, gt=0)
    benchmark: str = "SPY"
    lookback_years: int = Field(5, ge=1, le=20)
    source: Literal["auto", "live", "sample"] = Field(
        "auto", description="auto tries Yahoo Finance and falls back to synthetic sample data.")

    @field_validator("holdings")
    @classmethod
    def _check_holdings(cls, v: dict[str, float]) -> dict[str, float]:
        clean: dict[str, float] = {}
        for t, w in v.items():
            t = t.strip().upper()
            if not t:
                raise ValueError("Empty ticker.")
            if w < 0:
                raise ValueError(f"Negative weight for {t}: this API models long-only portfolios.")
            if w > 0:
                clean[t] = clean.get(t, 0.0) + float(w)
        if not clean:
            raise ValueError("At least one holding needs a positive weight.")
        if len(clean) > 50:
            raise ValueError("At most 50 holdings.")
        return clean

    @field_validator("benchmark")
    @classmethod
    def _upper(cls, v: str) -> str:
        return v.strip().upper()


class RiskIn(PortfolioIn):
    confidence: float = Field(0.95, gt=0.5, lt=1)
    horizon_days: int = Field(1, ge=1, le=63)
    n_sims: int = Field(10_000, ge=1_000, le=100_000)
    mc_dist: Literal["t", "normal", "bootstrap"] = "t"


class ViewIn(BaseModel):
    asset: str
    value: float = Field(..., description="Annual return, e.g. 0.08. For a relative view, the outperformance.")
    confidence: float = Field(0.5, gt=0, le=1)
    versus: str | None = None


class OptimizeIn(PortfolioIn):
    method: Literal["max_sharpe", "min_variance", "target_vol", "risk_parity", "hrp",
                    "min_cvar", "black_litterman"] = "max_sharpe"
    cov_method: Literal["sample", "lw_cc", "lw_identity"] = "lw_cc"
    shrinkage: float = Field(0.0, ge=0, le=1)
    mu_method: Literal["historical", "equal"] = "historical"
    rf: float = Field(0.04, ge=0, le=0.2)
    min_weight: float = Field(0.0, ge=0, le=1)
    max_weight: float = Field(1.0, gt=0, le=1)
    sector_caps: dict[str, float] = Field(default_factory=dict)
    sectors: dict[str, str] = Field(default_factory=dict, description="Ticker to sector; defaults are built in.")
    max_turnover: float | None = Field(None, gt=0, le=1, description="Versus the current holdings.")
    target_vol: float | None = Field(None, gt=0, le=1)
    views: list[ViewIn] = Field(default_factory=list)
    risk_aversion: float = Field(2.5, gt=0, le=20)
    cvar_alpha: float = Field(0.05, gt=0, lt=0.5)

    @model_validator(mode="after")
    def _check(self):
        if self.method == "target_vol" and self.target_vol is None:
            raise ValueError("method=target_vol needs target_vol.")
        if self.min_weight > self.max_weight:
            raise ValueError("min_weight is above max_weight.")
        return self


class StressIn(PortfolioIn):
    equity_shock: float | None = Field(None, ge=-1, le=1, description="e.g. -0.20")
    rate_shock_pp: float | None = Field(None, ge=-10, le=10, description="e.g. 2.0")


class RegimesIn(PortfolioIn):
    n_states: Literal[2, 3] = 2


class Limits(BaseModel):
    """Risk limits for monitoring. Any limit left out is not checked."""
    max_volatility: float | None = Field(None, gt=0, description="Annualised, e.g. 0.15")
    max_var_95: float | None = Field(None, gt=0, description="1-day historical VaR as a fraction")
    max_drawdown: float | None = Field(None, gt=0, le=1, description="e.g. 0.20 = alert below -20%")
    max_forecast_vol: float | None = Field(None, gt=0, description="GARCH next-day vol, annualised")
    max_beta: float | None = None
    max_single_risk_share: float | None = Field(None, gt=0, le=1,
                                                description="Largest holding's share of risk")
    alert_on_stressed_regime: bool = False


class SavedPortfolioIn(BaseModel):
    name: str = Field(..., min_length=1, max_length=100)
    portfolio: PortfolioIn
    limits: Limits = Field(default_factory=Limits)
