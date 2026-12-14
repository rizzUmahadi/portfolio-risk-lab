"""Price data layer: download from Yahoo Finance via yfinance, cache on disk,
and fall back to deterministic synthetic data when offline.

Everything downstream works on a DataFrame of daily adjusted close prices:
index = DatetimeIndex, columns = tickers.
"""

from __future__ import annotations

import hashlib
import os
from pathlib import Path

import numpy as np
import pandas as pd

CACHE_DIR = Path(os.environ.get("RISKKIT_CACHE", Path.home() / ".cache" / "riskkit"))
CACHE_MAX_AGE_HOURS = 12

# Yield of the US 10-year Treasury, in percent. Used as the "rates" factor.
RATES_TICKER = "^TNX"

# Rough sector labels for common tickers, used as defaults for sector caps.
# Users can override these in the app.
DEFAULT_SECTORS = {
    "AAPL": "Tech", "MSFT": "Tech", "NVDA": "Tech", "GOOGL": "Tech", "META": "Tech",
    "AMZN": "Consumer", "TSLA": "Consumer", "HD": "Consumer", "MCD": "Consumer",
    "JPM": "Financials", "BAC": "Financials", "GS": "Financials", "BRK-B": "Financials",
    "XOM": "Energy", "CVX": "Energy",
    "JNJ": "Healthcare", "UNH": "Healthcare", "PFE": "Healthcare",
    "PG": "Staples", "KO": "Staples", "WMT": "Staples",
    "SPY": "Equity ETF", "VOO": "Equity ETF", "IVV": "Equity ETF", "QQQ": "Equity ETF",
    "VTI": "Equity ETF", "EFA": "Equity ETF", "EEM": "Equity ETF", "IWM": "Equity ETF",
    "TLT": "Bonds", "IEF": "Bonds", "SHY": "Bonds", "BND": "Bonds", "AGG": "Bonds",
    "GOVT": "Bonds", "LQD": "Bonds", "HYG": "Bonds", "TIP": "Bonds",
    "GLD": "Commodities", "SLV": "Commodities", "DBC": "Commodities",
    "VNQ": "Real Estate",
}

# Approximate behaviour used only by the offline sample generator:
# (equity beta, sensitivity to a 1pp yield move, idiosyncratic daily vol, annual drift)
_SAMPLE_PROFILES = {
    "Tech": (1.25, -0.02, 0.015, 0.18),
    "Consumer": (1.15, -0.02, 0.016, 0.14),
    "Financials": (1.10, 0.03, 0.012, 0.10),
    "Energy": (0.90, 0.02, 0.017, 0.08),
    "Healthcare": (0.75, -0.01, 0.010, 0.09),
    "Staples": (0.60, -0.02, 0.008, 0.07),
    "Equity ETF": (1.00, -0.01, 0.002, 0.10),
    "Bonds": (0.05, -0.07, 0.002, 0.03),
    "Commodities": (0.20, -0.02, 0.010, 0.05),
    "Real Estate": (0.95, -0.06, 0.010, 0.07),
    "Other": (1.00, -0.02, 0.014, 0.09),
}

_BOND_DURATION_HINTS = {"SHY": 1.9, "IEF": 7.5, "TLT": 17.0, "GOVT": 6.0, "BND": 6.0,
                        "AGG": 6.0, "LQD": 8.5, "HYG": 3.5, "TIP": 6.5}


def sector_of(ticker: str) -> str:
    return DEFAULT_SECTORS.get(ticker.upper(), "Other")


# --------------------------------------------------------------------------- cache

def _cache_path(tickers: list[str], start: str, end: str | None, kind: str = "close") -> Path:
    key = "|".join(sorted(tickers)) + f"|{start}|{end}" + ("" if kind == "close" else f"|{kind}")
    return CACHE_DIR / f"{hashlib.sha1(key.encode()).hexdigest()[:16]}.pkl"


def _read_cache(path: Path) -> pd.DataFrame | None:
    if not path.exists():
        return None
    age_hours = (pd.Timestamp.now().timestamp() - path.stat().st_mtime) / 3600
    if age_hours > CACHE_MAX_AGE_HOURS:
        return None
    try:
        return pd.read_pickle(path)
    except Exception:
        return None


def _write_cache(path: Path, df: pd.DataFrame) -> None:
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        df.to_pickle(path)
    except OSError:
        pass  # caching is best effort


# ------------------------------------------------------------------------ download

def download_prices(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Download daily adjusted close prices from Yahoo Finance (cached on disk)."""
    tickers = sorted({t.upper().strip() for t in tickers if t and t.strip()})
    path = _cache_path(tickers, start, end)
    cached = _read_cache(path)
    if cached is not None:
        return cached

    import yfinance as yf  # imported lazily so tests don't need network

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError(f"No data returned from Yahoo Finance for {tickers}")

    if isinstance(raw.columns, pd.MultiIndex):
        prices = raw["Close"]
    else:  # single ticker
        prices = raw[["Close"]].rename(columns={"Close": tickers[0]})
    prices = prices.reindex(columns=tickers)
    prices.index = pd.to_datetime(prices.index).tz_localize(None)
    prices = prices.dropna(how="all")
    _write_cache(path, prices)
    return prices


def download_volumes(tickers: list[str], start: str, end: str | None = None) -> pd.DataFrame:
    """Daily share volume from Yahoo Finance (split-adjusted, cached on disk)."""
    tickers = sorted({t.upper().strip() for t in tickers if t and t.strip()})
    path = _cache_path(tickers, start, end, kind="volume")
    cached = _read_cache(path)
    if cached is not None:
        return cached

    import yfinance as yf

    raw = yf.download(tickers, start=start, end=end, auto_adjust=True,
                      progress=False, threads=True)
    if raw is None or raw.empty:
        raise RuntimeError(f"No volume data returned from Yahoo Finance for {tickers}")
    if isinstance(raw.columns, pd.MultiIndex):
        vol = raw["Volume"]
    else:
        vol = raw[["Volume"]].rename(columns={"Volume": tickers[0]})
    vol = vol.reindex(columns=tickers)
    vol.index = pd.to_datetime(vol.index).tz_localize(None)
    vol = vol.dropna(how="all")
    _write_cache(path, vol)
    return vol


# --------------------------------------------------------------------- sample data

def _seed_for(name: str) -> int:
    return int(hashlib.md5(name.encode()).hexdigest()[:8], 16)


def sample_prices(tickers: list[str], start: str, end: str | None = None,
                  seed: int = 7) -> pd.DataFrame:
    """Deterministic synthetic prices from a two-factor model (equity + rates).

    Not real data. It exists so the app, the tests and demos run offline. The
    factor paths include stylised crashes in 2008, 2020 and a rate shock in 2022
    so the stress-test tab has something to show.
    """
    idx = pd.bdate_range(start=start, end=end or pd.Timestamp.today().normalize())
    n = len(idx)
    rng = np.random.default_rng(seed)

    # Market factor: normal days with volatility clustering plus crisis regimes.
    vol = np.full(n, 0.010)
    drift = np.full(n, 0.09 / 252)
    yld_move = rng.normal(0, 0.05, n)  # daily change in 10y yield, percentage points

    def regime(a, b, daily_drift, daily_vol, yld_drift=0.0):
        m = (idx >= a) & (idx <= b)
        drift[m] = daily_drift
        vol[m] = daily_vol
        yld_move[m] += yld_drift

    regime("2007-10-09", "2009-03-09", -0.0016, 0.022, -0.006)   # GFC: stocks down, yields down
    regime("2018-09-20", "2018-12-24", -0.0030, 0.014)
    regime("2020-02-19", "2020-03-23", -0.0170, 0.045, -0.050)   # Covid crash
    regime("2022-01-03", "2022-10-12", -0.0018, 0.015, 0.015)    # rate hikes: both down

    mkt = drift + vol * rng.standard_normal(n)
    # Mean-reverting yield (discrete Ornstein-Uhlenbeck around 3.5%), so it doesn't
    # wander to a floor and sit there, which would leave no rate moves to measure.
    yld = np.empty(n)
    level = 4.0
    for i in range(n):
        level += 0.003 * (3.5 - level) + yld_move[i]
        level = max(level, 0.1)
        yld[i] = level
    dy = np.diff(yld, prepend=yld[0])

    out = {}
    for t in tickers:
        t_up = t.upper()
        if t_up == RATES_TICKER:
            out[t] = yld
            continue
        beta, rate_sens, idio, ann_drift = _SAMPLE_PROFILES[sector_of(t_up)]
        if t_up in _BOND_DURATION_HINTS:
            rate_sens = -_BOND_DURATION_HINTS[t_up] / 100
        r_rng = np.random.default_rng(_seed_for(t_up) ^ seed)
        # alpha term makes the drift differ per asset; beta * market adds market drift
        alpha = ann_drift / 252 - beta * 0.09 / 252
        r = alpha + beta * mkt + rate_sens * dy + idio * r_rng.standard_normal(n)
        out[t] = 100 * np.cumprod(1 + r)
    return pd.DataFrame(out, index=idx)


# Typical daily dollar volume by sector, for the offline sample only.
_SAMPLE_DOLLAR_ADV = {
    "Tech": 8e9, "Consumer": 4e9, "Financials": 2e9, "Energy": 1.5e9, "Healthcare": 1.2e9,
    "Staples": 1e9, "Equity ETF": 2e10, "Bonds": 1.5e9, "Commodities": 1e9,
    "Real Estate": 4e8, "Other": 5e8,
}


def sample_volumes(prices: pd.DataFrame, seed: int = 7) -> pd.DataFrame:
    """Deterministic synthetic share volumes matching `prices` (not real data).
    Dollar volume is lognormal around a sector level and rises on big-move days."""
    out = {}
    for t in prices.columns:
        if t.upper() == RATES_TICKER:
            continue
        p = prices[t]
        rng = np.random.default_rng(_seed_for(t.upper() + "vol") ^ seed)
        base = _SAMPLE_DOLLAR_ADV[sector_of(t)] * np.exp(rng.normal(0, 0.3))
        move = p.pct_change().abs().fillna(0).to_numpy()
        dollars = base * np.exp(rng.normal(-0.08, 0.4, len(p))) * (1 + 20 * move)
        out[t] = np.where(p.notna(), np.round(dollars / p.to_numpy()), np.nan)
    return pd.DataFrame(out, index=prices.index)


def get_volumes(tickers: list[str], start: str, prices: pd.DataFrame,
                source: str) -> pd.DataFrame:
    """Share volumes for the same source the prices came from ('live' or 'sample')."""
    tickers = [t.upper().strip() for t in tickers if t and t.strip()]
    if source == "sample":
        return sample_volumes(prices[tickers].loc[start:])
    return download_volumes(tickers, start)


# ------------------------------------------------------------------------- facade

def get_prices(tickers: list[str], start: str, end: str | None = None,
               source: str = "auto") -> tuple[pd.DataFrame, str]:
    """Return (prices, source_used). source is 'live', 'sample' or 'auto'.

    'auto' tries Yahoo Finance and falls back to sample data if the download fails.
    """
    tickers = [t.upper().strip() for t in tickers if t and t.strip()]
    if source == "sample":
        return sample_prices(tickers, start, end), "sample"
    try:
        prices = download_prices(tickers, start, end)
        missing = [t for t in tickers if t not in prices.columns or prices[t].isna().all()]
        if missing and source == "live":
            raise RuntimeError(f"No data for: {', '.join(missing)}")
        return prices, "live"
    except Exception:
        if source == "live":
            raise
        return sample_prices(tickers, start, end), "sample"


# ------------------------------------------------------------- data quality

def clean_prices(prices: pd.DataFrame, max_gap_days: int = 3) -> pd.DataFrame:
    """Fill short gaps (e.g. a missing quote or a one-off exchange holiday)
    by carrying the last price forward for at most `max_gap_days` rows.

    Gaps are only filled *inside* each series' own history, never before its
    first price or after its last, so a newer asset is not back-filled with
    invented data. A forward-filled day has a 0% return, which slightly
    understates volatility, so the limit is kept small.
    """
    out = prices.sort_index().copy()
    for col in out.columns:
        s = out[col]
        first, last = s.first_valid_index(), s.last_valid_index()
        if first is None:
            continue
        inside = (out.index >= first) & (out.index <= last)
        out.loc[inside, col] = s[inside].ffill(limit=max_gap_days)
    return out


def coverage_report(prices: pd.DataFrame, tickers: list[str], requested_start) -> pd.DataFrame:
    """Per-ticker history available vs requested, to explain why a complete-case
    sample may be shorter than asked for."""
    requested_start = pd.Timestamp(requested_start)
    window = prices.loc[prices.index >= requested_start, tickers]
    total = len(window)
    rows = {}
    for t in tickers:
        s = window[t]
        first = s.first_valid_index()
        rows[t] = {
            "First price": first,
            "Days available": int(s.notna().sum()),
            "Coverage": s.notna().sum() / total if total else np.nan,
            "Missing inside history": int(s.loc[first:].isna().sum()) if first is not None else total,
        }
    return pd.DataFrame(rows).T
