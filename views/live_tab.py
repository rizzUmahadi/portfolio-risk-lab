"""Live tab: today's gain or loss, live prices, world markets and headlines.

The page redraws every second. Prices themselves change when a trade happens and
the source sends it, so every price shows its age.

Where prices come from:
- on your own computer: Yahoo Finance, no key (personal use only);
- on a public deployment (RISKKIT_PUBLIC=1): the visitor's own free Finnhub key.
  Free market data may not be shown to other people, so the owner's feed is never
  shared with visitors. The key lives in st.session_state only, like the AI keys.
"""

from __future__ import annotations

import html
import time
from datetime import datetime

import pandas as pd
import streamlit as st

from riskkit import live
from ui import GAIN, LOSS, pct, text_table, usd, usd_signed
from views.context import Context

KEY = "live_finnhub_key"
SESSION_TEXT = {"open": "US market open", "pre-market": "US pre-market", "after hours": "US after hours",
                "closed": "US market closed"}


def _public() -> bool:
    import os
    return os.environ.get("RISKKIT_PUBLIC", "").strip() in ("1", "true", "yes")


@st.cache_resource(show_spinner=False, max_entries=8)
def _yahoo(symbols: tuple[str, ...], news_symbols: tuple[str, ...]) -> live.Feed:
    return live.YahooFeed(symbols, news_symbols)


def _own(sig: tuple, make) -> live.Feed:
    """A feed that belongs to this browser session only."""
    held = st.session_state.get("_live_feed")
    if held is None or held[0] != sig:
        if held:
            held[1].stop()
        held = (sig, make())
        st.session_state["_live_feed"] = held
    return held[1]


def feed_for(ctx: Context) -> tuple[live.Feed | None, dict[str, str]]:
    """The feed for this portfolio and the board of markets it covers.
    None if a visitor still has to paste a key."""
    if ctx.used == "sample":
        closes = ctx.prices[list(dict.fromkeys([*ctx.tickers, ctx.benchmark]))]
        board = {ctx.benchmark: f"{ctx.benchmark} (benchmark)"}
        return _own(("sample", tuple(closes.columns)), lambda: live.SampleFeed(closes)), board
    if _public():
        key = (st.session_state.get(KEY) or "").strip()
        if not key:
            return None, live.FINNHUB_BOARD
        symbols = tuple(dict.fromkeys([*ctx.tickers, *live.FINNHUB_BOARD]))
        return _own((symbols, key), lambda: live.FinnhubFeed(symbols, key)).ensure(), live.FINNHUB_BOARD
    symbols = tuple(dict.fromkeys([*ctx.tickers, *live.YAHOO_BOARD]))
    top = tuple(ctx.weights.sort_values(ascending=False).index[:5])
    return _yahoo(symbols, top).ensure(), live.YAHOO_BOARD


def today_facts(ctx: Context) -> list[tuple[str, str, float, str, int]]:
    """Today's numbers for the Ask tab's fact sheet, as they are right now."""
    feed, board = feed_for(ctx)
    if feed is None:
        return []
    snap = feed.snapshot()
    return live.day_facts(live.day_change(ctx.weights, ctx.portfolio_value, snap.quotes), snap, board)


# ------------------------------------------------------------------- drawing

def _color(v) -> str:
    return "" if pd.isna(v) or v == 0 else f"color: {GAIN if v > 0 else LOSS}"


def _track(dc: live.DayChange, ctx: Context) -> list[float]:
    """Portfolio change in dollars at each redraw since the tab was opened (last 10 minutes)."""
    sig = (dc.day, ctx.portfolio_value, tuple(ctx.weights.items()))
    held = st.session_state.get("_live_track")
    if held is None or held[0] != sig:
        held = (sig, [])
        st.session_state["_live_track"] = held
    if dc.usd is not None:
        held[1].append(round(dc.usd, 2))
        del held[1][:-600]
    return held[1]


def _status(snap: live.Snapshot, feed: live.Feed) -> None:
    now = datetime.now(live.NEW_YORK)
    pills = []
    if feed.simulated:
        pills.append('<span class="pill sample">● Simulated prices, not real</span>')
    elif snap.session:
        css = "live" if snap.market_open else "sample"
        pills.append(f'<span class="pill {css}">● {SESSION_TEXT[snap.session]}</span>')
    if not feed.simulated:
        how = "streaming" if snap.streaming else f"checking every {feed.poll_seconds_down:.0f} s"
        pills.append(f'<span class="pill">{feed.label}, {how}</span>')
    pills.append(f'<span class="pill">{now:%H:%M:%S} New York</span>')
    st.markdown("".join(pills), unsafe_allow_html=True)
    if snap.error:
        st.warning(snap.error, icon="⚠️")
    if not feed.simulated and snap.session and not snap.market_open:
        st.caption("US stocks aren't in their regular session, so the numbers below are from the latest trading "
                   "day and stay still until the next open. Bitcoin, currencies and other countries' markets can still move.")


def _headline_numbers(dc: live.DayChange, ctx: Context) -> None:
    c = st.columns(3)
    label = f"Your portfolio, {dc.day:%a %d %b}" if dc.day else "Your portfolio"
    track = _track(dc, ctx)
    c[0].metric(label, usd_signed(dc.usd) if dc.usd is not None else "n/a", pct(dc.pct, 2) if dc.pct is not None else None,
                chart_data=track if len(track) > 1 else None, chart_type="line",
                help="Gain or loss since the previous close, assuming your weights and value were set at that close. "
                     "Before dividends, fees and tax.")
    c[1].metric("Value now", usd(ctx.portfolio_value + dc.usd) if dc.usd is not None else "n/a")
    ok = dc.rows.drop(index=list(dc.missing))
    if len(ok):
        worst, best = ok["Dollars"].idxmin(), ok["Dollars"].idxmax()
        pick = worst if (dc.usd or 0) < 0 else best
        c[2].metric("Biggest driver", pick, f"{ok.loc[pick, 'Dollars']:+,.0f} USD")
    if dc.missing:
        st.warning(f"No price for {', '.join(dc.missing)} on this trading day yet, so the total isn't shown.", icon="⚠️")


def _table(rows: list[dict], first: str) -> None:
    df = pd.DataFrame(rows).set_index(first)
    formats = {"Price": "{:,.2f}", "Change": "{:+.2%}", "Outside hours": "{:,.2f}", "Dollars": "{:+,.0f}"}
    colored = {c: df[c].map(_color) for c in ("Change", "Dollars") if c in df}
    if "Outside hours" in df and df["Outside hours"].isna().all():
        df = df.drop(columns="Outside hours")
    out, cfg = text_table(df, formats)
    styled = out.style.apply(lambda col: colored.get(col.name, pd.Series("", index=out.index)), axis=0)
    st.dataframe(styled, column_config=cfg, width="stretch", height=38 + 35 * len(out))


def _age(q: live.Quote, now: float) -> str:
    late = q.delay_min and q.delay_min * 60 <= now - q.time < 3600     # the age already includes the delay; say why
    return live.age_text(q.time, now) + (" (delayed)" if late else "")


def _news(items: tuple[live.Headline, ...]) -> None:
    if not items:
        st.caption("No headlines yet.")
        return
    rows = []
    for h in items:
        tag = f"<b>{html.escape(h.symbol)}</b> " if h.symbol else ""
        rows.append(f'<div class="insight info">{tag}<a href="{html.escape(h.url, quote=True)}" target="_blank" '
                    f'rel="noopener noreferrer">{html.escape(h.title)}</a><br>'
                    f'<small>{html.escape(h.source)} · {live.age_text(h.time)}</small></div>')
    # Titles come from outside: escaped for HTML, and $ kept from being read as maths
    st.markdown("".join(rows).replace("$", "&#36;"), unsafe_allow_html=True)


def _board(ctx: Context) -> None:
    feed, board = feed_for(ctx)
    if feed is None:
        return
    snap = feed.snapshot()
    now = time.time()
    _status(snap, feed)
    if not snap.quotes:
        if not snap.error:
            st.info("Connecting to live prices…", icon=":material/sync:")
        return
    dc = live.day_change(ctx.weights, ctx.portfolio_value, snap.quotes)
    _headline_numbers(dc, ctx)

    left, right = st.columns([1.15, 1])
    with left:
        st.markdown("##### Your holdings")
        rows = []
        for t, r in dc.rows.iterrows():
            q = snap.quotes.get(t)
            rows.append({"Holding": t, "Price": r["Price"], "Change": r["Change"], "Dollars": r["Dollars"],
                         "Outside hours": q.ext_price if q else None, "Last trade": _age(q, now) if q else "–"})
        _table(rows, "Holding")
        if not feed.simulated:
            st.markdown("##### Headlines")
            _news(snap.news)
    with right:
        st.markdown("##### Around the world" if not feed.simulated else "##### Benchmark")
        rows = [{"Market": name, "Price": snap.quotes[s].price, "Change": snap.quotes[s].change_pct,
                 "Last trade": _age(snap.quotes[s], now)} for s, name in board.items() if s in snap.quotes]
        if rows:
            _table(rows, "Market")


def _ask_for_key() -> None:
    st.info("Live prices need your own free data key. Free market data is licensed to one person, so this site "
            "can't share its own.", icon=":material/key:")
    st.markdown("1. Make a free account at [finnhub.io/register](https://finnhub.io/register).\n"
                "2. Copy the key shown on your dashboard and paste it here.")


def render(ctx: Context) -> None:
    st.markdown("#### Live")
    st.markdown('<div class="section-note">The page refreshes every second. A price changes only when a new trade '
                'arrives, so each one shows how old it is.</div>', unsafe_allow_html=True)
    if ctx.used != "sample" and _public():
        if not st.session_state.get(KEY):
            _ask_for_key()
        # Not labelled "API key": that wording belongs to the Ask tab's AI keys
        st.text_input("Your Finnhub key", type="password", key=KEY, placeholder="paste your key",
                      help="Kept in this browser session only and sent only to Finnhub. Never saved or logged.")
        if st.session_state.get(KEY):
            st.button("Forget my Finnhub key", icon=":material/delete:",
                      on_click=lambda: st.session_state.update({KEY: ""}))
        else:
            return
    on = st.toggle("Update every second", value=True, key="live_on")
    st.fragment(_board, run_every=1.0 if on else None)(ctx)
