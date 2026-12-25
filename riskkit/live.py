"""Live prices: a background feed per set of symbols, and today's gain or loss.

Two sources, one interface:

- `YahooFeed`: no key. Yahoo's streaming socket pushes a message when a price
  changes; a quote request every 30 s fills in what the stream doesn't send.
  Unofficial and for personal use only, so the app never offers it on a public
  deployment (RISKKIT_PUBLIC=1).
- `FinnhubFeed`: the visitor's own free Finnhub key. Trades are streamed;
  quotes are polled within the free plan's request limit.

`SampleFeed` makes up prices for offline mode and is always labelled as simulated.

No Streamlit here. A feed runs two daemon threads (stream and poll) that stop by
themselves when nobody has read it for IDLE_SECONDS, so closed tabs cost nothing.

Regular-session trades and pre/after-hours trades are kept apart: "today's"
change is always the regular session against the previous close, the way a
broker shows it, and never mixes in an after-hours price.
"""

from __future__ import annotations

import base64
import json
import math
import re
import threading
import time
from dataclasses import dataclass, field, replace
from datetime import date, datetime
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

NEW_YORK = ZoneInfo("America/New_York")
IDLE_SECONDS = 90
NEWS_SECONDS = 300

# What the "around the world" board shows, per source: symbol -> name.
YAHOO_BOARD = {
    "^GSPC": "S&P 500", "^IXIC": "Nasdaq", "^DJI": "Dow Jones", "^RUT": "Russell 2000",
    "^VIX": "VIX (fear index)", "^TNX": "US 10-year yield (%)",
    "^FTSE": "London FTSE 100", "^GDAXI": "Germany DAX", "^N225": "Japan Nikkei 225", "^HSI": "Hang Seng (HK)",
    "BTC-USD": "Bitcoin", "ETH-USD": "Ethereum", "GC=F": "Gold", "CL=F": "Crude oil", "EURUSD=X": "Euro in dollars",
}
# Finnhub's free plan has no index levels, so ETFs that track them stand in.
FINNHUB_BOARD = {
    "SPY": "S&P 500 (SPY)", "QQQ": "Nasdaq 100 (QQQ)", "DIA": "Dow Jones (DIA)", "IWM": "Russell 2000 (IWM)",
    "EFA": "Europe and Japan (EFA)", "EEM": "Emerging markets (EEM)", "TLT": "Long Treasuries (TLT)",
    "GLD": "Gold (GLD)", "BINANCE:BTCUSDT": "Bitcoin",
}


@dataclass(frozen=True)
class Quote:
    symbol: str
    price: float                    # last regular-session price
    prev_close: float
    time: float                     # when that price traded (epoch seconds)
    name: str = ""
    currency: str = "USD"
    delay_min: int = 0              # the exchange's own delay, when the source reports one
    ext_price: float | None = None  # last pre-market or after-hours price
    ext_time: float | None = None

    @property
    def change_pct(self) -> float:
        return self.price / self.prev_close - 1

    @property
    def day(self) -> date:
        return datetime.fromtimestamp(self.time, NEW_YORK).date()


@dataclass(frozen=True)
class Headline:
    title: str
    source: str
    url: str
    time: float
    symbol: str = ""


@dataclass(frozen=True)
class Snapshot:
    quotes: dict[str, Quote] = field(default_factory=dict)
    news: tuple[Headline, ...] = ()
    market_open: bool | None = None     # US regular session; None = not known yet
    session: str = ""                   # "open", "pre-market", "after hours", "closed"
    streaming: bool = False
    error: str = ""


def around_the_clock(symbol: str) -> bool:
    """Crypto, currencies and futures don't follow the US stock session."""
    return symbol.endswith(("-USD", "=X", "=F")) or ":" in symbol


def _positive(x) -> float | None:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) and x > 0 else None


def _number(x) -> float:
    try:
        x = float(x)
    except (TypeError, ValueError):
        return 0.0
    return x if math.isfinite(x) else 0.0


# ------------------------------------------------------------------ the feed

class Feed:
    """Shared machinery. Subclasses fetch quotes and news and parse stream messages."""

    label = ""
    simulated = False
    poll_seconds = 30.0          # while the stream is up
    poll_seconds_down = 10.0     # while it isn't

    def __init__(self, symbols):
        self.symbols = tuple(dict.fromkeys(symbols))
        self._lock = threading.Lock()
        self._quotes: dict[str, Quote] = {}
        self._news: tuple[Headline, ...] = ()
        self._session = ""
        self._streaming = False
        self._error = ""
        self._seen = 0.0
        self._stop = threading.Event()
        self._threads: list[threading.Thread] = []

    # -- lifecycle
    def ensure(self) -> Feed:
        """Mark the feed as in use and (re)start any thread that isn't running."""
        with self._lock:
            self._seen = time.monotonic()
            if not self._stop.is_set() and not all(t.is_alive() for t in self._threads or [threading.Thread()]):
                alive = {t.name: t for t in self._threads if t.is_alive()}
                self._threads = [alive.get(n) or threading.Thread(target=f, name=n, daemon=True)
                                 for n, f in (("poll", self._poll_loop), ("stream", self._stream_loop))]
                for t in self._threads:
                    if t.name not in alive:
                        t.start()
        return self

    def stop(self) -> None:
        self._stop.set()

    def _running(self) -> bool:
        return not self._stop.is_set() and time.monotonic() - self._seen < IDLE_SECONDS

    def _sleep(self, seconds: float) -> None:
        end = time.monotonic() + seconds
        while self._running() and time.monotonic() < end:
            self._stop.wait(min(1.0, max(0.0, end - time.monotonic())))

    def snapshot(self) -> Snapshot:
        self._seen = time.monotonic()
        with self._lock:
            return Snapshot(dict(self._quotes), self._news, self._session == "open" if self._session else None,
                            self._session, self._streaming, self._error)

    # -- updates
    def _put(self, q: Quote) -> None:
        """Store a full quote unless a newer price is already here."""
        with self._lock:
            old = self._quotes.get(q.symbol)
            if old and old.time > q.time:
                q = replace(q, price=old.price, prev_close=old.prev_close, time=old.time)
            if old and (old.ext_time or 0) > (q.ext_time or 0):
                q = replace(q, ext_price=old.ext_price, ext_time=old.ext_time)
            self._quotes[q.symbol] = q

    def _tick(self, symbol: str, price: float, when: float, regular: bool, prev_close: float | None = None) -> None:
        """Apply one streamed trade."""
        with self._lock:
            q = self._quotes.get(symbol)
            if not regular:
                if q and when >= (q.ext_time or 0):
                    self._quotes[symbol] = replace(q, ext_price=price, ext_time=when)
                return
            if q is None:
                if prev_close:
                    self._quotes[symbol] = Quote(symbol, price, prev_close, when)
            elif when >= q.time:
                self._quotes[symbol] = replace(q, price=price, time=when, prev_close=prev_close or q.prev_close)

    def _poll_loop(self) -> None:
        news_at = -math.inf
        while self._running():
            try:
                self.poll()
                self._error = ""
            except Exception as e:  # network, rate limit, bad key: keep the last prices and say so
                self._error = self.describe(e)
            if self._running() and time.monotonic() - news_at > NEWS_SECONDS:
                news_at = time.monotonic()
                try:
                    self._news = tuple(self.fetch_news()) or self._news
                except Exception:
                    pass  # headlines are optional; the board says when there are none
            self._sleep(self.poll_seconds if self._streaming else self.poll_seconds_down)

    def _stream_loop(self) -> None:
        from websockets.sync.client import connect
        wait = 2.0
        while self._running():
            try:
                with connect(self.stream_url(), open_timeout=10, close_timeout=2) as ws:
                    sent = -math.inf
                    while self._running():
                        if time.monotonic() - sent > 15:      # Yahoo drops subscriptions that aren't renewed
                            for m in self.subscribe_messages(first=sent == -math.inf):
                                ws.send(json.dumps(m))
                            sent = time.monotonic()
                        try:
                            raw = ws.recv(timeout=5)
                        except TimeoutError:
                            continue
                        self._streaming, wait = True, 2.0
                        try:
                            self.on_message(raw)
                        except (ValueError, KeyError, TypeError, AttributeError):
                            continue        # one unreadable message must not end the stream
            except Exception:
                pass        # polling carries on, so prices still update, just less often
            self._streaming = False
            self._sleep(wait)
            wait = min(wait * 2, 60.0)

    # -- what a source provides
    def poll(self) -> None: ...
    def fetch_news(self) -> list[Headline]: return []
    def stream_url(self) -> str: raise NotImplementedError
    def subscribe_messages(self, first: bool) -> list[dict]: raise NotImplementedError
    def on_message(self, raw) -> None: raise NotImplementedError

    def describe(self, e: Exception) -> str:
        return f"{type(e).__name__}: {e}"[:200]


# --------------------------------------------------------------------- Yahoo

YAHOO_SESSIONS = {"REGULAR": "open", "PRE": "pre-market", "POST": "after hours"}


def parse_yahoo_quote(r: dict) -> Quote | None:
    """One entry of Yahoo's quote response."""
    price, when = _positive(r.get("regularMarketPrice")), _positive(r.get("regularMarketTime"))
    if price is None or when is None:
        return None
    # price - change, not regularMarketPreviousClose, so the pair always belongs to the same day
    prev = _positive(price - _number(r["regularMarketChange"])) if r.get("regularMarketChange") is not None \
        else _positive(r.get("regularMarketPreviousClose"))
    if prev is None:
        return None
    ext = max(((r.get(f"{k}MarketTime") or 0, _positive(r.get(f"{k}MarketPrice"))) for k in ("pre", "post")),
              key=lambda x: x[0])
    has_ext = ext[1] is not None and ext[0] > when
    return Quote(r["symbol"], price, prev, when, r.get("shortName") or "", r.get("currency") or "USD",
                 int(_number(r.get("exchangeDataDelayedBy"))), ext[1] if has_ext else None,
                 float(ext[0]) if has_ext else None)


def parse_yahoo_news(items: list[dict], symbol: str = "") -> list[Headline]:
    """Stories from Yahoo's search response. Only https links are kept."""
    out = []
    for it in items or []:
        url, when = str(it.get("link") or ""), _positive(it.get("providerPublishTime"))
        if it.get("title") and when and url.startswith("https://"):
            out.append(Headline(it["title"], it.get("publisher") or "", url, when, symbol))
    return out


def merge_news(items: list[Headline], limit: int = 12) -> list[Headline]:
    """Newest first, one entry per story."""
    seen: dict[str, Headline] = {}
    for h in sorted(items, key=lambda h: -h.time):
        seen.setdefault(h.title.strip().lower(), h)
    return list(seen.values())[:limit]


class YahooFeed(Feed):
    label = "Yahoo Finance"

    def __init__(self, symbols, news_symbols=()):
        super().__init__(symbols)
        self.news_symbols = tuple(news_symbols)[:5]

    def poll(self) -> None:
        from yfinance.data import YfData  # handles Yahoo's cookies; one request covers every symbol
        r = YfData().get_raw_json("https://query1.finance.yahoo.com/v7/finance/quote",
                                  params={"symbols": ",".join(self.symbols), "formatted": "false"})
        rows = (r.get("quoteResponse") or {}).get("result") or []
        if not rows:
            raise RuntimeError("Yahoo returned no quotes")
        for row in rows:
            q = parse_yahoo_quote(row)
            if q:
                self._put(q)
        state = next((x.get("marketState") for x in rows if x.get("symbol") == "^GSPC"), rows[0].get("marketState"))
        # an index has no pre/after-hours trading, so ask a stock or ETF for those
        stock = next((x.get("marketState") for x in rows if x.get("quoteType") in ("EQUITY", "ETF")), state)
        self._session = "open" if state == "REGULAR" else YAHOO_SESSIONS.get(stock, "closed").replace("open", "closed")

    def fetch_news(self) -> list[Headline]:
        import yfinance as yf
        items = parse_yahoo_news(yf.Search("stock market", max_results=1, news_count=8).news)
        for s in self.news_symbols:
            try:
                # search also returns loosely related stories; keep those tagged with the holding
                found = [n for n in yf.Search(s, max_results=1, news_count=6).news if s in (n.get("relatedTickers") or [])]
                items += parse_yahoo_news(found[:2], s)
            except Exception:
                continue
        return merge_news(items)

    def stream_url(self) -> str:
        return "wss://streamer.finance.yahoo.com/?version=2"

    def subscribe_messages(self, first: bool) -> list[dict]:
        return [{"subscribe": list(self.symbols)}]

    def on_message(self, raw) -> None:
        from google.protobuf.message import DecodeError
        from yfinance.pricing_pb2 import PricingData
        d = PricingData()
        try:
            d.ParseFromString(base64.b64decode(json.loads(raw).get("message", "")))
        except DecodeError:
            return
        price = _positive(d.price)
        if d.id not in self.symbols or price is None or not d.time:
            return
        # market_hours: 0 pre-market, 1 regular, 2 after hours, 3 extended
        regular = d.market_hours == 1 or around_the_clock(d.id)
        # protobuf can't tell "unchanged" from "not sent"; only a non-zero change gives us the previous close
        prev = _positive(d.price - d.change) if d.change else None
        self._tick(d.id, round(price, 6), d.time / 1000, regular, prev if regular else None)

    def describe(self, e: Exception) -> str:
        text = str(e)
        if "429" in text or "Too Many" in text or "RateLimit" in type(e).__name__:
            return "Yahoo is limiting requests right now. Prices may update more slowly for a few minutes."
        return f"Couldn't reach Yahoo Finance ({type(e).__name__})."


# ------------------------------------------------------------------- Finnhub

class FinnhubError(Exception):
    pass


def finnhub_symbol(ticker: str) -> str:
    """BRK-B (Yahoo) is BRK.B on Finnhub."""
    return re.sub(r"^([A-Z]+)-([A-Z])$", r"\1.\2", ticker)


def regular_hours(when: float) -> bool:
    t = datetime.fromtimestamp(when, NEW_YORK)
    return t.weekday() < 5 and (9, 30) <= (t.hour, t.minute) < (16, 0)


class FinnhubFeed(Feed):
    """Uses one visitor's own key. Keep it in that visitor's session, never in a shared cache."""

    label = "Finnhub"
    FREE_SYMBOLS = 50

    def __init__(self, symbols, key: str):
        super().__init__(tuple(symbols)[:self.FREE_SYMBOLS])
        self._key = key
        self._by_code = {finnhub_symbol(s): s for s in self.symbols}
        # the free plan allows 60 requests a minute; use at most about 40
        self.poll_seconds = self.poll_seconds_down = max(30.0, 1.5 * len(self.symbols) + 5)

    def _get(self, path: str, **params):
        import requests
        r = requests.get(f"https://finnhub.io/api/v1/{path}", params=params, timeout=10,
                         headers={"X-Finnhub-Token": self._key})    # a header, so the key is never in a URL we log
        if r.status_code in (401, 403):
            raise FinnhubError("Finnhub didn't accept this key. Copy it again from finnhub.io/dashboard.")
        if r.status_code == 429:
            raise FinnhubError("Finnhub's free request limit was reached. Prices resume within a minute.")
        r.raise_for_status()
        return r.json()

    def poll(self) -> None:
        s = self._get("stock/market-status", exchange="US")
        self._session = "open" if s.get("isOpen") else {"pre-market": "pre-market", "post-market": "after hours"}.get(
            s.get("session"), "closed")
        for code, sym in self._by_code.items():
            if not self._running():
                return
            q = self._get("quote", symbol=code)
            price, prev, when = _positive(q.get("c")), _positive(q.get("pc")), _positive(q.get("t"))
            if price and prev and when:
                self._put(Quote(sym, price, prev, when))

    def fetch_news(self) -> list[Headline]:
        return merge_news([Headline(n["headline"], n.get("source") or "", n["url"], float(n["datetime"]))
                           for n in self._get("news", category="general")[:40]
                           if n.get("headline") and str(n.get("url", "")).startswith("https://")])

    def stream_url(self) -> str:
        return f"wss://ws.finnhub.io?token={self._key}"

    def subscribe_messages(self, first: bool) -> list[dict]:
        return [{"type": "subscribe", "symbol": c} for c in self._by_code] if first else []

    def on_message(self, raw) -> None:
        m = json.loads(raw)
        if m.get("type") != "trade":
            return
        for t in m.get("data") or []:
            sym, price, when = self._by_code.get(t.get("s")), _positive(t.get("p")), _positive(t.get("t"))
            if sym and price and when:
                when /= 1000
                regular = around_the_clock(sym) or (self._session == "open" and regular_hours(when))
                self._tick(sym, price, when, regular)

    def describe(self, e: Exception) -> str:
        return str(e) if isinstance(e, FinnhubError) else f"Couldn't reach Finnhub ({type(e).__name__})."


# -------------------------------------------------------------------- sample

class SampleFeed(Feed):
    """Made-up movement around the synthetic closes, so the tab works offline. No threads."""

    label = "Simulated"
    simulated = True

    def __init__(self, closes: pd.DataFrame, seed: int = 7):
        closes = closes.ffill().dropna(axis=1).tail(2)
        super().__init__(closes.columns)
        self._rng = np.random.default_rng(seed)
        now = time.time()
        self._session, self._streaming, self._at = "open", True, now
        for s in self.symbols:
            self._quotes[s] = Quote(s, float(closes[s].iloc[-1]), float(closes[s].iloc[-2]), now)

    def ensure(self) -> SampleFeed:
        return self

    def snapshot(self) -> Snapshot:
        now = time.time()
        steps = min(now - self._at, 60.0)
        self._at = now
        for s, q in self._quotes.items():
            move = float(np.exp(self._rng.normal(0, 0.0003 * math.sqrt(steps))))
            self._quotes[s] = replace(q, price=q.price * move, time=now)
        return super().snapshot()


# ------------------------------------------------------------- today's change

@dataclass(frozen=True)
class DayChange:
    day: date | None            # the trading day the numbers belong to
    pct: float | None           # portfolio change; None until every holding has a price for `day`
    usd: float | None
    rows: pd.DataFrame          # one row per holding
    missing: tuple[str, ...]    # holdings without a price for `day`


def day_change(weights: pd.Series, value: float, quotes: dict[str, Quote]) -> DayChange:
    """The portfolio's change on the latest trading day, against the previous close.

    Treats `weights` and `value` as the portfolio at the previous close, so each
    holding's dollars are value x weight x its own change. If any holding has no
    price for that day the total is None: a partial total would look complete."""
    have = {t: quotes[t] for t in weights.index if t in quotes}
    days = [q.day for t, q in have.items() if not around_the_clock(t)] or [q.day for q in have.values()]
    day = max(days) if days else None
    rows, missing = [], []
    for t, w in weights.items():
        q = have.get(t)
        if q is None or (q.day != day and not around_the_clock(t)):
            missing.append(t)
        rows.append({"Holding": t, "Price": q.price if q else np.nan, "Change": q.change_pct if q else np.nan,
                     "Weight": w, "Dollars": value * w * q.change_pct if q else np.nan})
    df = pd.DataFrame(rows).set_index("Holding")
    if missing:
        return DayChange(day, None, None, df, tuple(missing))
    pct = float((df["Weight"] * df["Change"]).sum())
    return DayChange(day, pct, pct * value, df, ())


def _direction(x: float) -> str:
    return "a gain" if x > 0 else "a loss" if x < 0 else "no change"


def day_facts(dc: DayChange, snap: Snapshot, board: dict[str, str]) -> list[tuple[str, str, float, str, int]]:
    """Rows for assistant.facts.build_facts(extra=...): (key, label, value, unit, decimals).

    Labels say gain or loss in words and carry the date, so the AI can't present
    a closed market's last session as something happening now."""
    if dc.day is None:
        return []
    when = f"today, {dc.day}, so far" if snap.market_open else f"on the latest trading day, {dc.day} (market now closed)"
    rows = []
    if dc.pct is not None:
        rows += [("today.pct", f"Portfolio change {when}, {_direction(dc.pct)}, percent", dc.pct, "pct", 2),
                 ("today.usd", f"Portfolio change {when}, {_direction(dc.pct)}, in dollars", dc.usd, "usd", 0)]
    for t, r in dc.rows.iterrows():
        if t not in dc.missing:
            rows += [(f"today.{t}.pct", f"{t} price change {when}, {_direction(r['Change'])}", r["Change"], "pct", 2),
                     (f"today.{t}.usd", f"{t} effect on the portfolio {when}, {_direction(r['Change'])}, in dollars",
                      r["Dollars"], "usd", 0)]
    for s in ("^GSPC", "^IXIC", "^DJI"):
        q = snap.quotes.get(s)
        if q and q.day == dc.day and s in board:
            rows.append((f"today.market.{s}", f"{board[s]} index change {when}, {_direction(q.change_pct)}",
                         q.change_pct, "pct", 2))
    return rows


def age_text(when: float, now: float | None = None) -> str:
    s = max(0, int((time.time() if now is None else now) - when))
    if s < 60:
        return f"{s} s ago"
    if s < 3600:
        return f"{s // 60} min ago"
    return f"{s // 3600} h ago" if s < 86400 else f"{s // 86400} d ago"
