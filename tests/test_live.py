"""Live prices: parsing, the regular/after-hours split, today's change, and the feed threads (no network)."""
import base64
import json
import time
from datetime import datetime

import pandas as pd
import pytest

from riskkit import live
from riskkit.assistant.check import check
from riskkit.assistant.facts import build_facts, by_key
from riskkit.live import NEW_YORK, Quote, Snapshot, day_change, day_facts


def at(text: str) -> float:
    return datetime.fromisoformat(text).replace(tzinfo=NEW_YORK).timestamp()


NOON = at("2026-12-23 12:00")


def quotes(**kw):
    return {s.replace("_", "-"): Quote(s.replace("_", "-"), p, prev, NOON) for s, (p, prev) in kw.items()}


def yahoo_msg(**kw) -> str:
    from yfinance.pricing_pb2 import PricingData
    return json.dumps({"type": "pricing",
                       "message": base64.b64encode(PricingData(**kw).SerializeToString()).decode()})


# ------------------------------------------------------------- today's change

def test_day_change_is_weighted_and_adds_up():
    dc = day_change(pd.Series({"AAPL": 0.4, "TLT": 0.6}), 100_000, quotes(AAPL=(98, 100), TLT=(101, 100)))
    assert dc.pct == pytest.approx(0.4 * -0.02 + 0.6 * 0.01)
    assert dc.usd == pytest.approx(-200) and dc.rows["Dollars"].sum() == pytest.approx(dc.usd)
    assert dc.day.isoformat() == "2026-12-23" and not dc.missing


def test_no_total_when_a_holding_is_missing_or_from_another_day():
    w = pd.Series({"AAPL": 0.5, "TLT": 0.5})
    assert day_change(w, 1000, quotes(AAPL=(98, 100))).missing == ("TLT",)
    q = quotes(AAPL=(98, 100)) | {"TLT": Quote("TLT", 90, 91, at("2026-12-22 15:59"))}
    dc = day_change(w, 1000, q)
    assert dc.usd is None and dc.pct is None and dc.missing == ("TLT",)
    assert day_change(w, 1000, {}).day is None


def test_weekend_bitcoin_does_not_move_the_stock_day():
    q = {"AAPL": Quote("AAPL", 98, 100, at("2026-12-18 15:59")),
         "BTC-USD": Quote("BTC-USD", 101, 100, at("2026-12-20 10:00"))}
    dc = day_change(pd.Series({"AAPL": 0.5, "BTC-USD": 0.5}), 1000, q)
    assert dc.day.isoformat() == "2026-12-18" and dc.usd == pytest.approx(-5)


# ---------------------------------------------------------------------- Yahoo

def test_yahoo_quote_parsing_keeps_after_hours_apart():
    row = {"symbol": "AAPL", "regularMarketPrice": 98.0, "regularMarketChange": -2.0, "regularMarketTime": 1000,
           "regularMarketPreviousClose": 55.0, "postMarketPrice": 97.0, "postMarketTime": 2000,
           "exchangeDataDelayedBy": 15, "currency": "USD"}
    q = live.parse_yahoo_quote(row)
    assert (q.price, q.prev_close, q.ext_price, q.delay_min) == (98, 100, 97, 15)
    assert live.parse_yahoo_quote({**row, "postMarketTime": 500}).ext_price is None     # older than the close
    assert live.parse_yahoo_quote({"symbol": "X"}) is None


def test_yahoo_stream_ticks():
    f = live.YahooFeed(["AAPL", "BTC-USD"])
    f._put(Quote("AAPL", 98, 100, 1000))
    f.on_message(yahoo_msg(id="AAPL", price=97, change=-3, time=1_001_000, market_hours=1))
    q = f._quotes["AAPL"]
    assert q.price == 97 and q.prev_close == pytest.approx(100) and q.time == 1001
    f.on_message(yahoo_msg(id="AAPL", price=90, change=-7, time=1_002_000, market_hours=2))      # after hours
    q = f._quotes["AAPL"]
    assert q.price == 97 and q.ext_price == 90 and q.prev_close == pytest.approx(100)
    f.on_message(yahoo_msg(id="AAPL", price=50, change=-1, time=900_000, market_hours=1))        # late message
    assert f._quotes["AAPL"].price == 97
    f.on_message(yahoo_msg(id="BTC-USD", price=101, change=1, time=1_000_000))                   # no session flag
    assert f._quotes["BTC-USD"].prev_close == pytest.approx(100)
    f.on_message(yahoo_msg(id="TSLA", price=1, change=1, time=1_000_000, market_hours=1))        # not ours
    assert "TSLA" not in f._quotes


def test_new_day_moves_the_previous_close():
    f = live.YahooFeed(["AAPL"])
    f._put(Quote("AAPL", 98, 100, at("2026-12-22 15:59")))
    f.on_message(yahoo_msg(id="AAPL", price=99, change=1, time=int(at("2026-12-23 09:31") * 1000), market_hours=1))
    q = f._quotes["AAPL"]
    assert q.prev_close == pytest.approx(98) and q.day.isoformat() == "2026-12-23"


def test_a_slower_quote_request_does_not_overwrite_a_newer_trade():
    f = live.YahooFeed(["AAPL"])
    f._put(Quote("AAPL", 97, 100, 1001))
    f._put(Quote("AAPL", 98, 100, 1000, name="Apple"))
    assert f._quotes["AAPL"].price == 97 and f._quotes["AAPL"].name == "Apple"


def test_yahoo_news_parsing_drops_unsafe_links_and_duplicates():
    def item(title, url, when=2000):
        return {"title": title, "providerPublishTime": when, "publisher": "P", "link": url}
    items = live.parse_yahoo_news([item("A", "https://a"), item("a ", "https://b", 1000),
                                   item("bad", "javascript:alert(1)"), {}, item("B", "https://c", None)])
    assert [h.title for h in live.merge_news(items)] == ["A"]


# -------------------------------------------------------------------- Finnhub

def test_finnhub_poll_and_trades(monkeypatch):
    f = live.FinnhubFeed(["BRK-B", "BINANCE:BTCUSDT"], "secret")
    f._seen = time.monotonic()
    replies = {"stock/market-status": {"isOpen": True, "session": "regular"}, "quote": {"c": 98, "pc": 100, "t": NOON}}
    asked = []
    monkeypatch.setattr(f, "_get", lambda path, **p: asked.append(p.get("symbol")) or replies[path])
    f.poll()
    assert "BRK.B" in asked and f._quotes["BRK-B"].price == 98 and f.snapshot().market_open

    def trade(s, p, t):
        f.on_message(json.dumps({"type": "trade", "data": [{"s": s, "p": p, "t": t * 1000}]}))
    trade("BRK.B", 97, NOON + 1)
    assert f._quotes["BRK-B"].price == 97 and f._quotes["BRK-B"].prev_close == 100
    trade("BRK.B", 90, at("2026-12-23 16:30"))      # after the close, even if the last status said open
    assert f._quotes["BRK-B"].price == 97 and f._quotes["BRK-B"].ext_price == 90
    f.on_message('{"type":"ping"}')


def test_finnhub_errors_are_plain_and_never_show_the_key():
    f = live.FinnhubFeed(["SPY"], "secret-key")
    assert "secret-key" not in f.describe(ConnectionError("wss://ws.finnhub.io?token=secret-key"))
    assert "limit" in f.describe(live.FinnhubError("Finnhub's free request limit was reached."))


# -------------------------------------------------------------------- threads

def test_feed_streams_reports_errors_and_stops_when_idle(monkeypatch):
    """The real loops against a local socket server: a trade arrives, and unread feeds shut down."""
    from websockets.sync.server import serve

    def handler(ws):
        ws.recv()
        ws.send("not json")
        ws.send(yahoo_msg(id="AAPL", price=97, change=-3, time=1_001_000, market_hours=1))
        time.sleep(3)

    import threading
    with serve(handler, "127.0.0.1", 0) as server:
        threading.Thread(target=server.serve_forever, daemon=True).start()

        class Local(live.YahooFeed):
            def stream_url(self): return f"ws://127.0.0.1:{server.socket.getsockname()[1]}"
            def poll(self): raise RuntimeError("429 Too Many Requests")
            def fetch_news(self): return []

        monkeypatch.setattr(live, "IDLE_SECONDS", 1.5)
        f = Local(["AAPL"]).ensure()
        end = time.monotonic() + 10
        while time.monotonic() < end and not (f._quotes and f._error):
            f.snapshot()
            time.sleep(0.05)
        s = f.snapshot()
        assert s.quotes["AAPL"].price == 97 and s.streaming and "limiting" in s.error
        for t in f._threads:
            t.join(12)
        assert not any(t.is_alive() for t in f._threads)
        server.shutdown()


# ------------------------------------------------------------- Ask the Lab

RISK = {"annual_volatility": 0.142}


def test_today_facts_pass_the_checker_and_go_last():
    snap = Snapshot(quotes(AAPL=(98, 100)) | {"^GSPC": Quote("^GSPC", 6000, 6060, NOON)}, market_open=False, session="closed")
    dc = day_change(pd.Series({"AAPL": 1.0}), 100_000, snap.quotes)
    facts = build_facts(RISK, 100_000, extra=day_facts(dc, snap, live.YAHOO_BOARD))
    assert facts[:2] == build_facts(RISK, 100_000)          # risk facts keep their IDs
    k = by_key(facts)
    assert k["today.usd"].shown == "-$2,000" and "a loss" in k["today.usd"].label
    assert "market now closed" in k["today.pct"].label and k["today.market.^GSPC"].shown == "-0.99%"
    f, p = k["today.usd"].id, k["today.pct"].id
    assert check(f"You lost $2,000 [{f}], or 2.00% [{p}], on 2026-12-23.", [f, p], facts)["ok"]
    assert not check(f"You lost $2,500 [{f}].", [f], facts)["ok"]


def test_today_rule_is_added_only_with_today_facts():
    from riskkit.assistant import ask as mod
    from tests.assistant_fakes import FakeClient, reply
    seen = []
    client = FakeClient(lambda system, user: seen.append(system) or reply("ok"))
    snap = Snapshot(quotes(AAPL=(98, 100)), market_open=True, session="open")
    extra = day_facts(day_change(pd.Series({"AAPL": 1.0}), 1000, snap.quotes), snap, {})
    mod.ask("q", build_facts(RISK), client)
    mod.ask("q", build_facts(RISK, extra=extra), client)
    assert seen[0] == mod.SYSTEM and seen[1] == mod.SYSTEM + mod.TODAY_RULE


def test_age_text():
    assert [live.age_text(0, s) for s in (5, 125, 7300, 200_000)] == ["5 s ago", "2 min ago", "2 h ago", "2 d ago"]
