"""Alpaca adapter against a fake in-memory Alpaca: no network, no credentials."""

from __future__ import annotations

import io
import json
import urllib.error
from datetime import datetime
from urllib.parse import parse_qs, urlparse

import pytest

from sarb.live import alpaca as alpaca_mod
from sarb.live.alpaca import (
    LIVE_URL,
    PAPER_URL,
    AlpacaBroker,
    AlpacaError,
    from_alpaca_symbol,
    to_alpaca_symbol,
    urllib_transport,
)
from sarb.live.broker import Order


class FakeAlpaca:
    def __init__(self, blocked: bool = False) -> None:
        self.calls: list[tuple[str, str, dict, object]] = []
        self.orders: dict[str, dict] = {}
        self.blocked = blocked

    def __call__(self, method, url, headers, body):
        self.calls.append((method, url, dict(headers), body))
        u = urlparse(url)
        q = parse_qs(u.query)
        path = u.path
        if path == "/v2/account":
            return 200, {"equity": "100000.5", "trading_blocked": self.blocked}
        if path == "/v2/positions":
            return 200, [
                {"symbol": "BRK.B", "qty": "10", "side": "long"},
                {"symbol": "XOM", "qty": "-5", "side": "short"},
                {"symbol": "T", "qty": "3", "side": "short"},
            ]
        if path.startswith("/v2/positions/"):
            sym = path.rsplit("/", 1)[1]
            if sym == "XOM":
                return 200, {"symbol": "XOM", "qty": "5", "side": "short"}
            return 404, {"message": "position does not exist"}
        if path == "/v2/orders" and method == "POST":
            cid = body.get("client_order_id")
            if cid in self.orders:
                return 422, {"code": 40010001, "message": "client_order_id must be unique"}
            if body["symbol"] == "BAD":
                return 403, {"message": "insufficient buying power"}
            o = {
                "id": f"id{len(self.orders)}",
                "client_order_id": cid,
                "symbol": body["symbol"],
                "side": body["side"],
                "qty": body["qty"],
                "status": "accepted",
                "filled_qty": "0",
                "filled_avg_price": None,
            }
            self.orders[cid] = o
            return 200, o
        if path == "/v2/orders:by_client_order_id":
            return 200, self.orders[q["client_order_id"][0]]
        if path == "/v2/orders" and method == "GET":
            return 200, list(self.orders.values())
        if path.startswith("/v2/orders/"):
            return 200, next(o for o in self.orders.values() if o["id"] == path.rsplit("/", 1)[1])
        if path == "/v2/clock":
            return 200, {"is_open": False, "next_open": "2025-01-03T09:30:00-05:00"}
        if path == "/v2/calendar":
            return 200, [{"date": "2025-01-02"}, {"date": "2025-01-03"}]
        if path == "/v2/account/portfolio/history":
            return 200, {"timestamp": [1735776000, 1735862400], "equity": [100000.0, 100250.0]}
        return 500, {"message": f"unexpected {method} {path}"}


@pytest.fixture
def fake():
    return FakeAlpaca()


@pytest.fixture
def broker(fake):
    return AlpacaBroker("key", "secret", transport=fake)


def test_paper_is_the_default_and_live_needs_explicit_consent(fake):
    assert AlpacaBroker("k", "s", transport=fake).base_url == PAPER_URL
    with pytest.raises(ValueError, match="live"):
        AlpacaBroker("k", "s", paper=False, transport=fake)
    assert AlpacaBroker("k", "s", paper=False, allow_live=True, transport=fake).base_url == LIVE_URL
    with pytest.raises(ValueError, match="empty"):
        AlpacaBroker("", "s", transport=fake)


def test_credentials_from_environment(fake):
    with pytest.raises(ValueError, match="ALPACA_API_KEY_ID"):
        AlpacaBroker.from_env(env={}, transport=fake)
    b = AlpacaBroker.from_env(
        env={"ALPACA_API_KEY_ID": "k", "ALPACA_API_SECRET_KEY": "s"}, transport=fake
    )
    b.get_account()
    headers = fake.calls[-1][2]
    assert headers == {"APCA-API-KEY-ID": "k", "APCA-API-SECRET-KEY": "s"}


def test_account_and_positions(broker):
    assert broker.get_account_value() == 100000.5
    assert broker.get_all_positions() == {"BRK-B": 10.0, "XOM": -5.0, "T": -3.0}
    assert broker.get_position("XOM") == -5.0
    assert broker.get_position("AAPL") == 0.0  # 404 means no position
    blocked = AlpacaBroker("k", "s", transport=FakeAlpaca(blocked=True))
    with pytest.raises(AlpacaError, match="blocked"):
        blocked.get_account()


def test_market_on_open_order_body(broker, fake):
    order = Order(
        ticker="BRK-B", quantity=-7.0, time_in_force="opg", client_order_id="sarb-2025-01-02-BRK-B"
    )
    assert broker.submit_order(order) is None  # fills arrive asynchronously
    method, url, _, body = fake.calls[-1]
    assert method == "POST" and url == PAPER_URL + "/v2/orders"
    assert body == {
        "symbol": "BRK.B",
        "qty": "7",
        "side": "sell",
        "type": "market",
        "time_in_force": "opg",
        "client_order_id": "sarb-2025-01-02-BRK-B",
    }
    assert broker.submitted[-1]["status"] == "accepted"


def test_resubmitting_the_same_order_does_not_double_trade(broker, fake):
    order = Order(ticker="AAPL", quantity=3.0, time_in_force="opg", client_order_id="cid-1")
    broker.submit_order(order)
    broker.submit_order(order)
    assert len(fake.orders) == 1
    assert broker.submitted[-1]["duplicate"] is True
    assert broker.submitted[-1]["id"] == broker.submitted[0]["id"]


def test_order_validation_and_errors(broker):
    with pytest.raises(ValueError, match="whole shares"):
        broker.submit_order(Order(ticker="A", quantity=1.5))
    with pytest.raises(ValueError, match="market"):
        broker.submit_order(Order(ticker="A", quantity=1.0, order_type="limit"))
    with pytest.raises(AlpacaError, match="buying power"):
        broker.submit_order(Order(ticker="BAD", quantity=1.0, client_order_id="x"))


def test_fills_orders_calendar_and_history(broker, fake):
    broker.submit_order(Order(ticker="AAPL", quantity=2.0, client_order_id="c1"))
    broker.submit_order(Order(ticker="MSFT", quantity=-4.0, client_order_id="c2"))
    fake.orders["c2"].update(
        filled_qty="4", filled_avg_price="410.5", filled_at="2025-01-03T14:30:01Z"
    )
    fills = broker.fills(broker.list_orders())
    assert len(fills) == 1 and fills[0].ticker == "MSFT" and fills[0].quantity == -4.0
    assert fills[0].fill_price == 410.5
    assert broker.get_order("id1")["symbol"] == "MSFT"
    assert broker.get_order_by_client_id("c1")["symbol"] == "AAPL"
    assert broker.get_clock()["is_open"] is False
    assert list(broker.trading_days("2025-01-02", "2025-01-03").day) == [2, 3]
    eq = broker.equity_history()
    assert eq.iloc[-1] == 100250.0 and eq.index[0].hour == 0


def test_symbol_mapping():
    assert to_alpaca_symbol("BRK-B") == "BRK.B" and from_alpaca_symbol("BF.B") == "BF-B"


class _Resp(io.BytesIO):
    status = 200

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


def test_urllib_transport_success_and_http_error(monkeypatch):
    seen = {}

    def ok(req, timeout):
        seen["method"], seen["body"] = req.get_method(), req.data
        seen["ctype"] = req.get_header("Content-type")
        return _Resp(json.dumps({"ok": True}).encode())

    monkeypatch.setattr(alpaca_mod.urllib.request, "urlopen", ok)
    status, payload = urllib_transport("POST", "https://x/v2/orders", {"a": "b"}, {"q": 1})
    assert (status, payload) == (200, {"ok": True})
    assert seen == {"method": "POST", "body": b'{"q": 1}', "ctype": "application/json"}

    def err(req, timeout):
        raise urllib.error.HTTPError(
            req.full_url, 422, "bad", {}, io.BytesIO(b'{"message": "nope"}')
        )

    monkeypatch.setattr(alpaca_mod.urllib.request, "urlopen", err)
    assert urllib_transport("GET", "https://x", {}, None) == (422, {"message": "nope"})

    def html(req, timeout):
        raise urllib.error.HTTPError(req.full_url, 502, "bad", {}, io.BytesIO(b"<html>"))

    monkeypatch.setattr(alpaca_mod.urllib.request, "urlopen", html)
    assert urllib_transport("GET", "https://x", {}, None) == (502, "<html>")


def test_fill_timestamps_default_to_now(broker):
    fills = broker.fills(
        [{"symbol": "A", "side": "buy", "filled_qty": "1", "filled_avg_price": "10"}]
    )
    assert isinstance(fills[0].timestamp, datetime)
