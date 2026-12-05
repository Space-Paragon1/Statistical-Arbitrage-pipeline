"""Alpaca broker adapter (Trading API v2, REST, standard library only).

* **Paper by default.** The adapter talks to ``paper-api.alpaca.markets``; the
  live endpoint is refused unless ``allow_live=True`` is passed explicitly.
* **Market-on-open orders.** The live job runs after the close and submits
  ``time_in_force="opg"`` orders, which execute in the next opening auction:
  the same fill the backtest's ``next_open`` execution assumes. Alpaca accepts
  them between 7:00 pm and 9:28 am Eastern.
* **Safe to resubmit.** Every order carries a deterministic client order id, so
  a rerun of the same day cannot double-trade: Alpaca rejects the duplicate and
  the adapter records the original order instead.
* **Testable.** All HTTP goes through an injectable ``transport``; the tests use
  a fake one and never touch the network.

Credentials come from ``ALPACA_API_KEY_ID`` and ``ALPACA_API_SECRET_KEY``.
Symbols use Yahoo's convention inside the pipeline (``BRK-B``) and Alpaca's on
the wire (``BRK.B``).
"""

from __future__ import annotations

import json
import os
import urllib.error
import urllib.parse
import urllib.request
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any
from zoneinfo import ZoneInfo

import pandas as pd

from sarb.live.broker import BaseBroker, Fill, Order

PAPER_URL = "https://paper-api.alpaca.markets"
LIVE_URL = "https://api.alpaca.markets"
KEY_ENV = "ALPACA_API_KEY_ID"
SECRET_ENV = "ALPACA_API_SECRET_KEY"
EASTERN = ZoneInfo("America/New_York")

Transport = Callable[[str, str, Mapping[str, str], Any], tuple[int, Any]]


class AlpacaError(RuntimeError):
    def __init__(self, status: int, payload: Any, what: str) -> None:
        msg = payload.get("message") if isinstance(payload, dict) else payload
        super().__init__(f"Alpaca {what} failed ({status}): {msg}")
        self.status = status
        self.payload = payload


def urllib_transport(
    method: str, url: str, headers: Mapping[str, str], body: Any, timeout: float = 30.0
) -> tuple[int, Any]:
    """Minimal JSON-over-HTTPS transport."""
    data = None if body is None else json.dumps(body).encode()
    req = urllib.request.Request(url, data=data, method=method, headers=dict(headers))
    if data is not None:
        req.add_header("Content-Type", "application/json")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:  # base URL is https
            raw = resp.read()
            return resp.status, json.loads(raw) if raw else None
    except urllib.error.HTTPError as err:
        raw = err.read()
        try:
            payload = json.loads(raw) if raw else None
        except json.JSONDecodeError:
            payload = raw.decode(errors="replace")
        return err.code, payload


def opg_window_open(now: datetime) -> bool:
    """Whether Alpaca accepts market-on-open (``opg``) orders at ``now``.

    The window runs from 7:00 pm to 9:28 am US Eastern; orders sent between
    9:28 am and 7:00 pm are rejected. ``now`` must be timezone-aware.
    """
    if now.tzinfo is None:
        raise ValueError("now must be timezone-aware")
    et = now.astimezone(EASTERN)
    minutes = et.hour * 60 + et.minute
    return minutes >= 19 * 60 or minutes < 9 * 60 + 28


def to_alpaca_symbol(ticker: str) -> str:
    return ticker.replace("-", ".")


def from_alpaca_symbol(symbol: str) -> str:
    return symbol.replace(".", "-")


@dataclass
class AlpacaBroker(BaseBroker):
    key_id: str
    secret_key: str
    paper: bool = True
    allow_live: bool = False
    transport: Transport = urllib_transport
    submitted: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self.paper and not self.allow_live:
            raise ValueError(
                "Refusing the live Alpaca endpoint: pass allow_live=True only if you mean "
                "to trade real money."
            )
        if not self.key_id or not self.secret_key:
            raise ValueError("Alpaca credentials are empty")

    @classmethod
    def from_env(
        cls,
        paper: bool = True,
        allow_live: bool = False,
        env: Mapping[str, str] | None = None,
        transport: Transport = urllib_transport,
    ) -> AlpacaBroker:
        env = os.environ if env is None else env
        key, secret = env.get(KEY_ENV, ""), env.get(SECRET_ENV, "")
        if not key or not secret:
            raise ValueError(f"Set {KEY_ENV} and {SECRET_ENV} to use Alpaca")
        return cls(key, secret, paper=paper, allow_live=allow_live, transport=transport)

    # ------------------------------------------------------------------ HTTP
    @property
    def base_url(self) -> str:
        return PAPER_URL if self.paper else LIVE_URL

    def _request(
        self,
        method: str,
        path: str,
        body: Any = None,
        params: Mapping[str, str] | None = None,
        what: str = "request",
        ok_missing: bool = False,
    ) -> Any:
        url = self.base_url + path
        if params:
            url += "?" + urllib.parse.urlencode(params)
        headers = {"APCA-API-KEY-ID": self.key_id, "APCA-API-SECRET-KEY": self.secret_key}
        status, payload = self.transport(method, url, headers, body)
        if ok_missing and status == 404:
            return None
        if status >= 400:
            raise AlpacaError(status, payload, what)
        return payload

    # ------------------------------------------------------------------ account
    def get_account(self) -> dict[str, Any]:
        acct = self._request("GET", "/v2/account", what="account")
        if acct.get("trading_blocked") or acct.get("account_blocked"):
            raise AlpacaError(403, {"message": "account is blocked from trading"}, "account")
        return dict(acct)

    def get_account_value(self) -> float:
        return float(self.get_account()["equity"])

    def get_all_positions(self) -> dict[str, float]:
        out: dict[str, float] = {}
        for p in self._request("GET", "/v2/positions", what="positions") or []:
            qty = float(p["qty"])
            if p.get("side") == "short" and qty > 0:
                qty = -qty
            out[from_alpaca_symbol(p["symbol"])] = qty
        return out

    def get_position(self, ticker: str) -> float:
        p = self._request(
            "GET",
            f"/v2/positions/{urllib.parse.quote(to_alpaca_symbol(ticker))}",
            what="position",
            ok_missing=True,
        )
        if p is None:
            return 0.0
        qty = float(p["qty"])
        return -qty if p.get("side") == "short" and qty > 0 else qty

    # ------------------------------------------------------------------ orders
    def submit_order(self, order: Order) -> Fill | None:
        """Send a market order; Alpaca fills asynchronously, so this returns None.

        The broker's response is appended to ``submitted``. A rejected duplicate
        client order id (a rerun of the same day) records the original order.
        """
        if order.order_type != "market":
            raise ValueError("only market orders are supported")
        qty = abs(order.quantity)
        if qty != int(qty):
            raise ValueError("Alpaca opening-auction orders must be whole shares")
        body = {
            "symbol": to_alpaca_symbol(order.ticker),
            "qty": str(int(qty)),
            "side": "buy" if order.quantity > 0 else "sell",
            "type": "market",
            "time_in_force": order.time_in_force,
        }
        if order.client_order_id:
            body["client_order_id"] = order.client_order_id
        url_path = "/v2/orders"
        status, payload = self.transport(
            "POST",
            self.base_url + url_path,
            {"APCA-API-KEY-ID": self.key_id, "APCA-API-SECRET-KEY": self.secret_key},
            body,
        )
        if status == 422 and order.client_order_id and _is_duplicate(payload):
            payload = self.get_order_by_client_id(order.client_order_id)
            payload = {**payload, "duplicate": True}
        elif status >= 400:
            raise AlpacaError(status, payload, f"order for {order.ticker}")
        self.submitted.append(payload)
        return None

    def get_order_by_client_id(self, client_order_id: str) -> dict[str, Any]:
        return dict(
            self._request(
                "GET",
                "/v2/orders:by_client_order_id",
                params={"client_order_id": client_order_id},
                what="order lookup",
            )
        )

    def get_order(self, order_id: str) -> dict[str, Any]:
        return dict(self._request("GET", f"/v2/orders/{order_id}", what="order"))

    def list_orders(self, status: str = "all", after: str | None = None) -> list[dict[str, Any]]:
        params = {"status": status, "limit": "500", "direction": "asc"}
        if after:
            params["after"] = after
        return list(self._request("GET", "/v2/orders", params=params, what="orders") or [])

    def fills(self, orders: list[dict[str, Any]]) -> list[Fill]:
        """Fills for (refreshed) order records that have filled, fully or partly."""
        out = []
        for o in orders:
            q = float(o.get("filled_qty") or 0)
            if q <= 0 or o.get("filled_avg_price") is None:
                continue
            sign = 1.0 if o["side"] == "buy" else -1.0
            ts = o.get("filled_at") or o.get("submitted_at")
            out.append(
                Fill(
                    ticker=from_alpaca_symbol(o["symbol"]),
                    quantity=sign * q,
                    fill_price=float(o["filled_avg_price"]),
                    timestamp=_parse_time(ts),
                )
            )
        return out

    # ------------------------------------------------------------------ calendar
    def get_clock(self) -> dict[str, Any]:
        return dict(self._request("GET", "/v2/clock", what="clock"))

    def trading_days(self, start: str, end: str) -> pd.DatetimeIndex:
        cal = self._request(
            "GET", "/v2/calendar", params={"start": start, "end": end}, what="calendar"
        )
        return pd.DatetimeIndex([pd.Timestamp(d["date"]) for d in cal or []])

    def equity_history(self, period: str = "1A") -> pd.Series:
        """Daily account equity (Alpaca's portfolio history)."""
        h = self._request(
            "GET",
            "/v2/account/portfolio/history",
            params={"period": period, "timeframe": "1D"},
            what="portfolio history",
        )
        idx = pd.to_datetime(h.get("timestamp", []), unit="s").normalize()
        return pd.Series(h.get("equity", []), index=idx, dtype=float).dropna()


def _is_duplicate(payload: Any) -> bool:
    msg = str(payload.get("message", "") if isinstance(payload, dict) else payload).lower()
    return "client_order_id" in msg and ("unique" in msg or "duplicate" in msg)


def _parse_time(ts: str | None) -> datetime:
    if not ts:
        return datetime.now(timezone.utc)
    return pd.Timestamp(ts).to_pydatetime()
