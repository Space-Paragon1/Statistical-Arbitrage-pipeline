from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sarb.live.broker import BaseBroker, Fill, Order


@dataclass
class PaperBroker(BaseBroker):
    """Paper trading broker that simulates fills with slippage and fees."""

    initial_capital: float = 100_000.0
    fee_bps: float = 1.0
    slippage_bps: float = 0.5

    _cash: float = field(init=False, default=0.0)
    _positions: dict[str, float] = field(init=False, default_factory=dict)
    _fills: list[Fill] = field(init=False, default_factory=list)
    _price_cache: dict[str, float] = field(init=False, default_factory=dict)

    def __post_init__(self) -> None:
        self._cash = self.initial_capital

    def set_current_prices(self, prices: dict[str, float]) -> None:
        self._price_cache = prices.copy()

    def submit_order(self, order: Order) -> Fill | None:
        mid = self._price_cache.get(order.ticker)
        if mid is None or mid <= 0:
            return None

        # Apply slippage
        slip = mid * (self.slippage_bps / 1e4)
        fill_price = mid + slip if order.quantity > 0 else mid - slip

        notional = abs(order.quantity * fill_price)
        commission = notional * (self.fee_bps / 1e4)

        # Update cash
        cost = order.quantity * fill_price + commission
        self._cash -= cost

        # Update position
        current = self._positions.get(order.ticker, 0.0)
        self._positions[order.ticker] = current + order.quantity

        # Clean zero positions
        if abs(self._positions[order.ticker]) < 1e-10:
            del self._positions[order.ticker]

        ts = order.timestamp or datetime.now()
        fill = Fill(
            ticker=order.ticker,
            quantity=order.quantity,
            fill_price=fill_price,
            timestamp=ts,
            commission=commission,
        )
        self._fills.append(fill)
        return fill

    def get_position(self, ticker: str) -> float:
        return self._positions.get(ticker, 0.0)

    def get_all_positions(self) -> dict[str, float]:
        return dict(self._positions)

    def get_account_value(self) -> float:
        pos_value = sum(
            qty * self._price_cache.get(tkr, 0.0) for tkr, qty in self._positions.items()
        )
        return self._cash + pos_value

    def get_fill_history(self) -> list[Fill]:
        return list(self._fills)

    # ------------------------------------------------------------ persistence
    def to_dict(self) -> dict[str, Any]:
        """JSON-ready snapshot: settings, cash, positions and fills (prices are not kept)."""
        return {
            "initial_capital": self.initial_capital,
            "fee_bps": self.fee_bps,
            "slippage_bps": self.slippage_bps,
            "cash": self._cash,
            "positions": dict(self._positions),
            "fills": [
                {
                    "ticker": f.ticker,
                    "quantity": f.quantity,
                    "fill_price": f.fill_price,
                    "timestamp": f.timestamp.isoformat(),
                    "commission": f.commission,
                }
                for f in self._fills
            ],
        }

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> PaperBroker:
        b = cls(data["initial_capital"], data["fee_bps"], data["slippage_bps"])
        b._cash = float(data["cash"])
        b._positions = {k: float(v) for k, v in data["positions"].items()}
        b._fills = [
            Fill(
                ticker=f["ticker"],
                quantity=float(f["quantity"]),
                fill_price=float(f["fill_price"]),
                timestamp=datetime.fromisoformat(f["timestamp"]),
                commission=float(f.get("commission", 0.0)),
            )
            for f in data.get("fills", [])
        ]
        return b
