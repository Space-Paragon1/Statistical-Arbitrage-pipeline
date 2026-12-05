"""From target weights to broker orders, with pre-trade risk checks.

The live job decides target *weights* (fractions of equity), exactly as the
backtest does. This module turns them into whole-share orders against the
broker's current positions, and checks the plan before anything is sent:

* **Whole shares.** Market-on-open orders cannot be fractional, so targets are
  rounded to the nearest share.
* **Netting.** One order per ticker: the difference between target and current
  shares. A position that changes sign is split into a closing order and an
  opening order, because brokers treat "sell to close" and "sell short" as
  different instructions.
* **Minimum size.** A resize smaller than ``min_order_notional`` dollars is
  skipped (it costs more than it corrects); closing a position is never skipped.
* **Risk checks.** Gross exposure, the largest single-name weight, the largest
  order and the run's turnover are each compared with a limit, and a kill switch
  (an environment variable) blocks everything. If any check fails, no order is
  sent and the report says which one.
"""

from __future__ import annotations

import os
from collections.abc import Mapping
from dataclasses import dataclass

import numpy as np
import pandas as pd

KILL_SWITCH_ENV = "SARB_KILL_SWITCH"


@dataclass(frozen=True)
class RiskConfig:
    max_gross: float = 1.0  # sum |target weight|
    max_name_weight: float = 0.05  # largest |target weight|
    max_order_notional: float = 0.05  # largest order, as a fraction of equity
    max_turnover: float = 1.0  # sum of |order notional| / equity, per run
    min_order_notional: float = 50.0  # dollars; smaller resizes are skipped
    kill_switch_env: str = KILL_SWITCH_ENV


@dataclass(frozen=True)
class PlannedOrder:
    ticker: str
    quantity: int  # signed: positive buys, negative sells
    price: float  # reference price used for sizing (latest close)
    reason: str  # open, close, increase, reduce, flip-close, flip-open

    @property
    def notional(self) -> float:
        return abs(self.quantity) * self.price

    @property
    def side(self) -> str:
        return "buy" if self.quantity > 0 else "sell"


@dataclass(frozen=True)
class RiskCheck:
    name: str
    value: float
    limit: float
    passed: bool
    rule: str = "<="  # what "passed" means: value <rule> limit

    def __post_init__(self) -> None:  # plain Python types, so records serialise to JSON
        object.__setattr__(self, "value", float(self.value))
        object.__setattr__(self, "limit", float(self.limit))
        object.__setattr__(self, "passed", bool(self.passed))


@dataclass(frozen=True)
class RiskReport:
    checks: tuple[RiskCheck, ...]

    @property
    def passed(self) -> bool:
        return all(c.passed for c in self.checks)

    def failures(self) -> list[str]:
        return [
            f"{c.name}: {c.value:.4g} (required {c.rule} {c.limit:.4g})"
            for c in self.checks
            if not c.passed
        ]


def target_shares(weights: pd.Series, prices: pd.Series, equity: float) -> pd.Series:
    """Whole shares for each target weight (rounded to the nearest share)."""
    if equity <= 0:
        raise ValueError("equity must be positive")
    w = weights[weights != 0.0]
    px = prices.reindex(w.index)
    bad = px.isna() | (px <= 0)
    if bad.any():
        raise ValueError(f"No usable price for {sorted(w.index[bad])}")
    shares = np.rint(w * equity / px)
    return shares[shares != 0].astype(int)


def plan_orders(
    targets: pd.Series,
    positions: Mapping[str, float],
    prices: pd.Series,
    min_order_notional: float = 0.0,
) -> list[PlannedOrder]:
    """Orders that move ``positions`` (shares) to ``targets`` (shares).

    Reductions and closes come first (they free buying power), then openings.
    """
    tickers = sorted(set(targets.index) | {t for t, q in positions.items() if q != 0})
    out: list[PlannedOrder] = []
    for t in tickers:
        cur = round(float(positions.get(t, 0.0)))
        tgt = int(targets.get(t, 0))
        delta = tgt - cur
        if delta == 0:
            continue
        price = float(prices.get(t, np.nan))
        if not np.isfinite(price) or price <= 0:
            raise ValueError(f"No usable price for {t}")
        if cur * tgt < 0:
            out.append(PlannedOrder(t, -cur, price, "flip-close"))
            out.append(PlannedOrder(t, tgt, price, "flip-open"))
            continue
        if tgt != 0 and abs(delta) * price < min_order_notional:
            continue
        if cur == 0:
            reason = "open"
        elif tgt == 0:
            reason = "close"
        else:
            reason = "increase" if abs(tgt) > abs(cur) else "reduce"
        out.append(PlannedOrder(t, delta, price, reason))
    first = {"close": 0, "reduce": 0, "flip-close": 0}
    return sorted(out, key=lambda o: (first.get(o.reason, 1), o.ticker))


def check_risk(
    target_weights: pd.Series,
    orders: list[PlannedOrder],
    equity: float,
    risk: RiskConfig,
    env: Mapping[str, str] | None = None,
) -> RiskReport:
    """Every pre-trade check, each reported with its value and limit."""
    env = os.environ if env is None else env
    killed = env.get(risk.kill_switch_env, "").strip().lower() not in ("", "0", "false", "no")
    w = target_weights.abs()
    notionals = [o.notional for o in orders]
    eq = max(equity, 1e-12)
    checks = (
        RiskCheck("kill switch engaged", float(killed), 0.0, not killed, "=="),
        RiskCheck("equity", equity, 0.0, equity > 0, ">"),
        RiskCheck("gross exposure", float(w.sum()), risk.max_gross, w.sum() <= risk.max_gross),
        RiskCheck(
            "largest name weight",
            float(w.max()) if len(w) else 0.0,
            risk.max_name_weight,
            (float(w.max()) if len(w) else 0.0) <= risk.max_name_weight,
        ),
        RiskCheck(
            "largest order / equity",
            max(notionals, default=0.0) / eq,
            risk.max_order_notional,
            max(notionals, default=0.0) / eq <= risk.max_order_notional,
        ),
        RiskCheck(
            "turnover / equity",
            sum(notionals) / eq,
            risk.max_turnover,
            sum(notionals) / eq <= risk.max_turnover,
        ),
    )
    return RiskReport(checks)
