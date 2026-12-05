"""The daily PCA paper-trading job.

One run, after the close of trading day ``t``:

1. **Load** the saved strategy state. If ``t`` was already decided, stop: a
   second run for the same day does nothing. If days were missed, step the
   strategy through them first (without trading), so the state stays exactly
   what the backtest would hold.
2. **Decide** with :func:`sarb.strategy.pca_residual.pca_live_decision`, the
   backtest's own step function.
3. **Plan** whole-share orders against the broker's positions, applying the
   variant's no-trade band the way the backtest engine does: a position whose
   target is within the band of its current weight keeps its shares.
4. **Check** the plan (:func:`sarb.live.orders.check_risk`). If any check fails,
   nothing is sent and the state is not advanced, so the day can be rerun once
   the problem is fixed.
5. **Send** market-on-open orders (or, in ``dry-run``, send nothing), write a
   run record, then save the state. An order the broker refuses (a stock that
   cannot be shorted, say) is recorded and the rest are sent; the run's status
   is then ``partial``.

Brokers:

* ``dry-run`` sends nothing. It nets against a virtual book (the previous run's
  target shares) at a fixed capital, so the plans are realistic.
* ``sim`` is the local paper broker. Orders fill at the next session's open,
  read from the data on the following run, and pay the backtest's cost per side.
  Its account is saved in the state directory.
* ``alpaca`` is Alpaca's paper account (see :mod:`sarb.live.alpaca`). Orders are
  ``opg`` (opening auction), each with a client order id that is deterministic
  for the date, ticker and purpose, so a rerun cannot double-trade.

A crash at any point is safe to rerun. The state is saved last, and a rerun
recomputes the same decision and re-sends the same orders, which the broker
rejects as duplicates (Alpaca) or ignores (sim).
"""

from __future__ import annotations

import json
from collections.abc import Mapping
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sarb.backtest.engine import backtest_targets
from sarb.live.alpaca import AlpacaError
from sarb.live.broker import BaseBroker, Order
from sarb.live.orders import PlannedOrder, RiskConfig, check_risk, plan_orders, target_shares
from sarb.live.paper_broker import PaperBroker
from sarb.live.state import StateStore, atomic_write_json
from sarb.research.pca_study import ALL_VARIANTS, StudyData
from sarb.research.registry import config_hash
from sarb.strategy.pca_residual import PCAConfig, PCAState, pca_live_decision

BROKERS = ("dry-run", "sim", "alpaca")
DONE = ("planned", "submitted", "partial")  # statuses of runs that advanced the state
DEFAULT_VARIANT = "var55_entry_volume_band05"  # the v0.4 protocol's selection
RECORD_VERSION = 1


def client_order_id(date: pd.Timestamp, ticker: str, reason: str) -> str:
    """Deterministic per date, ticker and purpose (a flip sends two orders)."""
    return f"sarb-{pd.Timestamp(date):%Y%m%d}-{ticker}-{reason}"[:48]


@dataclass(frozen=True)
class LiveJob:
    variant: str = DEFAULT_VARIANT
    broker: str = "dry-run"
    capital: float = 1_000_000.0  # dry-run sizing; the sim's starting cash
    cost_bps: float = 5.0  # sim fills pay this per side; the report predicts with it
    risk: RiskConfig = field(default_factory=RiskConfig)
    time_in_force: str = "opg"
    pca_config: PCAConfig | None = None  # overrides the variant's configuration

    def __post_init__(self) -> None:
        if self.pca_config is None and self.variant not in ALL_VARIANTS:
            raise ValueError(f"unknown variant {self.variant!r}")
        if self.broker not in BROKERS:
            raise ValueError(f"broker must be one of {BROKERS}")
        if self.capital <= 0:
            raise ValueError("capital must be positive")

    @property
    def config(self) -> PCAConfig:
        return self.pca_config or ALL_VARIANTS[self.variant]

    @property
    def config_hash(self) -> str:
        return config_hash(self.config)


# --------------------------------------------------------------------------- sim broker
@dataclass
class SimAccount:
    """The local paper broker plus the orders waiting for the next open."""

    broker: PaperBroker
    pending: dict[str, dict[str, Any]] = field(default_factory=dict)  # by client order id
    pending_date: str | None = None

    @classmethod
    def load(cls, path: Path, capital: float, cost_bps: float) -> SimAccount:
        if not path.exists():
            return cls(PaperBroker(capital, fee_bps=cost_bps, slippage_bps=0.0))
        d = json.loads(path.read_text(encoding="utf-8"))
        return cls(PaperBroker.from_dict(d["broker"]), d["pending"], d["pending_date"])

    def save(self, path: Path) -> None:
        atomic_write_json(
            path,
            {
                "broker": self.broker.to_dict(),
                "pending": self.pending,
                "pending_date": self.pending_date,
            },
        )

    def settle(self, open_: pd.DataFrame) -> list[dict[str, Any]]:
        """Fill pending orders at the first open after their decision date, if known."""
        if not self.pending or self.pending_date is None:
            return []
        later = open_.index[open_.index > pd.Timestamp(self.pending_date)]
        if len(later) == 0:
            return []
        day = later[0]
        prices = open_.loc[day]
        self.broker.set_current_prices(
            {t: float(p) for t, p in prices.items() if np.isfinite(p) and p > 0}
        )
        out = []
        for cid, o in self.pending.items():
            fill = self.broker.submit_order(
                Order(o["ticker"], float(o["quantity"]), timestamp=day.to_pydatetime())
            )
            out.append(
                {
                    "client_order_id": cid,
                    "date": f"{day:%Y-%m-%d}",
                    "filled": fill is not None,
                    "price": None if fill is None else fill.fill_price,
                }
            )
        self.pending, self.pending_date = {}, None
        return out

    def queue(self, date: pd.Timestamp, orders: list[Order]) -> list[dict[str, Any]]:
        self.pending_date = f"{date:%Y-%m-%d}"
        for o in orders:
            assert o.client_order_id is not None
            self.pending.setdefault(o.client_order_id, {"ticker": o.ticker, "quantity": o.quantity})
        return [{"client_order_id": o.client_order_id, "status": "queued"} for o in orders]


# --------------------------------------------------------------------------- the run
def _json_series(s: pd.Series) -> dict[str, float]:
    return {str(k): float(v) for k, v in s.items()}


def _virtual_book(store: StateStore) -> dict[str, float]:
    for rec in reversed(store.runs()):
        if rec.get("status") in DONE:
            return {k: float(v) for k, v in rec.get("target_shares", {}).items()}
    return {}


def run_live(
    job: LiveJob,
    data: StudyData,
    store: StateStore,
    broker: BaseBroker | None = None,
    env: Mapping[str, str] | None = None,
    now: datetime | None = None,
) -> dict[str, Any]:
    """One run of the job on ``data`` (history up to the decision close).

    ``broker`` is required for ``job.broker == "alpaca"`` and ignored otherwise.
    Returns the run record (also written to the store unless the day was
    already decided).
    """
    cfg = job.config
    chash = job.config_hash
    saved = store.load(chash)
    last = saved.get("last_decision_date") if saved else None
    returns = data.panel.returns()
    dates = returns.index
    latest = pd.Timestamp(dates[-1])
    if last is not None and pd.Timestamp(last) >= latest:
        return {"status": "skipped", "decision_date": last, "reason": "already decided"}

    # Decide, stepping through any missed days without trading them.
    state = PCAState.from_dict(saved["strategy"]["pca"]) if saved else None
    todo = [latest] if last is None else list(dates[dates > pd.Timestamp(last)])
    volume = data.panel.share_volume() if cfg.volume_adjusted else None
    decision = None
    for d in todo:
        upto = int(dates.searchsorted(d)) + 1
        state, decision = pca_live_decision(
            returns.iloc[:upto],
            data.eligible.iloc[:upto],
            cfg,
            state,
            None if volume is None else volume.iloc[:upto],
        )
    assert decision is not None and state is not None

    # Account.
    prices = data.panel.close.ffill().iloc[-1]
    sim_path = Path(store.root) / "sim_account.json"
    sim: SimAccount | None = None
    settled: list[dict[str, Any]] = []
    if job.broker == "dry-run":
        positions = _virtual_book(store)
        equity = job.capital
    elif job.broker == "sim":
        sim = SimAccount.load(sim_path, job.capital, job.cost_bps)
        settled = sim.settle(data.panel.open)
        sim.broker.set_current_prices(
            {t: float(p) for t, p in prices.items() if np.isfinite(p) and p > 0}
        )
        positions = sim.broker.get_all_positions()
        equity = sim.broker.get_account_value()
    else:
        if broker is None:
            raise ValueError("the alpaca job needs a broker")
        positions = broker.get_all_positions()
        equity = broker.get_account_value()
    # A position the data cannot price (not in the universe) is left alone and reported.
    priced = prices[np.isfinite(prices) & (prices > 0)]
    unmanaged = {t: q for t, q in positions.items() if q != 0 and t not in priced.index}
    positions = {t: q for t, q in positions.items() if q != 0 and t in priced.index}

    # Plan: whole shares, the no-trade band, netting.
    targets = decision.weights
    raw = target_shares(targets, prices, equity) if equity > 0 else pd.Series(dtype=int)
    plan = {str(k): int(v) for k, v in raw.items()}
    band = cfg.no_trade_band * cfg.leverage / decision.n_eligible if decision.n_eligible else 0.0
    held: list[str] = []
    if band > 0 and equity > 0:
        # As in the engine: a non-zero target within the band of the current
        # weight keeps the current shares, including none (small new legs are
        # not opened). Closing (a zero target) is always executed.
        for t, w in targets.items():
            cur = float(positions.get(str(t), 0.0))
            if abs(w - cur * prices[t] / equity) <= band:
                plan[str(t)] = round(cur)
                held.append(str(t))
    shares = pd.Series({k: v for k, v in plan.items() if v != 0}, dtype=int)
    orders = plan_orders(shares, positions, prices, job.risk.min_order_notional)
    held_w = shares * prices.reindex(shares.index) / equity if equity > 0 else shares * 0.0
    risk = check_risk(held_w, orders, equity, job.risk, env)

    record: dict[str, Any] = {
        "record_version": RECORD_VERSION,
        "decision_date": f"{latest:%Y-%m-%d}",
        "run_at": (now or datetime.now(timezone.utc)).isoformat(timespec="seconds"),
        "variant": job.variant,
        "config_hash": chash,
        "broker": job.broker,
        "caught_up": [f"{d:%Y-%m-%d}" for d in todo[:-1]],
        "n_eligible": decision.n_eligible,
        "n_factors": decision.n_factors,
        "n_long": int((decision.positions > 0).sum()),
        "n_short": int((decision.positions < 0).sum()),
        "equity": float(equity),
        "no_trade_band": band,
        "held_by_band": sorted(held),
        "target_weights": _json_series(targets),
        "target_shares": {str(k): int(v) for k, v in shares.items()},
        "positions_before": {k: float(v) for k, v in positions.items()},
        "unmanaged_positions": unmanaged,
        "risk": [asdict(c) for c in risk.checks],
        "orders": [
            {**asdict(o), "client_order_id": client_order_id(latest, o.ticker, o.reason)}
            for o in orders
        ],
        "settled": settled,
        "broker_responses": [],
    }
    if not risk.passed:
        record["status"] = "blocked"
        record["blocked_by"] = risk.failures()
        if sim is not None:  # yesterday's orders filled regardless
            sim.save(sim_path)
        store.write_run(record["decision_date"], record)
        return record

    sent = [_to_order(o, latest, job.time_in_force) for o in orders]
    if job.broker == "dry-run":
        record["status"] = "planned"
    elif sim is not None:
        record["broker_responses"] = sim.queue(latest, sent)
        sim.save(sim_path)
        record["status"] = "submitted"
    else:
        assert broker is not None
        rejected = []
        for o in sent:
            try:
                broker.submit_order(o)
            except AlpacaError as err:
                if err.status >= 500:  # transient: stop; a rerun re-sends safely
                    raise
                # The broker refused this order (not shortable, buying power, ...):
                # record it and send the rest. Tomorrow's run nets against what filled.
                rejected.append(
                    {"ticker": o.ticker, "client_order_id": o.client_order_id, "error": str(err)}
                )
        record["broker_responses"] = list(getattr(broker, "submitted", []))
        record["rejected"] = rejected
        record["status"] = "partial" if rejected else "submitted"
    store.write_run(record["decision_date"], record)
    store.save(chash, record["decision_date"], {"variant": job.variant, "pca": state.to_dict()})
    return record


def _to_order(o: PlannedOrder, date: pd.Timestamp, tif: str) -> Order:
    return Order(
        ticker=o.ticker,
        quantity=float(o.quantity),
        time_in_force=tif,
        client_order_id=client_order_id(date, o.ticker, o.reason),
    )


# --------------------------------------------------------------------------- monitoring
@dataclass(frozen=True)
class LiveReport:
    daily: pd.DataFrame  # realised and predicted net returns per day
    summary: dict[str, float | int | str]

    def to_markdown(self) -> str:
        rows = "\n".join(f"| {k} | {_fmt(v)} |" for k, v in self.summary.items())
        return "| | |\n|---|---:|\n" + rows + "\n"


def _fmt(v: float | int | str) -> str:
    if isinstance(v, float):
        return f"{v:.4f}" if np.isfinite(v) else "n/a"
    return str(v)


def live_report(store: StateStore, data: StudyData, cost_bps: float = 5.0) -> LiveReport:
    """Realised paper P&L against what the backtest engine predicts for the same
    targets on the same days, and the tracking error between them.

    The prediction runs the recorded target weights through the engine with
    next-open fills, the variant's no-trade band and ``cost_bps`` per side; the
    realised return is the change in account equity between decision closes.
    The difference measures everything the backtest leaves out: whole shares,
    skipped small orders, real fills and real costs.
    """
    all_runs = store.runs()
    runs = [r for r in all_runs if r.get("status") in DONE]
    if not runs:
        raise ValueError(f"no completed runs in {store.root}")
    dates = pd.DatetimeIndex([pd.Timestamp(r["decision_date"]) for r in runs])
    close = data.panel.close.loc[dates[0] :]
    targets = (
        pd.DataFrame([r["target_weights"] for r in runs], index=dates)
        .reindex(columns=close.columns)
        .fillna(0.0)
        .reindex(close.index)
        .ffill()
        .fillna(0.0)
    )
    band = pd.Series([r.get("no_trade_band", 0.0) for r in runs], index=dates)
    band = band.reindex(close.index).ffill().fillna(0.0)
    bt = backtest_targets(
        targets,
        close,
        data.panel.open.loc[close.index],
        "next_open",
        cost_bps,
        no_trade_band=band,
    ).iloc[1:]
    # Compound the prediction between recorded decisions, so a missed day spans
    # the same interval in both columns.
    curve = pd.concat([pd.Series([1.0], index=dates[:1]), (1 + bt["ret_net"]).cumprod()])
    predicted = curve.reindex(dates).pct_change().iloc[1:]
    equity = pd.Series([r["equity"] for r in runs], index=dates)
    dry = all(r.get("broker") == "dry-run" for r in runs)
    daily = pd.DataFrame({"predicted": predicted})
    daily["realised"] = np.nan if dry else equity.pct_change().iloc[1:]
    both = daily.dropna()
    diff = both["realised"] - both["predicted"]
    summary: dict[str, float | int | str] = {
        "broker": str(runs[-1].get("broker")),
        "first decision": f"{dates[0]:%Y-%m-%d}",
        "last decision": f"{dates[-1]:%Y-%m-%d}",
        "runs": len(runs),
        "blocked runs": sum(1 for r in all_runs if r.get("status") == "blocked"),
        "days compared": len(both),
        "predicted return": float((1 + daily["predicted"]).prod() - 1),
        "realised return": float((1 + both["realised"]).prod() - 1) if len(both) else np.nan,
        "tracking error (ann.)": (
            float(diff.std(ddof=1) * np.sqrt(252)) if len(both) > 1 else np.nan
        ),
        "correlation": float(both.corr().iloc[0, 1]) if len(both) > 2 else np.nan,
        "last equity": float(equity.iloc[-1]),
    }
    return LiveReport(daily, summary)
