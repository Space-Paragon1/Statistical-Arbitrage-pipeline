"""The daily live job end to end, on synthetic data, with no network."""

from __future__ import annotations

import json
from dataclasses import replace
from datetime import datetime, timezone

import numpy as np
import pandas as pd
import pytest

from sarb.live.alpaca import AlpacaBroker, AlpacaError
from sarb.live.orders import RiskConfig
from sarb.live.pca_live import LiveJob, client_order_id, live_report, run_live
from sarb.live.state import StateStore
from sarb.research.pca_study import StudyData, assemble_data
from sarb.strategy.pca_residual import PCAConfig, pca_residual_signals
from test_alpaca import FakeAlpaca
from test_pca_study import synthetic_market

CFG = PCAConfig(
    corr_window=120,
    resid_window=40,
    n_factors=3,
    min_stocks=20,
    hedge_mode="entry",
    volume_adjusted=True,
    no_trade_band=0.5,
)
NOW = datetime(2025, 1, 1, tzinfo=timezone.utc)
RISK = RiskConfig(max_name_weight=0.2, max_order_notional=0.2, min_order_notional=50.0)


@pytest.fixture(scope="module")
def data() -> StudyData:
    panel, membership = synthetic_market(n_stocks=40, n_days=300)
    return assemble_data(panel, membership)


def upto(data: StudyData, day: pd.Timestamp) -> StudyData:
    """The data a run after the close of ``day`` would see."""
    p = data.panel
    sl = slice(None, day)
    panel = replace(
        p, close=p.close.loc[sl], open=p.open.loc[sl], dollar_volume=p.dollar_volume.loc[sl]
    )
    return replace(data, panel=panel, eligible=data.eligible.loc[sl])


def job(broker: str = "dry-run", **kw) -> LiveJob:
    return LiveJob(variant="test", broker=broker, capital=1e6, risk=RISK, pca_config=CFG, **kw)


def days(data: StudyData, first: int, n: int) -> pd.DatetimeIndex:
    return data.panel.close.index[first : first + n]


def test_dry_run_plans_records_and_is_idempotent(data, tmp_path):
    store = StateStore(tmp_path)
    d = data.panel.close.index[200]
    rec = run_live(job(), upto(data, d), store, now=NOW)
    assert rec["status"] == "planned" and rec["decision_date"] == f"{d:%Y-%m-%d}"
    assert rec["orders"] and all(o["reason"] == "open" for o in rec["orders"])
    assert all(c["passed"] for c in rec["risk"])
    assert store.last_decision_date(job().config_hash) == rec["decision_date"]
    on_disk = json.loads((tmp_path / "runs" / f"{rec['decision_date']}.json").read_text())
    assert on_disk["target_shares"] == rec["target_shares"]
    again = run_live(job(), upto(data, d), store, now=NOW)
    assert again == {
        "status": "skipped",
        "decision_date": rec["decision_date"],
        "reason": "already decided",
    }


def test_daily_runs_reproduce_the_backtest_and_net_against_the_book(data, tmp_path):
    store = StateStore(tmp_path)
    run_days = days(data, 200, 25)
    for d in run_days:
        run_live(job(), upto(data, d), store, now=NOW)
    vol = data.panel.share_volume()
    bt = pca_residual_signals(
        data.panel.returns(), data.eligible, CFG, start=run_days[0], end=run_days[-1], volume=vol
    )
    runs = store.runs()
    assert [r["decision_date"] for r in runs] == [f"{d:%Y-%m-%d}" for d in run_days]
    held = 0
    for prev, rec in zip([None, *runs[:-1]], runs):
        want = bt.weights.loc[rec["decision_date"]]
        got = pd.Series(rec["target_weights"]).reindex(want.index, fill_value=0.0)
        np.testing.assert_array_equal(got.to_numpy(), want.to_numpy())
        book = {} if prev is None else prev["target_shares"]
        assert rec["positions_before"] == {k: float(v) for k, v in book.items()}
        for t in rec["held_by_band"]:  # within the band: shares kept, including none
            assert rec["target_shares"].get(t, 0) == book.get(t, 0)
        held += len(rec["held_by_band"])
    assert held > 0


def test_missed_days_are_stepped_through_before_trading(data, tmp_path):
    store = StateStore(tmp_path)
    d0, *_, d3 = days(data, 210, 4)
    run_live(job(), upto(data, d0), store, now=NOW)
    rec = run_live(job(), upto(data, d3), store, now=NOW)
    assert len(rec["caught_up"]) == 2
    bt = pca_residual_signals(
        data.panel.returns(),
        data.eligible,
        CFG,
        start=d0,
        end=d3,
        volume=data.panel.share_volume(),
    )
    got = pd.Series(rec["target_weights"]).reindex(bt.weights.columns, fill_value=0.0)
    np.testing.assert_array_equal(got.to_numpy(), bt.weights.loc[d3].to_numpy())


def test_kill_switch_blocks_everything_and_the_day_can_be_rerun(data, tmp_path):
    store = StateStore(tmp_path)
    d = data.panel.close.index[220]
    rec = run_live(job(), upto(data, d), store, env={"SARB_KILL_SWITCH": "1"}, now=NOW)
    assert rec["status"] == "blocked" and rec["blocked_by"][0].startswith("kill switch")
    assert store.last_decision_date(job().config_hash) is None  # state not advanced
    rec = run_live(job(), upto(data, d), store, env={}, now=NOW)
    assert rec["status"] == "planned"
    assert [r["status"] for r in store.runs()] == ["planned"]  # the record was replaced


def test_sim_fills_at_the_next_open_and_tracks_the_backtest(data, tmp_path):
    store = StateStore(tmp_path)
    run_days = days(data, 200, 30)
    first = run_live(job("sim"), upto(data, run_days[0]), store, now=NOW)
    assert first["status"] == "submitted" and first["equity"] == 1e6
    assert {r["status"] for r in first["broker_responses"]} == {"queued"}
    second = run_live(job("sim"), upto(data, run_days[1]), store, now=NOW)
    assert len(second["settled"]) == len(first["orders"]) and all(
        s["filled"] for s in second["settled"]
    )
    opens = data.panel.open.loc[run_days[1]]
    acct = json.loads((tmp_path / "sim_account.json").read_text())
    fills = {f["ticker"]: f for f in acct["broker"]["fills"]}
    for o in first["orders"]:
        assert fills[o["ticker"]]["fill_price"] == opens[o["ticker"]]
    assert second["positions_before"] == {k: float(v) for k, v in first["target_shares"].items()}
    for d in run_days[2:]:
        run_live(job("sim"), upto(data, d), store, now=NOW)

    report = live_report(store, upto(data, run_days[-1]), cost_bps=5.0)
    s = report.summary
    assert s["runs"] == 30 and s["days compared"] == 29 and s["broker"] == "sim"
    # The sim follows the backtest closely; what is left is whole shares and
    # sizing at the close for a fill at the open. (A band applied differently
    # from the engine's showed up here as a correlation of 0.92.)
    assert s["tracking error (ann.)"] < 0.001
    assert s["correlation"] > 0.999
    assert "tracking error" in report.to_markdown()


def test_dry_run_report_has_a_prediction_but_no_realised_pnl(data, tmp_path):
    store = StateStore(tmp_path)
    with pytest.raises(ValueError, match="no completed runs"):
        live_report(store, data)
    for d in days(data, 230, 5):
        run_live(job(), upto(data, d), store, now=NOW)
    s = live_report(store, upto(data, data.panel.close.index[234])).summary
    assert s["days compared"] == 0 and np.isnan(s["realised return"])
    assert np.isfinite(s["predicted return"])
    assert "n/a" in live_report(store, upto(data, data.panel.close.index[234])).to_markdown()


def test_alpaca_orders_are_market_on_open_with_deterministic_ids(data, tmp_path):
    fake = FakeAlpaca()
    broker = AlpacaBroker("k", "s", transport=fake)
    d = data.panel.close.index[205]
    rec = run_live(job("alpaca"), upto(data, d), StateStore(tmp_path), broker=broker, now=NOW)
    assert rec["status"] == "submitted"
    # The fake account holds BRK-B, XOM and T, which this universe cannot price.
    assert rec["unmanaged_positions"] == {"BRK-B": 10.0, "XOM": -5.0, "T": -3.0}
    posts = [body for method, _, _, body in fake.calls if method == "POST"]
    assert len(posts) == len(rec["orders"]) > 0
    assert {b["time_in_force"] for b in posts} == {"opg"}
    assert [b["client_order_id"] for b in posts] == [o["client_order_id"] for o in rec["orders"]]
    assert posts[0]["client_order_id"] == client_order_id(d, posts[0]["symbol"], "open")
    assert len(rec["broker_responses"]) == len(posts)
    with pytest.raises(ValueError, match="needs a broker"):
        run_live(job("alpaca"), upto(data, d), StateStore(tmp_path / "x"), now=NOW)


def test_job_validation_and_ids():
    with pytest.raises(ValueError, match="variant"):
        LiveJob(variant="nope")
    with pytest.raises(ValueError, match="broker"):
        LiveJob(broker="ib")
    with pytest.raises(ValueError, match="capital"):
        LiveJob(capital=0)
    assert LiveJob().config.no_trade_band == 0.5  # the protocol's selection by default
    cid = client_order_id(pd.Timestamp("2025-01-02"), "BRK-B", "flip-close")
    assert cid == "sarb-20250102-BRK-B-flip-close"
    assert len(client_order_id(pd.Timestamp("2025-01-02"), "X" * 60, "open")) == 48


class PickyAlpaca(FakeAlpaca):
    """Refuses to short S03 (403) and has an outage on S08 when asked to."""

    def __init__(self, outage: bool = False) -> None:
        super().__init__()
        self.outage = outage

    def __call__(self, method, url, headers, body):
        if method == "POST" and body.get("symbol") == "S03":
            return 403, {"message": "asset S03 is not shortable"}
        if method == "POST" and self.outage and body.get("symbol") == "S08":
            return 503, {"message": "service unavailable"}
        return super().__call__(method, url, headers, body)


def test_a_refused_order_is_recorded_and_the_rest_are_sent(data, tmp_path):
    d = data.panel.close.index[205]
    broker = AlpacaBroker("k", "s", transport=PickyAlpaca())
    store = StateStore(tmp_path)
    rec = run_live(job("alpaca"), upto(data, d), store, broker=broker, now=NOW)
    tickers = [o["ticker"] for o in rec["orders"]]
    assert {"S03", "S08"} <= set(tickers)  # the scenarios need orders in both
    assert rec["status"] == "partial"
    assert [r["ticker"] for r in rec["rejected"]] == ["S03"]
    assert "not shortable" in rec["rejected"][0]["error"]
    assert len(rec["broker_responses"]) == len(rec["orders"]) - 1
    assert store.last_decision_date(job().config_hash) == rec["decision_date"]


def test_a_broker_outage_stops_the_run_without_saving(data, tmp_path):
    d = data.panel.close.index[205]
    broker = AlpacaBroker("k", "s", transport=PickyAlpaca(outage=True))
    store = StateStore(tmp_path)
    with pytest.raises(AlpacaError, match="503"):
        run_live(job("alpaca"), upto(data, d), store, broker=broker, now=NOW)
    assert store.last_decision_date(job().config_hash) is None and store.runs() == []
