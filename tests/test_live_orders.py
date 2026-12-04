"""Order planning, pre-trade risk checks and the live state store."""

from __future__ import annotations

import json

import pandas as pd
import pytest

from sarb.live.orders import RiskConfig, check_risk, plan_orders, target_shares
from sarb.live.state import SCHEMA_VERSION, StateError, StateStore, atomic_write_json


def test_target_shares_round_to_whole_shares():
    w = pd.Series({"A": 0.10, "B": -0.05, "C": 0.0, "D": 0.00001})
    px = pd.Series({"A": 33.0, "B": 40.0, "C": 10.0, "D": 500.0})
    sh = target_shares(w, px, equity=10_000)
    assert sh.to_dict() == {"A": 30, "B": -12}  # 30.3 -> 30, -12.5 -> -12 (to even), D -> 0
    with pytest.raises(ValueError, match="price"):
        target_shares(pd.Series({"X": 0.1}), pd.Series({"X": float("nan")}), 1e4)
    with pytest.raises(ValueError, match="equity"):
        target_shares(w, px, 0.0)


def test_plan_nets_against_positions_and_splits_flips():
    targets = pd.Series({"A": 10, "B": -5, "C": 3, "E": 100})
    positions = {"A": 4.0, "B": 7.0, "D": -2.0, "E": 99.0}
    px = pd.Series({"A": 10.0, "B": 20.0, "C": 30.0, "D": 40.0, "E": 1.0})
    orders = plan_orders(targets, positions, px, min_order_notional=5.0)
    got = [(o.ticker, o.quantity, o.reason) for o in orders]
    # Closes/reductions first, then openings; E's $1 resize is below the minimum.
    assert got == [
        ("B", -7, "flip-close"),
        ("D", 2, "close"),
        ("A", 6, "increase"),
        ("B", -5, "flip-open"),
        ("C", 3, "open"),
    ]
    assert orders[0].side == "sell" and orders[2].notional == 60.0


def test_closing_is_never_skipped_for_size():
    orders = plan_orders(pd.Series(dtype=int), {"A": 1.0}, pd.Series({"A": 1.0}), 1e6)
    assert [(o.ticker, o.quantity, o.reason) for o in orders] == [("A", -1, "close")]
    with pytest.raises(ValueError, match="price"):
        plan_orders(pd.Series({"Z": 1}), {}, pd.Series(dtype=float))


def test_risk_checks_pass_and_fail_with_reasons():
    w = pd.Series({"A": 0.04, "B": -0.03})
    orders = plan_orders(pd.Series({"A": 40, "B": -30}), {}, pd.Series({"A": 10.0, "B": 10.0}))
    ok = check_risk(w, orders, 10_000, RiskConfig(), env={})
    assert ok.passed and ok.failures() == []
    tight = RiskConfig(max_gross=0.05, max_name_weight=0.03, max_order_notional=0.01)
    bad = check_risk(w, orders, 10_000, tight, env={})
    assert not bad.passed
    names = " ".join(bad.failures())
    assert "gross exposure" in names and "largest name weight" in names
    assert "largest order" in names and "turnover" not in names


@pytest.mark.parametrize("value,blocked", [("1", True), ("yes", True), ("0", False), ("", False)])
def test_kill_switch(value, blocked):
    w = pd.Series({"A": 0.01})
    report = check_risk(w, [], 1e4, RiskConfig(), env={"SARB_KILL_SWITCH": value})
    assert report.passed is not blocked
    if blocked:
        assert report.failures()[0].startswith("kill switch")


def test_state_store_round_trip_and_guards(tmp_path):
    store = StateStore(tmp_path / "s")
    assert store.load("h1") is None and store.last_decision_date("h1") is None
    store.save("h1", "2025-01-02", {"positions": {"A": 1.0}})
    payload = store.load("h1")
    assert payload is not None and payload["schema_version"] == SCHEMA_VERSION
    assert payload["strategy"] == {"positions": {"A": 1.0}}
    assert store.last_decision_date("h1") == "2025-01-02"
    with pytest.raises(StateError, match="configuration"):
        store.load("other")
    raw = json.loads(store.state_path.read_text())
    raw["schema_version"] = 99
    store.state_path.write_text(json.dumps(raw))
    with pytest.raises(StateError, match="schema"):
        store.load("h1")


def test_run_records_and_atomic_writes(tmp_path):
    store = StateStore(tmp_path)
    store.write_run("2025-01-03", {"n": 2})
    store.write_run("2025-01-02", {"n": 1})
    assert [r["n"] for r in store.runs()] == [1, 2]
    target = tmp_path / "x.json"
    atomic_write_json(target, {"a": 1})

    class Boom:  # not JSON-serialisable: the write fails and the old file survives
        pass

    with pytest.raises(TypeError):
        atomic_write_json(target, {"a": Boom()})
    assert json.loads(target.read_text()) == {"a": 1}
    assert [p.name for p in tmp_path.iterdir() if p.name.startswith(".")] == []
