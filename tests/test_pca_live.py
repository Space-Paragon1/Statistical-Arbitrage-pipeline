"""One signal path: the live decision is the backtest's own step, state and all.

The parity test replays history one day at a time the way the live job runs:
it gives the live path only a short trailing history, and sends the state through
JSON between days. The weights must equal the backtest's exactly.
"""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sarb.strategy.pca_residual import (
    PCAState,
    pca_live_decision,
    pca_residual_signals,
    volume_multiplier,
)
from test_pca_residual import SMALL, factor_panel


def market():
    panel = factor_panel(n_stocks=40, n_days=360)
    rng = np.random.default_rng(11)
    vol = pd.DataFrame(
        rng.lognormal(14, 0.4, panel.shape), index=panel.index, columns=panel.columns
    )
    eligible = pd.DataFrame(True, index=panel.index, columns=panel.columns)
    eligible.iloc[230:260, :6] = False  # names leave and rejoin the universe
    eligible.iloc[280:, 30:33] = False
    panel = panel.copy()
    panel.iloc[300:310, 7] = np.nan  # a data gap closes a position
    return panel, eligible, vol


def round_trip(state: PCAState) -> PCAState:
    return PCAState.from_dict(json.loads(json.dumps(state.to_dict())))


@pytest.mark.parametrize(
    "cfg",
    [
        SMALL,
        replace(SMALL, hedge_mode="entry"),
        replace(SMALL, hedge_mode="entry", volume_adjusted=True),
    ],
    ids=["daily", "entry", "entry_volume"],
)
def test_live_replay_reproduces_the_backtest_exactly(cfg):
    panel, eligible, vol = market()
    start = panel.index[200]
    bt = pca_residual_signals(panel, eligible, cfg, start=start, volume=vol)
    history = cfg.corr_window + 15  # the live job sees only a short trailing window

    state = None
    traded = 0
    for t in bt.weights.index:
        upto = panel.index.get_loc(t) + 1
        rows = slice(max(0, upto - history), upto)
        if state is not None:
            state = round_trip(state)
        state, decision = pca_live_decision(
            panel.iloc[rows], eligible.iloc[rows], cfg, state, vol.iloc[rows]
        )
        assert decision.date == t
        live = decision.weights.reindex(panel.columns, fill_value=0.0).to_numpy()
        np.testing.assert_array_equal(live, bt.weights.loc[t].to_numpy())
        pos = decision.positions.reindex(panel.columns, fill_value=0.0).to_numpy()
        np.testing.assert_array_equal(pos, bt.positions.loc[t].to_numpy())
        assert decision.n_eligible == bt.n_eligible.loc[t]
        traded += int((bt.positions.loc[t] != 0).sum())
    assert traded > 100  # the replay actually holds positions


def test_a_backtest_can_resume_from_its_state():
    panel, eligible, _ = market()
    cfg = replace(SMALL, hedge_mode="entry")
    whole = pca_residual_signals(panel, eligible, cfg, start=panel.index[200])
    state = PCAState.flat(list(panel.columns))
    first = pca_residual_signals(
        panel, eligible, cfg, start=panel.index[200], end=panel.index[270], state=state
    )
    rest = pca_residual_signals(
        panel, eligible, cfg, start=panel.index[271], state=round_trip(state)
    )
    pd.testing.assert_frame_equal(pd.concat([first.weights, rest.weights]), whole.weights)
    with pytest.raises(ValueError, match=r"state\.tickers"):
        pca_residual_signals(panel, config=cfg, state=PCAState.flat(["X"]))


def test_state_serialises_sparsely_and_exactly():
    st = PCAState.flat(["A", "B", "C"])
    st.positions[:] = [1.0, 0.0, -1.0]
    st.legs[:] = [0.1 / 3, 0.0, -0.1 / 3]
    st.hedges[0, 1] = -0.0123456789012345678
    st.hedges[2, 0] = 1e-17
    d = st.to_dict()
    assert d["positions"] == {"A": 1.0, "C": -1.0}
    assert set(d["hedges"]) == {"A", "C"} and d["hedges"]["A"] == {"B": st.hedges[0, 1]}
    back = round_trip(st)
    for a, b in [
        (back.positions, st.positions),
        (back.legs, st.legs),
        (back.hedges, st.hedges),
    ]:
        np.testing.assert_array_equal(a, b)
    assert back.tickers == st.tickers


def test_reindex_keeps_names_adds_new_ones_flat_and_drops_the_rest():
    st = PCAState.flat(["A", "B", "C"])
    st.positions[:] = [1.0, -1.0, 1.0]
    st.legs[:] = [0.1, -0.1, 0.1]
    st.hedges[0, 1] = 0.5
    st.hedges[1, 2] = 0.25
    assert st.reindex(["A", "B", "C"]) is st
    new = st.reindex(["B", "D", "A"])
    assert new.tickers == ["B", "D", "A"]
    np.testing.assert_array_equal(new.positions, [-1.0, 0.0, 1.0])
    np.testing.assert_array_equal(new.legs, [-0.1, 0.0, 0.1])
    assert new.hedges[2, 0] == 0.5 and new.hedges.sum() == 0.5  # C's column is gone
    assert PCAState.flat(["A"]).reindex(["Z"]).positions.tolist() == [0.0]


def test_state_validation():
    with pytest.raises(ValueError, match="unique"):
        PCAState.flat(["A", "A"])
    with pytest.raises(ValueError, match="one entry per ticker"):
        PCAState(["A"], np.zeros(2), np.zeros(1), np.zeros((1, 1)))
    with pytest.raises(ValueError, match="hedges"):
        PCAState(["A"], np.zeros(1), np.zeros(1), np.zeros((2, 2)))


def test_live_decision_needs_a_full_window():
    panel, eligible, _ = market()
    with pytest.raises(ValueError, match="at least 120"):
        pca_live_decision(panel.iloc[:119], eligible.iloc[:119], SMALL)
    st, d = pca_live_decision(panel.iloc[:200], None, SMALL)
    assert d.n_eligible == 40 and d.n_factors == 3
    assert set(d.positions.unique()) <= {-1.0, 1.0}
    assert len(d.s_score) == 40 and st.tickers == list(panel.columns)


def test_volume_multiplier_does_not_depend_on_where_the_series_starts():
    rng = np.random.default_rng(5)
    v = pd.DataFrame(rng.lognormal(10, 1.0, (400, 5)))
    v.iloc[50:53, 1] = np.nan
    full = volume_multiplier(v, window=10)
    tail = volume_multiplier(v.iloc[137:], window=10)
    pd.testing.assert_frame_equal(full.iloc[146:], tail.iloc[9:], check_exact=True)
    pd.testing.assert_frame_equal(
        full, v.where(v > 0).rolling(10, min_periods=1).mean().div(v).clip(0.1, 10).fillna(1.0)
    )
