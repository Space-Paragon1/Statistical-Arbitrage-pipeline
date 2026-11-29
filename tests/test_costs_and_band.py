"""Engine extensions: square-root impact, the no-trade band, and liquidation."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sarb.backtest.costs import ImpactModel, impact_model_from_prices
from sarb.backtest.engine import (
    EXECUTIONS,
    _simulate_close,
    _simulate_open,
    backtest_targets,
    backtest_weights,
)

COLS = ["ret_gross", "turnover", "costs", "ret_net", "gross_exposure", "net_exposure"]


def _market(n: int = 80, k: int = 4, seed: int = 9):
    rng = np.random.default_rng(seed)
    idx = pd.bdate_range("2021-01-01", periods=n)
    cols = list("ABCD")[:k]
    close = pd.DataFrame(
        100 * np.exp(np.cumsum(rng.normal(0, 0.01, (n, k)), axis=0)), index=idx, columns=cols
    )
    open_ = (close.shift(1) * (1 + rng.normal(0, 0.004, (n, k)))).fillna(close)
    # Slowly varying targets: small daily changes (inside a band) plus occasional jumps.
    steps = rng.normal(0, 0.002, (n, k)) + (rng.random((n, k)) < 0.05) * rng.normal(0, 0.2, (n, k))
    targets = pd.DataFrame(np.cumsum(steps, axis=0), index=idx, columns=cols)
    targets.iloc[30:35, 0] = 0.0  # a closed position
    return close, open_, targets


# --------------------------------------------------------------------------- sequential path
@pytest.mark.parametrize("execution", EXECUTIONS)
def test_sequential_path_reproduces_vectorised_engine(execution):
    """A band too small to hold anything, or liquidation with nothing to liquidate, routes
    through the path-dependent simulator; it must agree with the vectorised engine."""
    close, open_, targets = _market()
    base = backtest_targets(
        targets, close, open_, execution, cost_bps=3.0, short_borrow_cost_bps=50
    )
    for kwargs in ({"no_trade_band": 1e-300}, {"on_missing": "liquidate"}):
        seq = backtest_targets(
            targets, close, open_, execution, cost_bps=3.0, short_borrow_cost_bps=50, **kwargs
        )
        np.testing.assert_allclose(seq[COLS], base[COLS], rtol=0, atol=1e-14)


# --------------------------------------------------------------------------- no-trade band
@pytest.mark.parametrize("execution", EXECUTIONS)
def test_band_cuts_turnover(execution):
    close, open_, targets = _market()
    plain = backtest_targets(targets, close, open_, execution)
    banded = backtest_targets(targets, close, open_, execution, no_trade_band=0.01)
    assert banded["turnover"].sum() < plain["turnover"].sum()
    # Small rebalancing trades are skipped: far fewer days with any trade at all.
    assert (banded["turnover"] > 0).sum() < 0.6 * (plain["turnover"] > 0).sum()


def test_band_holds_small_trades_and_always_executes_exits():
    close, open_, targets = _market()
    held = targets.shift(1).fillna(0.0).to_numpy()
    R = close.pct_change().fillna(0.0).to_numpy()
    miss = np.zeros_like(held, dtype=bool)
    band = np.full(len(close), 0.01)
    r_on = (open_ / close.shift(1) - 1).fillna(0.0).to_numpy()
    r_id = (close / open_ - 1).fillna(0.0).to_numpy()
    for out in (
        _simulate_close(held, R, miss, band, False, True)[0],
        _simulate_open(held, r_on, r_id, miss, miss, band, False)[0],
    ):
        assert (out[31:36, 0] == 0.0).all()  # target zero -> flat, never held
        traded = out == held
        assert traded.mean() < 0.5  # most small daily changes are skipped
        jumps = np.abs(np.diff(held, axis=0, prepend=0.0)) > 0.05
        assert traded[jumps].all()  # large target changes always trade


def test_band_is_a_series_indexed_by_decision_date():
    close, open_, targets = _market()
    band = pd.Series(0.0, index=close.index)
    band.iloc[40:] = 0.05
    a = backtest_targets(targets, close, open_, "next_open", no_trade_band=band)
    b = backtest_targets(targets, close, open_, "next_open")
    np.testing.assert_allclose(a[COLS].iloc[:41], b[COLS].iloc[:41], atol=1e-14)
    assert a["turnover"].iloc[41:].sum() < b["turnover"].iloc[41:].sum()
    with pytest.raises(ValueError, match="non-negative"):
        backtest_targets(targets, close, open_, "next_open", no_trade_band=-1.0)


def test_band_decision_never_uses_the_fill_price():
    """Next-open fills: which names are held is decided at the previous close, so it
    cannot change when only the open price of the fill day changes."""
    close, open_, targets = _market()
    held = targets.shift(1).fillna(0.0).to_numpy()
    r_id = (close / open_ - 1).fillna(0.0).to_numpy()
    band = np.full(len(close), 0.01)
    for t0 in (20, 45, 60):
        patterns = []
        for shock in (0.0, 0.05, -0.05):
            o = open_.copy()
            o.iloc[t0] *= 1 + shock
            r_on = (o / close.shift(1) - 1).fillna(0.0).to_numpy()
            ri = (close / o - 1).fillna(0.0).to_numpy() if shock else r_id
            miss = np.zeros_like(held, dtype=bool)
            out, _, _ = _simulate_open(held, r_on, ri, miss, miss, band, False)
            patterns.append(out[t0] == held[t0])  # True where the target was traded to
        assert all((p == patterns[0]).all() for p in patterns)


def test_band_backtest_has_no_lookahead():
    close, open_, targets = _market()
    cut = 50
    bad_close, bad_open = close.copy(), open_.copy()
    bad_close.iloc[cut:] *= 3.0
    bad_open.iloc[cut:] *= 0.3
    for ex in EXECUTIONS:
        a = backtest_targets(targets, close, open_, ex, no_trade_band=0.01)
        b = backtest_targets(targets, bad_close, bad_open, ex, no_trade_band=0.01)
        np.testing.assert_array_equal(a[COLS].iloc[:cut].to_numpy(), b[COLS].iloc[:cut].to_numpy())


# --------------------------------------------------------------------------- liquidation
def test_liquidation_turns_a_holding_into_cash_at_its_last_price():
    idx = pd.bdate_range("2024-01-01", periods=5)
    w = pd.DataFrame({"A": [0.0, 0.5, 0.5, 0.5, 0.5], "B": [0.0, -0.5, -0.5, -0.5, -0.5]}, idx)
    r = pd.DataFrame(
        {"A": [0.0, 0.01, -0.2, np.nan, np.nan], "B": [0.0, 0.0, 0.01, 0.01, 0.0]}, idx
    )
    with pytest.raises(ValueError, match="Missing returns"):
        backtest_weights(w, r, cost_bps=10.0)
    bt = backtest_weights(w, r, cost_bps=10.0, on_missing="liquidate")
    # The final return (-20%, e.g. a delisting return) is earned; afterwards A is cash.
    assert bt["ret_gross"].iloc[2] == pytest.approx(0.5 * -0.2 - 0.5 * 0.01)
    assert bt["gross_exposure"].iloc[3] == pytest.approx(0.5)
    # Leaving A costs nothing; only B's drift rebalancing is charged.
    b_pre = -0.5 * 1.01 / (1 + 0.5 * -0.2 - 0.5 * 0.01)
    assert bt["turnover"].iloc[3] == pytest.approx(abs(-0.5 - b_pre))


def test_liquidation_with_next_open_fills():
    close, open_, targets = _market()
    close.iloc[50:, 1] = np.nan  # B stops trading after bar 49
    open_.iloc[50:, 1] = np.nan
    with pytest.raises(ValueError):
        backtest_targets(targets, close, open_, "next_open")
    bt = backtest_targets(targets, close, open_, "next_open", on_missing="liquidate")
    assert bt[COLS].notna().all().all()
    # From the first missing open, B is cash: the book is exactly the other names' targets.
    rest = [c for c in close.columns if c != "B"]
    ref = backtest_targets(targets[rest], close[rest], open_[rest], "next_open")
    np.testing.assert_allclose(bt["gross_exposure"].iloc[50:], ref["gross_exposure"].iloc[50:])
    np.testing.assert_allclose(bt["ret_gross"].iloc[51:], ref["ret_gross"].iloc[51:])


# --------------------------------------------------------------------------- impact
def _impact(close, capital=1e7, coef=1.0, adv=1e8):
    vol = close.pct_change().rolling(10, min_periods=2).std()
    return ImpactModel(
        capital, vol, pd.DataFrame(adv, index=close.index, columns=close.columns), coef
    )


def test_zero_impact_reproduces_linear_costs():
    close, open_, targets = _market()
    base = backtest_targets(targets, close, open_, "next_open", cost_bps=2.0)
    zero = backtest_targets(
        targets, close, open_, "next_open", cost_bps=2.0, impact=_impact(close, coef=0.0)
    )
    np.testing.assert_array_equal(base[COLS].to_numpy(), zero[COLS].to_numpy())


def test_impact_scales_with_size_to_the_power_one_and_a_half():
    close, _, _ = _market()
    model = _impact(close)
    traded = np.full(close.shape, 0.01)
    traded[0] = 0.0
    c1 = model.costs(traded, close.index, close.columns)
    c2 = model.costs(2 * traded, close.index, close.columns)
    ok = c1 > 0
    np.testing.assert_allclose(c2[ok] / c1[ok], 2**1.5)
    # Capital x4 doubles impact per dollar.
    c4 = _impact(close, capital=4e7).costs(traded, close.index, close.columns)
    np.testing.assert_allclose(c4[ok] / c1[ok], 2.0)
    # Hand check on one bar: cost = sum_i coef * sigma_i * w_i * sqrt(w_i * K / ADV)
    t = 30
    sig = model.vol.iloc[t - 1].to_numpy()
    expected = (sig * 0.01 * np.sqrt(0.01 * 1e7 / 1e8)).sum()
    assert c1[t] == pytest.approx(expected)


def test_impact_uses_estimates_from_before_the_trade():
    close, _, _ = _market()
    model = _impact(close)
    traded = np.full(close.shape, 0.01)
    bumped = ImpactModel(model.capital, model.vol.copy(), model.adv.copy(), model.coef)
    bumped.vol.iloc[30] *= 10  # information at close 30 ...
    a = model.costs(traded, close.index, close.columns)
    b = bumped.costs(traded, close.index, close.columns)
    assert a[30] == b[30]  # ... cannot affect a trade booked on bar 30
    assert b[31] > a[31]  # it is used for the trade after close 30


def test_impact_fills_missing_estimates_with_the_daily_median():
    close, _, _ = _market()
    model = _impact(close)
    model.vol.iloc[29, 0] = np.nan
    traded = np.zeros(close.shape)
    traded[30, 0] = 0.01
    cost = model.costs(traded, close.index, close.columns)[30]
    med = np.nanmedian(model.vol.iloc[29].to_numpy())
    assert cost == pytest.approx(med * 0.01 * np.sqrt(0.01 * 1e7 / 1e8))


def test_impact_model_from_prices_and_validation():
    close, _, _ = _market()
    dv = pd.DataFrame(5e7, index=close.index, columns=close.columns)
    m = impact_model_from_prices(close, dv, capital=1e6, window=10)
    assert m.adv.iloc[-1].eq(5e7).all() and (m.vol.iloc[-1] > 0).all()
    with pytest.raises(ValueError):
        ImpactModel(0.0, m.vol, m.adv)
    with pytest.raises(ValueError):
        ImpactModel(1.0, m.vol, m.adv, coef=-1.0)
    with pytest.raises(ValueError, match="on_missing"):
        backtest_weights(close * 0, close.pct_change(), on_missing="ignore")
