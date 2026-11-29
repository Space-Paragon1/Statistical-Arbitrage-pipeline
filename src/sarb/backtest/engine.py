"""Vectorised, weight-based backtest engine.

Timing convention (daily bars, close-to-close)
----------------------------------------------
``weights.loc[t]`` is the portfolio *held over* bar ``t`` (from close ``t-1`` to
close ``t``) and must be decided with information available at close ``t-1``.
Trades that establish ``weights.loc[t]`` execute at close ``t-1``; their cost is
booked on bar ``t``.

Turnover is drift-adjusted: before rebalancing, yesterday's weights have drifted
with yesterday's returns, so holding a constant number of shares costs nothing
and only genuine trades are charged.

Beyond a flat cost per unit traded, the engine supports square-root market
impact (:mod:`sarb.backtest.costs`), a no-trade band that skips small
rebalancing trades, and liquidation of holdings whose prices stop.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

from sarb.backtest.costs import ImpactModel

TRADING_DAYS = 252


MISSING_POLICIES = ("raise", "liquidate")
Band = float | pd.Series


def backtest_weights(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cost_bps: float = 0.0,
    short_borrow_cost_bps: float = 0.0,
    ann_factor: int = TRADING_DAYS,
    *,
    impact: ImpactModel | None = None,
    no_trade_band: Band = 0.0,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Simulate a portfolio of asset weights (fractions of current equity).

    Parameters
    ----------
    weights:
        Target weights held over each bar, columns = assets. Already lagged.
    returns:
        Simple close-to-close asset returns, same index/columns as ``weights``.
    cost_bps:
        All-in one-way trading cost (fees + slippage) per unit of traded notional.
    short_borrow_cost_bps:
        Annualised borrow fee charged daily on short notional.
    impact:
        Optional square-root market impact on top of ``cost_bps``.
    no_trade_band:
        Weight distance (scalar, or a series aligned with ``weights``) within
        which a non-zero target is not traded: the asset's shares are held, so
        its weight drifts. Zero targets are always executed. The hold decision
        compares the target with the book at the time the trade is decided.
    on_missing:
        ``"raise"`` (default) if a position is held while its return is missing;
        ``"liquidate"`` turns such a holding into cash at its last price, free of
        cost (prices that stop, as with a delisting whose final return is
        already in the data).

    Returns a frame with ``ret_gross, turnover, costs, ret_net, equity,
    gross_exposure, net_exposure``. Uninvested capital earns zero.
    """
    return _close_to_close(
        weights,
        returns,
        cost_bps,
        short_borrow_cost_bps,
        ann_factor,
        impact,
        no_trade_band,
        on_missing,
        decision_drifted=True,
    )


def _band_array(band: Band, index: pd.Index) -> np.ndarray | None:
    if isinstance(band, pd.Series):
        b = band.reindex(index).fillna(0.0).to_numpy(dtype=float)
    else:
        b = np.full(len(index), float(band))
    if (b < 0).any():
        raise ValueError("no_trade_band must be non-negative")
    return b if (b > 0).any() else None


def _check_policy(on_missing: str) -> None:
    if on_missing not in MISSING_POLICIES:
        raise ValueError(f"on_missing must be one of {MISSING_POLICIES}")


def _close_to_close(
    weights: pd.DataFrame,
    returns: pd.DataFrame,
    cost_bps: float,
    short_borrow_cost_bps: float,
    ann_factor: int,
    impact: ImpactModel | None,
    no_trade_band: Band,
    on_missing: str,
    decision_drifted: bool,
) -> pd.DataFrame:
    _check_policy(on_missing)
    w = weights.fillna(0.0)
    r = returns.reindex(index=w.index, columns=w.columns)
    missing = r.isna().to_numpy()
    W = w.to_numpy(dtype=float)
    if on_missing == "raise" and (missing & (W != 0.0)).any():
        bad = w.columns[(missing & (W != 0.0)).any(axis=0)].tolist()
        raise ValueError(f"Missing returns while holding a position in {bad}.")
    R = r.fillna(0.0).to_numpy(dtype=float)
    band = _band_array(no_trade_band, w.index)

    if band is None and on_missing == "raise":
        port_gross = (W * R).sum(axis=1)
        # Weights after bar t's returns, before rebalancing into bar t+1.
        drifted = W * (1.0 + R) / (1.0 + port_gross)[:, None]
        prev = np.vstack([np.zeros((1, W.shape[1])), drifted[:-1]])
        traded = np.abs(W - prev)
    else:
        W, port_gross, traded = _simulate_close(
            W, R, missing, band, on_missing == "liquidate", decision_drifted
        )
    return _assemble(
        w.index,
        w.columns,
        W,
        port_gross,
        traded,
        cost_bps,
        short_borrow_cost_bps,
        ann_factor,
        impact,
    )


def _simulate_close(
    W: np.ndarray,
    R: np.ndarray,
    missing: np.ndarray,
    band: np.ndarray | None,
    liquidate: bool,
    decision_drifted: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Path-dependent close-to-close simulation (no-trade band, liquidation).

    ``decision_drifted``: the hold decision compares the target with the book as
    drifted to the trade (the decision is made at the trade's own close); if
    False, with the book one bar earlier (decided a bar before the fill).
    """
    T, N = W.shape
    out = np.zeros_like(W)
    traded = np.zeros_like(W)
    gross = np.zeros(T)
    prev = np.zeros(N)  # book held over the previous bar
    prev_r = np.zeros(N)
    for t in range(T):
        pre = prev * (1.0 + prev_r) / (1.0 + prev @ prev_r)  # book just before trading
        target = W[t]
        w = target.copy()
        if band is not None and band[t] > 0:
            decided_on = pre if decision_drifted else prev
            hold = (target != 0.0) & (np.abs(target - decided_on) <= band[t])
            w[hold] = pre[hold]
        if liquidate:
            gone = missing[t] & ((w != 0.0) | (pre != 0.0))
            w[gone] = 0.0
            pre[gone] = 0.0
        out[t] = w
        traded[t] = np.abs(w - pre)
        gross[t] = w @ R[t]
        prev, prev_r = w, R[t]
    return out, gross, traded


def _assemble(
    index: pd.Index,
    columns: pd.Index,
    W: np.ndarray,
    ret_gross: np.ndarray,
    traded: np.ndarray,
    cost_bps: float,
    short_borrow_cost_bps: float,
    ann_factor: int,
    impact: ImpactModel | None,
) -> pd.DataFrame:
    turnover = traded.sum(axis=1)
    costs = turnover * cost_bps / 1e4
    if impact is not None:
        costs = costs + impact.costs(traded, index, columns)
    if short_borrow_cost_bps:
        short_notional = np.clip(-W, 0.0, None).sum(axis=1)
        costs = costs + short_notional * short_borrow_cost_bps / 1e4 / ann_factor
    out = pd.DataFrame(
        {
            "ret_gross": ret_gross,
            "turnover": turnover,
            "costs": costs,
            "ret_net": ret_gross - costs,
            "gross_exposure": np.abs(W).sum(axis=1),
            "net_exposure": W.sum(axis=1),
        },
        index=index,
    )
    out["equity"] = (1.0 + out["ret_net"]).cumprod()
    return out


EXECUTIONS = ("close", "next_open", "next_close")


def backtest_targets(
    targets: pd.DataFrame,
    close: pd.DataFrame,
    open_: pd.DataFrame | None = None,
    execution: str = "next_open",
    cost_bps: float = 0.0,
    short_borrow_cost_bps: float = 0.0,
    ann_factor: int = TRADING_DAYS,
    *,
    impact: ImpactModel | None = None,
    no_trade_band: Band = 0.0,
    on_missing: str = "raise",
) -> pd.DataFrame:
    """Backtest target weights decided at close ``t`` under an execution assumption.

    ``execution``:

    * ``"close"``: fill at the same close the signal was computed on. This is
      the usual academic convention (and Avellaneda & Lee's); it assumes you can
      compute the signal and trade in the closing auction at that price.
    * ``"next_open"``: fill at the next morning's open. The old book earns the
      overnight return, the new book the intraday return.
    * ``"next_close"``: fill a full day late, at the next close.

    ``close``/``open_`` must be on the same adjustment basis (see
    :class:`sarb.data.ingest.PricePanel`). ``impact``, ``no_trade_band`` and
    ``on_missing`` are as in :func:`backtest_weights`; a band series is indexed
    by decision date, like ``targets``. For the band, the hold decision is made
    at the decision close against the book at that close, so it never uses the
    fill price. Output columns match :func:`backtest_weights`; costs are booked
    on the bar the trade happens.
    """
    if execution not in EXECUTIONS:
        raise ValueError(f"execution must be one of {EXECUTIONS}")
    _check_policy(on_missing)
    tw = targets.reindex(columns=close.columns).reindex(close.index).fillna(0.0)
    rets = close.pct_change(fill_method=None)
    lag = 2 if execution == "next_close" else 1
    band: Band = (
        no_trade_band.reindex(close.index).fillna(0.0).shift(lag).fillna(0.0)
        if isinstance(no_trade_band, pd.Series)
        else no_trade_band
    )
    if execution in ("close", "next_close"):
        return _close_to_close(
            tw.shift(lag),
            rets,
            cost_bps,
            short_borrow_cost_bps,
            ann_factor,
            impact,
            band,
            on_missing,
            decision_drifted=execution == "close",
        )
    if open_ is None:
        raise ValueError("execution='next_open' needs open prices")

    o = open_.reindex(index=close.index, columns=close.columns)
    r_on = o / close.shift(1) - 1.0  # close t-1 -> open t
    r_id = close / o - 1.0  # open t -> close t
    held = tw.shift(1).fillna(0.0)  # book from open t to open t+1
    if on_missing == "raise":
        bad = (r_on.isna() | r_id.isna()) & ((held != 0.0) | (held.shift(1).fillna(0.0) != 0.0))
        bad.iloc[0] = False
        if bad.to_numpy().any():
            raise ValueError(f"Missing open/close while holding {bad.columns[bad.any()].tolist()}")
    H = held.to_numpy(dtype=float)
    RO = r_on.fillna(0.0).to_numpy(dtype=float)
    RI = r_id.fillna(0.0).to_numpy(dtype=float)
    band_arr = _band_array(band, close.index)

    if band_arr is None and on_missing == "raise":
        g_id = (H * RI).sum(axis=1)
        at_close = H * (1.0 + RI) / (1.0 + g_id)[:, None]  # book at close t, before the night
        book_night = np.vstack([np.zeros((1, H.shape[1])), at_close[:-1]])  # held into bar t
        g_on = (book_night * RO).sum(axis=1)
        pre_trade = book_night * (1.0 + RO) / (1.0 + g_on)[:, None]  # at open t, before trading
        traded = np.abs(H - pre_trade)
        ret_gross = (1.0 + g_on) * (1.0 + g_id) - 1.0
    else:
        H, ret_gross, traded = _simulate_open(
            H,
            RO,
            RI,
            r_on.isna().to_numpy(),
            r_id.isna().to_numpy(),
            band_arr,
            on_missing == "liquidate",
        )
    return _assemble(
        close.index,
        close.columns,
        H,
        ret_gross,
        traded,
        cost_bps,
        short_borrow_cost_bps,
        ann_factor,
        impact,
    )


def _simulate_open(
    H: np.ndarray,
    RO: np.ndarray,
    RI: np.ndarray,
    miss_on: np.ndarray,
    miss_id: np.ndarray,
    band: np.ndarray | None,
    liquidate: bool,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Path-dependent next-open simulation (no-trade band, liquidation).

    The hold decision is taken at close ``t-1`` against the book at that close;
    held names keep their shares through the night and the open.
    """
    T, N = H.shape
    out = np.zeros_like(H)
    traded = np.zeros_like(H)
    gross = np.zeros(T)
    prev = np.zeros(N)  # book from open t-1 to open t
    prev_ri = np.zeros(N)
    for t in range(T):
        at_close = prev * (1.0 + prev_ri) / (1.0 + prev @ prev_ri)  # decision-time book
        night = at_close.copy()
        if liquidate:
            night[miss_on[t] & (night != 0.0)] = 0.0  # no open price: cash at the last close
        g_on = night @ RO[t]
        pre = night * (1.0 + RO[t]) / (1.0 + g_on)  # at open t, before trading
        target = H[t]
        w = target.copy()
        if band is not None and band[t] > 0:
            hold = (target != 0.0) & (np.abs(target - at_close) <= band[t])
            w[hold] = pre[hold]
        if liquidate:
            gone = (miss_on[t] | miss_id[t]) & ((w != 0.0) | (pre != 0.0))
            w[gone] = 0.0
            pre[gone] = 0.0
        out[t] = w
        traded[t] = np.abs(w - pre)
        gross[t] = (1.0 + g_on) * (1.0 + w @ RI[t]) - 1.0
        prev, prev_ri = w, RI[t]
    return out, gross, traded


def break_even_cost_bps(bt: pd.DataFrame) -> float:
    """One-way cost (bps) at which mean net return would be zero (borrow excluded)."""
    t = bt["turnover"].mean()
    return float(bt["ret_gross"].mean() / t * 1e4) if t > 0 else float("nan")


def pair_weights(
    py: pd.Series,
    px: pd.Series,
    spread_pos: pd.Series,
    beta: float | pd.Series,
    leverage: float = 1.0,
) -> pd.DataFrame:
    """Convert a spread position into dollar weights for the two legs.

    ``beta`` is a share hedge ratio from a price-level regression, so one unit of
    spread is ``+1`` share of y and ``-beta`` shares of x. Its dollar weights are
    proportional to ``(P_y, -beta * P_x)``, normalised so gross exposure equals
    ``leverage``. Prices from the previous close are used because that is when
    the position is set; the resulting daily P&L is then exactly
    ``leverage * pos * (dP_y - beta * dP_x) / (P_y + |beta| * P_x)``,
    i.e. the P&L of the spread whose z-score generated the signal.
    """
    beta_s = (
        beta.reindex(spread_pos.index)
        if isinstance(beta, pd.Series)
        else pd.Series(float(beta), index=spread_pos.index)
    )
    py_lag = py.shift(1).fillna(py)
    px_lag = px.shift(1).fillna(px)
    dollar_y = py_lag
    dollar_x = -beta_s * px_lag
    gross = dollar_y.abs() + dollar_x.abs()
    k = (leverage * spread_pos / gross.where(gross > 0)).fillna(0.0)
    return pd.DataFrame({py.name: k * dollar_y, px.name: (k * dollar_x).fillna(0.0)})


def backtest_pairs(
    prices: pd.DataFrame,
    y: str,
    x: str,
    alpha: float,
    beta: float | pd.Series,
    spread_pos: pd.Series,
    fee_bps: float,
    slippage_bps: float,
    leverage: float = 1.0,
    short_borrow_cost_bps: float = 0.0,
) -> pd.DataFrame:
    """Backtest one pair given an already-lagged spread position.

    ``alpha`` is accepted for API symmetry; it shifts the spread level but does not
    affect P&L. Output columns: ``w_y, w_x, turnover, ret_gross, costs, ret_net,
    equity, gross_exposure, net_exposure``.
    """
    del alpha  # spread level offset; irrelevant to P&L
    px = prices[[y, x]]
    pos = spread_pos.reindex(px.index).fillna(0.0)
    W = pair_weights(px[y], px[x], pos, beta, leverage)
    W.columns = [y, x]
    rets = px.pct_change().fillna(0.0)
    bt = backtest_weights(W, rets, fee_bps + slippage_bps, short_borrow_cost_bps)
    bt.insert(0, "w_x", W[x].to_numpy())
    bt.insert(0, "w_y", W[y].to_numpy())
    return bt
