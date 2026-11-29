"""PCA residual (Avellaneda-Lee) strategy: maths, trading rules, timing."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sarb.strategy.pca_residual import (
    PCAConfig,
    fit_day,
    liquidity_mask,
    next_positions,
    pca_residual_signals,
    volume_multiplier,
)

SMALL = PCAConfig(corr_window=120, resid_window=40, n_factors=3, min_stocks=20)


def factor_panel(n_stocks: int = 40, n_days: int = 420, seed: int = 3) -> pd.DataFrame:
    """Returns from 3 factors plus mean-reverting (OU) idiosyncratic price paths."""
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.01, (n_days, 3))
    load = rng.normal(1.0, 0.4, (3, n_stocks)) * np.array([[1.0], [0.6], [0.4]])
    x = np.zeros((n_days, n_stocks))
    for t in range(1, n_days):  # OU in log-price, phi = 0.85
        x[t] = 0.85 * x[t - 1] + rng.normal(0, 0.008, n_stocks)
    idio = np.diff(np.vstack([np.zeros(n_stocks), x]), axis=0)
    r = f @ load + idio
    dates = pd.bdate_range("2015-01-01", periods=n_days)
    return pd.DataFrame(r, index=dates, columns=[f"S{i:02d}" for i in range(n_stocks)])


def reference_scores(
    window: np.ndarray, cfg: PCAConfig, stock_returns: np.ndarray | None = None
) -> np.ndarray:
    """Slow, stock-by-stock re-implementation of the paper's appendix.

    ``stock_returns`` replaces the stock side of the residual regression (the
    section 6 volume-adjusted returns); factors always come from ``window``.
    """
    y = (window - window.mean(0)) / window.std(0, ddof=1)
    corr = np.corrcoef(y, rowvar=False)
    vals, vecs = np.linalg.eigh(corr)
    vecs = vecs[:, np.argsort(vals)[::-1]][:, : cfg.n_factors]
    q = vecs / window.std(0, ddof=1)[:, None]
    f = window[-cfg.resid_window :] @ q
    r = window[-cfg.resid_window :] if stock_returns is None else stock_returns
    out = []
    for i in range(r.shape[1]):
        d = np.column_stack([np.ones(len(f)), f])
        beta = np.linalg.lstsq(d, r[:, i], rcond=None)[0]
        x = np.cumsum(r[:, i] - d @ beta)
        b, a = np.polyfit(x[:-1], x[1:], 1)
        zeta = x[1:] - a - b * x[:-1]
        var = zeta.var(ddof=2)
        out.append((a / (1 - b), np.sqrt(var / (1 - b**2))))
    m, seq = np.array(out).T
    return -(m - m.mean()) / seq


def test_fit_day_matches_reference_implementation():
    panel = factor_panel()
    window = panel.iloc[:120].to_numpy()
    fit = fit_day(window, list(panel.columns), SMALL)
    assert fit is not None and fit.valid.all()
    np.testing.assert_allclose(fit.s, reference_scores(window, SMALL), rtol=1e-8, atol=1e-10)


def test_hedged_book_has_zero_in_sample_factor_exposure():
    panel = factor_panel()
    window = panel.iloc[:120].to_numpy()
    fit = fit_day(window, list(panel.columns), SMALL)
    assert fit is not None
    p = np.random.default_rng(0).choice([-1.0, 0.0, 1.0], size=len(fit.tickers))
    w = 0.01 * p - fit.q @ (fit.betas @ (0.01 * p))
    port = window[-SMALL.resid_window :] @ w
    design = np.column_stack([np.ones(len(port)), fit.factor_returns])
    slopes = np.linalg.lstsq(design, port, rcond=None)[0][1:]
    np.testing.assert_allclose(slopes, 0.0, atol=1e-12)


def test_duplicate_listing_is_dropped():
    panel = factor_panel()
    panel["DUP"] = panel["S00"] + np.random.default_rng(1).normal(0, 1e-5, len(panel))
    fit = fit_day(panel.iloc[:120].to_numpy(), list(panel.columns), SMALL)
    assert fit is not None
    assert "S00" in fit.tickers and "DUP" not in fit.tickers


def test_variance_rule_picks_smallest_k():
    panel = factor_panel()
    window = panel.iloc[:120].to_numpy()
    cfg = PCAConfig(
        corr_window=120, resid_window=40, n_factors=None, var_explained=0.5, min_stocks=20
    )
    fit = fit_day(window, list(panel.columns), cfg)
    assert fit is not None
    eig = np.sort(np.linalg.eigvalsh(np.corrcoef(window, rowvar=False)))[::-1]
    share = np.cumsum(eig) / eig.sum()
    assert fit.betas.shape[0] == int(np.argmax(share >= 0.5) + 1)


def test_next_positions_follows_paper_rules():
    cfg = PCAConfig()
    prev = np.array([0, 0, 0, 1, 1, -1, -1, 1, 1, -1])
    s = np.array([-1.3, 1.3, -1.2, -0.6, -0.4, 0.8, 0.7, np.nan, -2.0, -1.4])
    can_open = np.array([True, True, True, True, True, True, True, True, False, True])
    got = next_positions(prev.astype(float), s, can_open, cfg)
    # open long, open short, no entry inside band, hold long, close long,
    # hold short, close short, NaN closes, kappa failure closes,
    # short overshoots through the band -> closed and re-opened long
    np.testing.assert_array_equal(got, [1, -1, 0, 1, 0, -1, 0, 0, 0, 1])

    keep = PCAConfig(close_on_kappa_fail=False)
    assert next_positions(np.array([1.0]), np.array([-2.0]), np.array([False]), keep)[0] == 1.0


def test_signals_have_no_lookahead():
    panel = factor_panel()
    cutoff = panel.index[330]
    base = pca_residual_signals(panel, config=SMALL, start=panel.index[200])
    shocked = panel.copy()
    shocked.loc[shocked.index > cutoff] *= -3.0
    alt = pca_residual_signals(shocked, config=SMALL, start=panel.index[200])
    for a, b in [(base.s_score, alt.s_score), (base.weights, alt.weights)]:
        pd.testing.assert_frame_equal(a.loc[:cutoff], b.loc[:cutoff])
    assert not base.weights.loc[cutoff:].equals(alt.weights.loc[cutoff:])
    assert base.n_long.sum() > 0 and base.n_short.sum() > 0


def test_ineligible_stock_is_closed_and_unhedged():
    panel = factor_panel()
    sig = pca_residual_signals(panel, config=SMALL, start=panel.index[200])
    held = sig.positions.abs().sum()
    name = held.idxmax()
    day = sig.positions.index[sig.positions[name] != 0][0]
    elig = pd.DataFrame(True, index=panel.index, columns=panel.columns)
    elig.loc[day:, name] = False
    sig2 = pca_residual_signals(panel, elig, SMALL, start=panel.index[200])
    assert (sig2.positions.loc[day:, name] == 0).all()
    assert (sig2.weights.loc[day:, name] == 0).all()


def test_entry_mode_only_trades_when_positions_change():
    panel = factor_panel()
    cfg = PCAConfig(
        corr_window=120, resid_window=40, n_factors=3, min_stocks=20, hedge_mode="entry"
    )
    sig = pca_residual_signals(panel, config=cfg, start=panel.index[200])
    same = (sig.positions == sig.positions.shift()).all(axis=1)
    same.iloc[0] = False
    dw = sig.weights.diff().abs().sum(axis=1)
    assert same.sum() >= 3
    np.testing.assert_allclose(dw[same], 0.0, atol=1e-15)
    daily = pca_residual_signals(panel, config=SMALL, start=panel.index[200])
    assert dw[same].sum() < daily.weights.diff().abs().sum(axis=1)[same].sum()


def test_config_validation():
    with pytest.raises(ValueError):
        PCAConfig(resid_window=300)
    with pytest.raises(ValueError):
        PCAConfig(s_close_long=1.5)
    with pytest.raises(ValueError):
        PCAConfig(hedge_mode="weekly")
    with pytest.raises(ValueError):
        PCAConfig(no_trade_band=-0.1)
    with pytest.raises(ValueError):
        PCAConfig(volume_window=0)


def test_liquidity_mask_is_point_in_time():
    dv = pd.DataFrame({"A": [1e7] * 80, "B": [1e7] * 40 + [1e5] * 40})
    mask = liquidity_mask(dv, min_dollar_volume=5e6, window=20)
    assert mask["A"].iloc[30:].all()
    assert mask["B"].iloc[30:45].all() and not mask["B"].iloc[55:].any()


# --------------------------------------------------------------------------- section 6
def test_volume_multiplier_hand_computed():
    v = pd.DataFrame({"A": [100.0, 100.0, 200.0, 50.0, 0.0, np.nan, 100.0, 1e-6]})
    m = volume_multiplier(v, window=2)["A"].tolist()
    # avg/today: 100/100, 100/100, 150/200, 125/50, zero -> 1, missing -> 1,
    # 100/100 (the missing day is skipped), ~50/1e-6 clipped to 10
    assert m == pytest.approx([1.0, 1.0, 0.75, 2.5, 1.0, 1.0, 1.0, 10.0])


def test_volume_adjusted_fit_matches_reference():
    panel = factor_panel()
    window = panel.iloc[:120].to_numpy()
    vol = np.random.default_rng(4).lognormal(0, 0.5, window[-40:].shape)
    adjusted = window[-40:] * vol
    fit = fit_day(window, list(panel.columns), SMALL, adjusted)
    assert fit is not None
    ref = reference_scores(window, SMALL, adjusted)
    np.testing.assert_allclose(fit.s, ref, rtol=1e-8, atol=1e-10)
    plain = fit_day(window, list(panel.columns), SMALL, window[-40:])
    assert plain is not None
    np.testing.assert_allclose(plain.s, fit_day(window, list(panel.columns), SMALL).s)
    with pytest.raises(ValueError, match="resid_block"):
        fit_day(window, list(panel.columns), SMALL, window[-10:])


def test_constant_volume_gives_the_unadjusted_strategy():
    panel = factor_panel()
    cfg = PCAConfig(
        corr_window=120, resid_window=40, n_factors=3, min_stocks=20, volume_adjusted=True
    )
    flat = pd.DataFrame(1e6, index=panel.index, columns=panel.columns)
    a = pca_residual_signals(panel, config=cfg, start=panel.index[200], volume=flat)
    b = pca_residual_signals(panel, config=SMALL, start=panel.index[200])
    pd.testing.assert_frame_equal(a.weights, b.weights)
    with pytest.raises(ValueError, match="needs volume"):
        pca_residual_signals(panel, config=cfg)


def test_volume_adjusted_signals_have_no_lookahead():
    panel = factor_panel()
    cfg = PCAConfig(
        corr_window=120, resid_window=40, n_factors=3, min_stocks=20, volume_adjusted=True
    )
    vol = pd.DataFrame(
        np.random.default_rng(8).lognormal(14, 0.4, panel.shape),
        index=panel.index,
        columns=panel.columns,
    )
    cutoff = panel.index[330]
    base = pca_residual_signals(panel, config=cfg, start=panel.index[200], volume=vol)
    shocked = vol.copy()
    shocked.loc[shocked.index > cutoff] *= 50.0
    alt = pca_residual_signals(panel, config=cfg, start=panel.index[200], volume=shocked)
    pd.testing.assert_frame_equal(base.weights.loc[:cutoff], alt.weights.loc[:cutoff])
    assert not base.weights.loc[cutoff:].equals(alt.weights.loc[cutoff:])
    plain = pca_residual_signals(panel, config=SMALL, start=panel.index[200])
    assert not base.s_score.equals(plain.s_score)
