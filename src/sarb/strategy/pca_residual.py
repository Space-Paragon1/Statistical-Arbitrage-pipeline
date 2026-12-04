"""PCA residual mean reversion (Avellaneda & Lee, 2010).

Instead of hunting for cointegrated pairs, every stock is traded against the
market's main statistical factors:

1. Each day, take the correlation matrix of the last ``corr_window`` (252) daily
   returns of the eligible stocks. Its top eigenvectors, divided by each stock's
   volatility, are *eigenportfolios*; their returns are the factor returns.
2. Regress each stock's last ``resid_window`` (60) returns on those factor
   returns. The cumulative regression residual ``X`` is modelled as an
   Ornstein-Uhlenbeck process via the AR(1) fit ``X[n+1] = a + b X[n] + zeta``.
3. ``kappa = -ln(b) * 252`` is the speed of mean reversion; only stocks with
   ``kappa > 252/30`` (reversion within about half the window) are traded, and an
   open trade is closed if its stock fails that test later (paper, section 5).
   The s-score ``s = -(m - <m>) / sigma_eq`` measures how far the residual is
   from equilibrium, with ``m = a/(1-b)`` centred across stocks and
   ``sigma_eq = sqrt(Var(zeta) / (1 - b^2))``.
4. Open long below ``-s_open``, short above ``+s_open``; close longs once
   ``s > -s_close_long`` and shorts once ``s < s_close_short``.
5. A position is one dollar of the stock hedged with ``-beta_ij`` dollars of each
   eigenportfolio ``j``; hedges are netted across stocks into one weight vector.
   ``hedge_mode="daily"`` re-estimates every open position's hedge each day (the
   model's own exposure); ``"entry"`` freezes each position's size and hedge from
   entry to exit, which trades far less when eigenvectors rotate.

Defaults are the paper's published parameters (section 4 and appendix), used
unchanged so the out-of-sample test involves no tuning.

Extensions, all off by default:

* ``volume_adjusted``: the paper's section 6 "trading time" signal. Stock returns
  in the residual regression are multiplied by (trailing average volume) /
  (today's volume), so moves on heavy volume count for less. Eigenportfolios
  and factor returns still use unadjusted returns.
* ``no_trade_band``: an execution setting, in units of one stock leg
  (``leverage / n_eligible``); the study passes it to the engine, which skips
  rebalancing trades smaller than the band.

Timing: everything in row ``t`` of the output uses returns up to and including
close ``t``. Weights are *targets decided at close t*; the engine's
``backtest_targets`` decides when they execute.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class PCAConfig:
    corr_window: int = 252
    resid_window: int = 60
    n_factors: int | None = 15  # paper's headline; None -> smallest k explaining var_explained
    var_explained: float = 0.55
    max_factors: int = 30  # cap for the variance rule
    min_kappa: float = TRADING_DAYS / 30
    s_open: float = 1.25
    s_close_long: float = 0.50
    s_close_short: float = 0.75
    center_m: bool = True
    max_pair_corr: float = 0.95  # drop near-duplicate listings (dual share classes)
    min_stocks: int = 50
    leverage: float = 1.0  # stock-leg gross if every eligible stock held a position
    close_on_kappa_fail: bool = True
    hedge_mode: str = "daily"  # or "entry"
    volume_adjusted: bool = False  # paper section 6 "trading time" returns
    volume_window: int = 10
    no_trade_band: float = 0.0  # in stock legs; applied by the execution layer

    def __post_init__(self) -> None:
        if self.resid_window > self.corr_window:
            raise ValueError("resid_window must not exceed corr_window")
        if self.resid_window < 10:
            raise ValueError("resid_window too short for an AR(1) fit")
        if not 0 <= self.s_close_long < self.s_open or not 0 <= self.s_close_short < self.s_open:
            raise ValueError("close thresholds must lie inside the open threshold")
        if self.n_factors is not None and self.n_factors < 1:
            raise ValueError("n_factors must be >= 1")
        if self.hedge_mode not in ("daily", "entry"):
            raise ValueError("hedge_mode must be 'daily' or 'entry'")
        if self.no_trade_band < 0:
            raise ValueError("no_trade_band must be non-negative")
        if self.volume_window < 1:
            raise ValueError("volume_window must be >= 1")


@dataclass(frozen=True)
class PCASignals:
    """Daily outputs, all indexed by decision date (close ``t``)."""

    s_score: pd.DataFrame  # NaN where no valid OU fit
    kappa: pd.DataFrame
    positions: pd.DataFrame  # +1 long residual, -1 short residual, 0 flat
    weights: pd.DataFrame  # net target asset weights incl. factor hedges
    n_factors: pd.Series
    n_eligible: pd.Series
    n_long: pd.Series
    n_short: pd.Series


@dataclass(frozen=True)
class DayFit:
    """One day's model for the eligible stocks (exposed for testing)."""

    tickers: list[str]
    s: np.ndarray
    kappa: np.ndarray
    valid: np.ndarray  # 0 < b < 1, so the OU parameters exist
    betas: np.ndarray  # (k, N) factor loadings, intercept excluded
    q: np.ndarray  # (N, k) eigenportfolio dollar weights per unit of factor
    factor_returns: np.ndarray  # (resid_window, k)
    residuals: np.ndarray  # (resid_window, N)


def _dedupe(y: np.ndarray, threshold: float) -> np.ndarray:
    """Mask that keeps the first of any pair of columns correlated above threshold."""
    n = y.shape[1]
    keep = np.ones(n, dtype=bool)
    if threshold >= 1.0:
        return keep
    c = (y.T @ y) / (y.shape[0] - 1)
    hi = np.argwhere(np.triu(c, 1) > threshold)
    for a, b in hi:  # rows sorted by a, then b
        if keep[a] and keep[b]:
            keep[b] = False
    return keep


def fit_day(
    window: np.ndarray,
    tickers: list[str],
    cfg: PCAConfig,
    resid_block: np.ndarray | None = None,
) -> DayFit | None:
    """Fit factors, residuals and OU parameters on one ``corr_window x N`` return block.

    ``resid_block`` (``resid_window x N``, same columns) replaces the stock returns
    in the residual regression, e.g. volume-adjusted returns; factors always come
    from ``window``.
    """
    if resid_block is not None and resid_block.shape != (cfg.resid_window, window.shape[1]):
        raise ValueError("resid_block must be resid_window x N")
    sd = window.std(axis=0, ddof=1)
    ok = sd > 0
    window, sd = window[:, ok], sd[ok]
    tickers = [t for t, k in zip(tickers, ok) if k]
    y = (window - window.mean(axis=0)) / sd
    keep = _dedupe(y, cfg.max_pair_corr)
    window, sd, y = window[:, keep], sd[keep], y[:, keep]
    tickers = [t for t, k in zip(tickers, keep) if k]
    if resid_block is not None:
        resid_block = resid_block[:, ok][:, keep]
    n = len(tickers)
    if n < cfg.min_stocks:
        return None

    # Eigenvectors of the correlation matrix via SVD of the standardised returns.
    _, sv, vt = np.linalg.svd(y / np.sqrt(len(y) - 1), full_matrices=False)
    eig = sv**2
    if cfg.n_factors is not None:
        k = min(cfg.n_factors, n - 1)
    else:
        share = np.cumsum(eig) / eig.sum()
        k = int(min(np.searchsorted(share, cfg.var_explained) + 1, cfg.max_factors, n - 1))
    q = vt[:k].T / sd[:, None]  # (N, k): dollars in each stock per unit of factor j

    f = window[-cfg.resid_window :] @ q  # (L, k) factor returns
    r = window[-cfg.resid_window :] if resid_block is None else resid_block
    design = np.column_stack([np.ones(len(f)), f])
    coef, *_ = np.linalg.lstsq(design, r, rcond=None)  # (k+1, N)
    eps = r - design @ coef

    x = np.cumsum(eps, axis=0)
    x0, x1 = x[:-1], x[1:]
    d0 = x0 - x0.mean(axis=0)
    var0 = (d0**2).sum(axis=0)
    b = np.divide((d0 * (x1 - x1.mean(axis=0))).sum(axis=0), var0, where=var0 > 0, out=np.zeros(n))
    a = x1.mean(axis=0) - b * x0.mean(axis=0)
    zeta = x1 - a - b * x0
    var_zeta = (zeta**2).sum(axis=0) / (len(zeta) - 2)

    valid = (b > 0) & (b < 1) & (var_zeta > 0)
    bb = np.where(valid, b, 0.5)  # placeholder keeps the maths finite; masked below
    kappa = np.where(valid, -np.log(bb) * TRADING_DAYS, np.nan)
    m = np.where(valid, a / (1 - bb), np.nan)
    sigma_eq = np.where(valid, np.sqrt(var_zeta / (1 - bb**2)), np.nan)
    if cfg.center_m and valid.any():
        m = m - np.nanmean(m)
    s = (x[-1] - m) / sigma_eq  # x[-1] == 0 up to rounding: the regression has an intercept
    return DayFit(tickers, s, kappa, valid, coef[1:], q, f, eps)


def next_positions(
    prev: np.ndarray, s: np.ndarray, can_open: np.ndarray, cfg: PCAConfig
) -> np.ndarray:
    """Vectorised rule (16) of the paper.

    A NaN s-score (no OU fit) always closes a position; failing the kappa test
    closes it too when ``close_on_kappa_fail``. A position closed today may
    re-open on the other side if the s-score overshot through the band.
    """
    pos = prev.copy()
    finite = np.isfinite(s)
    reject = ~finite | (~can_open if cfg.close_on_kappa_fail else False)
    close_long = (prev > 0) & (reject | (s > -cfg.s_close_long))
    close_short = (prev < 0) & (reject | (s < cfg.s_close_short))
    pos[close_long | close_short] = 0.0
    flat = pos == 0
    pos[flat & can_open & finite & (s < -cfg.s_open)] = 1.0
    pos[flat & can_open & finite & (s > cfg.s_open)] = -1.0
    return pos


def volume_multiplier(
    volume: pd.DataFrame, window: int = 10, lo: float = 0.1, hi: float = 10.0
) -> pd.DataFrame:
    """Paper section 6: (average volume over the last ``window`` days, today included)
    / (today's volume), clipped to ``[lo, hi]``; 1 where volume is missing or zero.

    Any volume proxy proportional to share volume within the window works (e.g.
    dollar volume / adjusted close): the scale cancels in the ratio.
    """
    v = volume.where(volume > 0)
    avg = v.rolling(window, min_periods=1).mean()
    return (avg / v).clip(lo, hi).fillna(1.0)


def pca_residual_signals(
    returns: pd.DataFrame,
    eligible: pd.DataFrame | None = None,
    config: PCAConfig | None = None,
    start: str | pd.Timestamp | None = None,
    end: str | pd.Timestamp | None = None,
    volume: pd.DataFrame | None = None,
) -> PCASignals:
    """Run the strategy day by day from ``start`` (positions start flat).

    ``eligible`` is a point-in-time boolean mask (index membership, liquidity, ...)
    aligned with ``returns``; a stock is also required to have a complete
    ``corr_window`` of returns. A stock that stops being eligible is closed.
    ``volume`` (share volume or a proxy) is required when ``volume_adjusted``.
    """
    cfg = config or PCAConfig()
    rets = returns.astype(float)
    RA: np.ndarray | None = None
    if cfg.volume_adjusted:
        if volume is None:
            raise ValueError("volume_adjusted=True needs volume")
        mult = volume_multiplier(
            volume.reindex(index=rets.index, columns=rets.columns), cfg.volume_window
        )
        RA = (rets * mult).to_numpy()
    if eligible is None:
        elig = pd.DataFrame(True, index=rets.index, columns=rets.columns)
    else:
        elig = eligible.reindex(index=rets.index, columns=rets.columns).fillna(False).astype(bool)
    complete = rets.notna().astype(int).rolling(cfg.corr_window).sum() == cfg.corr_window
    elig = elig & complete

    idx = rets.index
    first = cfg.corr_window - 1
    lo = max(first, idx.searchsorted(pd.Timestamp(start)) if start is not None else first)
    hi = idx.searchsorted(pd.Timestamp(end), side="right") if end is not None else len(idx)
    dates = idx[lo:hi]
    cols = list(rets.columns)
    col_pos = {c: i for i, c in enumerate(cols)}
    R = rets.to_numpy()
    E = elig.to_numpy()
    shape = (len(dates), len(cols))
    s_out = np.full(shape, np.nan)
    k_out = np.full(shape, np.nan)
    p_out = np.zeros(shape)
    w_out = np.zeros(shape)
    n_fac = np.zeros(len(dates), dtype=int)
    n_el = np.zeros(len(dates), dtype=int)

    prev = np.zeros(len(cols))
    legs = np.zeros(len(cols))  # entry mode: frozen stock-leg dollars per position
    hedges = np.zeros((len(cols), len(cols)))  # entry mode: row i = hedge of position i
    for row, i in enumerate(range(lo, hi)):
        names = np.flatnonzero(E[i])
        pos = np.zeros(len(cols))  # anything not refitted today is closed
        fit = None
        if len(names) >= cfg.min_stocks:
            resid = None if RA is None else RA[i - cfg.resid_window + 1 : i + 1, names]
            fit = fit_day(
                R[i - cfg.corr_window + 1 : i + 1, names], [cols[j] for j in names], cfg, resid
            )
        if fit is not None:
            ix = np.array([col_pos[t] for t in fit.tickers])
            can_open = fit.valid & (fit.kappa > cfg.min_kappa)
            p = next_positions(prev[ix], fit.s, can_open, cfg)
            pos[ix] = p
            size = cfg.leverage / len(ix)
            if cfg.hedge_mode == "daily":
                stock_leg = size * p
                exposure = fit.betas @ stock_leg  # (k,) factor exposure of the stock legs
                w_out[row, ix] = stock_leg - fit.q @ exposure
            else:
                changed = np.flatnonzero(p != prev[ix])
                gone = np.flatnonzero((prev != 0) & (pos == 0))
                legs[gone] = 0.0
                hedges[gone] = 0.0
                for c in changed:
                    j = ix[c]
                    legs[j] = size * p[c]
                    hedges[j] = 0.0
                    if p[c] != 0:
                        hedges[j, ix] = -fit.q @ (fit.betas[:, c] * legs[j])
                w = legs + hedges.sum(axis=0)
                w_out[row, ix] = w[ix]  # hedge legs in names no longer eligible are dropped
            s_out[row, ix] = fit.s
            k_out[row, ix] = fit.kappa
            n_fac[row] = fit.betas.shape[0]
            n_el[row] = len(ix)
        else:
            legs[:] = 0.0
            hedges[:] = 0.0
        p_out[row] = pos
        prev = pos

    def frame(a: np.ndarray) -> pd.DataFrame:
        return pd.DataFrame(a, index=dates, columns=cols)

    positions = frame(p_out)
    return PCASignals(
        s_score=frame(s_out),
        kappa=frame(k_out),
        positions=positions,
        weights=frame(w_out),
        n_factors=pd.Series(n_fac, index=dates),
        n_eligible=pd.Series(n_el, index=dates),
        n_long=(positions > 0).sum(axis=1),
        n_short=(positions < 0).sum(axis=1),
    )


def liquidity_mask(
    dollar_volume: pd.DataFrame, min_dollar_volume: float = 5e6, window: int = 60
) -> pd.DataFrame:
    """Point-in-time screen: trailing median daily dollar volume >= threshold.

    Besides being a tradability rule, it removes recycled tickers whose Yahoo
    history belongs to a different, tiny security than the former index member.
    """
    med = dollar_volume.rolling(window, min_periods=window // 2).median()
    return med >= min_dollar_volume
