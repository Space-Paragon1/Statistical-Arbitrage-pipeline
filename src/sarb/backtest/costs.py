"""Trading-cost models beyond a flat cost per unit traded.

The engine always charges a linear cost (``cost_bps`` per unit of traded
notional). :class:`ImpactModel` adds square-root market impact, the empirical
law that the price moved by a trade grows with the square root of its size
relative to daily volume (Toth et al., 2011; Almgren et al., 2005)::

    impact per dollar traded = coef * sigma * sqrt(traded dollars / ADV)

so the cost of a trade grows like ``size ** 1.5``. Because the cost depends on
dollars, not weights, impact makes results depend on the capital deployed;
that is what a capacity curve measures.
"""

from __future__ import annotations

import warnings
from dataclasses import dataclass

import numpy as np
import pandas as pd

TRADING_DAYS = 252


@dataclass(frozen=True)
class ImpactModel:
    """Square-root impact, ``coef * sigma * sqrt(traded / adv)`` per dollar traded.

    ``vol`` (daily return volatility) and ``adv`` (average daily dollar volume)
    are dates x assets frames whose row ``t`` uses information up to close ``t``.
    A trade booked on bar ``t`` uses row ``t-1``: the estimates as of the close
    before the trade. ``capital`` converts weights into dollars and is held
    constant. Missing estimates for a traded asset are filled with that day's
    cross-sectional median.
    """

    capital: float
    vol: pd.DataFrame
    adv: pd.DataFrame
    coef: float = 1.0

    def __post_init__(self) -> None:
        if self.capital <= 0:
            raise ValueError("capital must be positive")
        if self.coef < 0:
            raise ValueError("coef must be non-negative")

    def costs(self, traded: np.ndarray, index: pd.Index, columns: pd.Index) -> np.ndarray:
        """Impact cost per bar (fraction of equity) for ``traded`` = |weight traded| (T x N)."""
        if self.coef == 0.0:
            return np.zeros(len(index))
        sig = _row_median_fill(self.vol.reindex(columns=columns).shift(1).reindex(index))
        adv = _row_median_fill(
            self.adv.where(self.adv > 0).reindex(columns=columns).shift(1).reindex(index)
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            per_dollar = self.coef * sig * np.sqrt(traded * self.capital / adv)
        per_dollar = np.where(traded > 0, per_dollar, 0.0)
        return np.nansum(traded * per_dollar, axis=1)


def _row_median_fill(frame: pd.DataFrame) -> np.ndarray:
    a = frame.to_numpy(dtype=float)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", category=RuntimeWarning)  # all-NaN rows
        med = np.nanmedian(a, axis=1)
    return np.where(np.isnan(a), med[:, None], a)


def impact_model_from_prices(
    close: pd.DataFrame,
    dollar_volume: pd.DataFrame,
    capital: float,
    coef: float = 1.0,
    window: int = 20,
) -> ImpactModel:
    """Impact model with trailing ``window``-day volatility and median dollar volume."""
    rets = close.pct_change(fill_method=None)
    vol = rets.rolling(window, min_periods=window // 2).std()
    adv = dollar_volume.rolling(window, min_periods=window // 2).median()
    return ImpactModel(capital=capital, vol=vol, adv=adv, coef=coef)
