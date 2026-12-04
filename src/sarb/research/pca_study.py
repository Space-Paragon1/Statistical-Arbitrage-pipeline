"""Out-of-sample test of Avellaneda & Lee (2010) on a point-in-time S&P 500 universe.

Research question: the paper reports a net Sharpe of 1.44 over 1997-2007 for its
PCA strategy. Does the strategy, with the paper's own parameters, survive after
publication (2010 onward) under realistic execution and costs?

Design choices that keep the test honest:

* **No tuning.** The headline variant uses the paper's published parameters.
  Other variants are reported with a deflated Sharpe that accounts for them.
* **Point-in-time universe.** Stocks are eligible only while they are index
  members (reconstructed from the change log) and liquid.
* **Execution sensitivity.** Every variant is run with same-close fills (the
  paper's assumption), next-open and next-close fills.
* **Two cost accountings.** "Full" charges every share traded, including daily
  hedge rebalancing, netted across positions. "Paper" follows the paper's P&L
  equation: costs only on the stock legs when positions open or close.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from sarb.backtest.costs import ImpactModel
from sarb.backtest.engine import EXECUTIONS, backtest_targets, break_even_cost_bps
from sarb.data.ingest import DEFAULT_CACHE_DIR, PricePanel, load_yfinance_panel
from sarb.data.universe import membership_coverage, sp500_membership
from sarb.metrics.performance import TRADING_DAYS, max_drawdown, sharpe
from sarb.stats.bootstrap import bootstrap_sharpe_ci
from sarb.stats.sharpe_inference import (
    deflated_sharpe_ratio,
    per_period_sharpe,
    probabilistic_sharpe_ratio,
)
from sarb.strategy.pca_residual import (
    PCAConfig,
    PCASignals,
    liquidity_mask,
    pca_residual_signals,
)

HEADLINE = "paper_k15"
VARIANTS: dict[str, PCAConfig] = {
    HEADLINE: PCAConfig(),  # paper section 5.3: 15 eigenportfolios
    "paper_var55": PCAConfig(n_factors=None),  # paper section 5.4: 55% of variance
    "k15_entry_hedge": PCAConfig(hedge_mode="entry"),
    "var55_entry_hedge": PCAConfig(n_factors=None, hedge_mode="entry"),
}
# Phase 3 candidates (docs/research_protocol.md): the paper's section 6 volume-adjusted
# signal and a no-trade band, on top of v0.3's variants.
_VAR55_ENTRY = PCAConfig(n_factors=None, hedge_mode="entry")
EXTENSION_VARIANTS: dict[str, PCAConfig] = {
    "var55_volume": PCAConfig(n_factors=None, volume_adjusted=True),
    "var55_entry_volume": replace(_VAR55_ENTRY, volume_adjusted=True),
    "var55_entry_band05": replace(_VAR55_ENTRY, no_trade_band=0.5),
    "var55_entry_band10": replace(_VAR55_ENTRY, no_trade_band=1.0),
    "var55_entry_volume_band05": replace(_VAR55_ENTRY, volume_adjusted=True, no_trade_band=0.5),
    "k15_entry_band05": PCAConfig(hedge_mode="entry", no_trade_band=0.5),
}
ALL_VARIANTS: dict[str, PCAConfig] = {**VARIANTS, **EXTENSION_VARIANTS}
VARIANT_LABELS = {
    HEADLINE: "15 factors (paper)",
    "paper_var55": "55% of variance (paper)",
    "k15_entry_hedge": "15 factors, fixed hedge",
    "var55_entry_hedge": "55% of variance, fixed hedge",
    "var55_volume": "55% of variance, volume-adjusted",
    "var55_entry_volume": "55%, fixed hedge, volume-adjusted",
    "var55_entry_band05": "55%, fixed hedge, band 0.5",
    "var55_entry_band10": "55%, fixed hedge, band 1.0",
    "var55_entry_volume_band05": "55%, fixed hedge, volume, band 0.5",
    "k15_entry_band05": "15 factors, fixed hedge, band 0.5",
}
DEFAULT_COST_GRID = (0.0, 0.5, 1.0, 2.0, 3.0, 5.0, 7.5, 10.0)


# --------------------------------------------------------------------------- data
@dataclass(frozen=True)
class StudyData:
    panel: PricePanel
    membership: pd.DataFrame  # dates x tickers with data
    eligible: pd.DataFrame  # membership & liquidity
    coverage: pd.DataFrame  # members vs members with data, per date
    # "raise" for Yahoo data (prices never stop mid-sample for a tradable name);
    # "liquidate" for survivorship-free data, where delisted holdings become cash.
    on_missing: str = "raise"


def build_sp500_data(
    data_start: str,
    end: str,
    min_dollar_volume: float = 5e6,
    cache_dir: str | Path | None = DEFAULT_CACHE_DIR,
) -> StudyData:
    """Download prices for every ticker that was an index member in the window."""
    dates = pd.bdate_range(data_start, end)
    full = sp500_membership(dates, cache_dir=cache_dir)
    tickers = list(full.columns[full.any()])
    end_excl = str((pd.Timestamp(end) + pd.Timedelta(days=1)).date())
    panel = load_yfinance_panel(tickers, data_start, end_excl, cache_dir=cache_dir)
    return assemble_data(panel, full, min_dollar_volume)


def crsp_study_data(
    daily: str | Path | pd.DataFrame,
    members: str | Path | pd.DataFrame,
    min_dollar_volume: float = 5e6,
    start: str | None = None,
    end: str | None = None,
) -> StudyData:
    """Survivorship-free study data from WRDS CRSP exports (see :mod:`sarb.data.crsp`).

    Delisted holdings earn their delisting return and are then liquidated, so the
    engine runs with ``on_missing="liquidate"``.
    """
    from sarb.data.crsp import crsp_membership, load_crsp_daily, load_crsp_sp500

    panel, _ = load_crsp_daily(daily, start, end)
    membership = crsp_membership(load_crsp_sp500(members), pd.DatetimeIndex(panel.close.index))
    return assemble_data(panel, membership, min_dollar_volume, on_missing="liquidate")


def assemble_data(
    panel: PricePanel,
    full_membership: pd.DataFrame,
    min_dollar_volume: float = 5e6,
    on_missing: str = "raise",
) -> StudyData:
    """Align a price panel with a membership matrix (which may name tickers without data)."""
    idx = panel.close.index
    full = full_membership.reindex(idx, method="ffill").fillna(False).astype(bool)
    has_data = panel.close.notna().reindex(columns=full.columns).fillna(False).astype(bool)
    coverage = membership_coverage(full, has_data)
    membership = full.reindex(columns=panel.close.columns).fillna(False).astype(bool)
    eligible = membership & liquidity_mask(panel.dollar_volume, min_dollar_volume)
    return StudyData(panel, membership, eligible, coverage, on_missing)


# --------------------------------------------------------------------------- study
@dataclass
class VariantResult:
    config: PCAConfig
    backtests: dict[str, pd.DataFrame]  # execution -> backtest at the base cost
    paper_costs: pd.Series  # costs under the paper's accounting (close execution)
    n_positions: pd.Series
    n_eligible: pd.Series
    signals: PCASignals | None = None  # kept for the headline variant only


@dataclass
class PCAStudy:
    start: pd.Timestamp
    end: pd.Timestamp
    cost_bps: float
    variants: dict[str, VariantResult]
    coverage: pd.DataFrame
    headline: str = HEADLINE
    cost_grid: tuple[float, ...] = DEFAULT_COST_GRID
    extras: dict[str, float] = field(default_factory=dict)

    # ------------------------------------------------------------------ tables
    def summary(self) -> pd.DataFrame:
        rows = []
        for name, v in self.variants.items():
            for ex, bt in v.backtests.items():
                rows.append(
                    {
                        "variant": name,
                        "execution": ex,
                        "gross_sharpe": sharpe(bt["ret_gross"]),
                        "net_sharpe": sharpe(bt["ret_net"]),
                        "break_even_bps": break_even_cost_bps(bt),
                        "ann_turnover": bt["turnover"].mean() * TRADING_DAYS,
                        "avg_gross_exposure": bt["gross_exposure"].mean(),
                        "avg_positions": v.n_positions.mean(),
                    }
                )
        return pd.DataFrame(rows).set_index(["variant", "execution"])

    def cost_curve(self, execution: str = "next_open") -> pd.DataFrame:
        """Net Sharpe of every variant as a function of the one-way cost."""
        out = {}
        for name, v in self.variants.items():
            bt = v.backtests[execution]
            out[name] = {
                c: sharpe(bt["ret_gross"] - bt["turnover"] * c / 1e4) for c in self.cost_grid
            }
        return pd.DataFrame(out).rename_axis("cost_bps")

    def yearly(self, variant: str | None = None, execution: str = "next_open") -> pd.DataFrame:
        bt = self.variants[variant or self.headline].backtests[execution]
        g = bt.groupby(pd.DatetimeIndex(bt.index).year)
        return pd.DataFrame(
            {
                "gross_sharpe": g["ret_gross"].apply(sharpe),
                "net_sharpe": g["ret_net"].apply(sharpe),
                "net_return": g["ret_net"].sum(),
            }
        ).rename_axis("year")

    def cost_accounting(self, variant: str | None = None) -> dict[str, float]:
        """Same-close fills: gross, full-cost and paper-style-cost Sharpe."""
        v = self.variants[variant or self.headline]
        bt = v.backtests["close"]
        return {
            "gross": sharpe(bt["ret_gross"]),
            "paper_style_costs": sharpe(bt["ret_gross"] - v.paper_costs),
            "full_costs": sharpe(bt["ret_net"]),
        }

    def inference(
        self, variant: str | None = None, execution: str = "next_open"
    ) -> dict[str, float]:
        r = self.variants[variant or self.headline].backtests[execution]["ret_net"]
        ci = bootstrap_sharpe_ci(r, n_boot=2000)
        eq = (1 + r).cumprod()
        return {
            "net_sharpe": ci["sharpe"],
            "ci_low": ci["ci_low"],
            "ci_high": ci["ci_high"],
            "psr": probabilistic_sharpe_ratio(r),
            "ann_return": float(r.mean() * TRADING_DAYS),
            "ann_vol": float(r.std() * np.sqrt(TRADING_DAYS)),
            "max_drawdown": max_drawdown(eq),
        }

    def best_variant(self, execution: str = "next_open") -> tuple[str, float, float]:
        """Best net-Sharpe variant and its deflated Sharpe over all variants tried."""
        rets = {n: v.backtests[execution]["ret_net"] for n, v in self.variants.items()}
        srs = {n: per_period_sharpe(r) for n, r in rets.items()}
        best = max(srs, key=lambda n: srs[n])
        var = float(np.var(list(srs.values()), ddof=1)) if len(srs) > 1 else 0.0
        dsr = deflated_sharpe_ratio(rets[best], n_trials=len(srs), sr_variance=var)
        return best, sharpe(rets[best]), dsr


def paper_style_costs(signals: PCASignals, cost_bps: float, leverage: float = 1.0) -> pd.Series:
    """Costs as in the paper's P&L equation: ``sum_i |Q_i(t+1) - Q_i(t)| * eps``,
    where ``Q_i`` is the stock-leg investment (hedge trades are not charged).
    Booked on the bar after the decision, like a same-close fill."""
    size = leverage / signals.n_eligible.replace(0, np.nan)
    legs = signals.positions.mul(size, axis=0).fillna(0.0)
    traded = legs.diff().abs().sum(axis=1)
    traded.iloc[0] = legs.iloc[0].abs().sum()
    return (traded * cost_bps / 1e4).shift(1).fillna(0.0)


def band_series(signals: PCASignals, config: PCAConfig) -> pd.Series:
    """The no-trade band in weight units: ``no_trade_band`` stock legs per decision date."""
    leg = config.leverage / signals.n_eligible.replace(0, np.nan)
    return (config.no_trade_band * leg).fillna(0.0)


def variant_signals(
    data: StudyData, config: PCAConfig, start: str | pd.Timestamp, end: str | pd.Timestamp
) -> PCASignals:
    volume = data.panel.share_volume() if config.volume_adjusted else None
    return pca_residual_signals(
        data.panel.returns(), data.eligible, config, start=start, end=end, volume=volume
    )


def variant_backtest(
    signals: PCASignals,
    config: PCAConfig,
    data: StudyData,
    execution: str,
    cost_bps: float,
    short_borrow_cost_bps: float = 0.0,
    impact: ImpactModel | None = None,
) -> pd.DataFrame:
    """Backtest one variant's targets over its own signal dates (first bar dropped)."""
    close = data.panel.close.loc[signals.weights.index[0] : signals.weights.index[-1]]
    open_ = data.panel.open.loc[close.index]
    return backtest_targets(
        signals.weights,
        close,
        open_,
        execution,
        cost_bps,
        short_borrow_cost_bps,
        impact=impact,
        no_trade_band=band_series(signals, config),
        on_missing=data.on_missing,
    ).iloc[1:]


def run_pca_study(
    data: StudyData,
    start: str,
    end: str,
    variants: dict[str, PCAConfig] | None = None,
    cost_bps: float = 5.0,
    short_borrow_cost_bps: float = 0.0,
    executions: tuple[str, ...] = EXECUTIONS,
    headline: str = HEADLINE,
    progress: bool = False,
) -> PCAStudy:
    variants = variants or VARIANTS
    if headline not in variants:
        headline = next(iter(variants))
    close = data.panel.close.loc[start:end]
    results: dict[str, VariantResult] = {}
    for name, cfg in variants.items():
        sig = variant_signals(data, cfg, start, end)
        bts = {
            ex: variant_backtest(sig, cfg, data, ex, cost_bps, short_borrow_cost_bps)
            for ex in executions
        }
        results[name] = VariantResult(
            config=cfg,
            backtests=bts,
            paper_costs=paper_style_costs(sig, cost_bps, cfg.leverage)
            .reindex(close.index)
            .iloc[1:],
            n_positions=sig.n_long + sig.n_short,
            n_eligible=sig.n_eligible,
            signals=sig if name == headline else None,
        )
        if progress:
            s = sharpe(bts[executions[0]]["ret_net"])
            print(f"  {name}: done (net Sharpe, {executions[0]} fills: {s:.2f})", flush=True)
    return PCAStudy(
        start=close.index[0],
        end=close.index[-1],
        cost_bps=cost_bps,
        variants=results,
        coverage=data.coverage.loc[start:end],
        headline=headline,
    )
