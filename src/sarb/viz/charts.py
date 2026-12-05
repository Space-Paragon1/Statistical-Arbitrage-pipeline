"""Charts built on matplotlib's object-oriented API.

Figures are created with :class:`matplotlib.figure.Figure` directly instead of
``pyplot``: no global state, no forced backend, nothing to close, and they still
render inline in Jupyter.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from matplotlib.figure import Figure
from matplotlib.ticker import PercentFormatter

STRATEGY = "#1f4e79"
BENCH = "#9a9a9a"
LOSS = "#b03a2e"
GAIN = "#1e8449"


def _style(ax, title: str | None = None, ylabel: str | None = None) -> None:
    if title:
        ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    if ylabel:
        ax.set_ylabel(ylabel)
    ax.grid(True, alpha=0.25, linewidth=0.6)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)


def _percent_axis(ax) -> None:
    """Label the y axis in percent, with as many decimals as the axis range needs.

    A fixed ``f"{v:.0%}"`` labels ticks at -2.5% and -7.5% as "-2%" and "-8%".
    """
    ax.yaxis.set_major_formatter(PercentFormatter(1.0, decimals=None))


def plot_equity_curve(
    equity: pd.Series,
    title: str = "Equity Curve",
    benchmark: pd.Series | None = None,
    label: str = "Strategy",
    benchmark_label: str = "Benchmark",
) -> Figure:
    fig = Figure(figsize=(10, 5))
    ax = fig.subplots()
    ax.plot(equity.index, equity.to_numpy(), label=label, linewidth=1.3, color=STRATEGY)
    if benchmark is not None:
        ax.plot(
            benchmark.index, benchmark.to_numpy(), label=benchmark_label, linewidth=1.0, color=BENCH
        )
        ax.legend(frameon=False)
    _style(ax, title, "Equity")
    fig.tight_layout()
    return fig


def plot_drawdown(equity: pd.Series, title: str = "Drawdown") -> Figure:
    dd = equity / equity.cummax() - 1.0
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    ax.fill_between(dd.index, dd.to_numpy(), 0, alpha=0.45, color=LOSS, linewidth=0)
    _style(ax, title, "Drawdown")
    _percent_axis(ax)
    fig.tight_layout()
    return fig


def plot_spread(
    spread: pd.Series,
    z_score: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    title: str = "Spread & Z-Score",
) -> Figure:
    fig = Figure(figsize=(10, 7))
    ax1, ax2 = fig.subplots(2, 1, sharex=True)
    ax1.plot(spread.index, spread.to_numpy(), linewidth=0.8, color=STRATEGY)
    _style(ax1, title, "Spread")
    _zscore_axes(ax2, z_score, entry_z, exit_z)
    ax2.legend(loc="upper right", frameon=False)
    fig.tight_layout()
    return fig


def _zscore_axes(ax, z: pd.Series, entry_z: float, exit_z: float) -> None:
    ax.plot(z.index, z.to_numpy(), linewidth=0.8, color=STRATEGY, label="z")
    ax.axhline(entry_z, color=LOSS, linestyle="--", alpha=0.7, label=f"±{entry_z} entry")
    ax.axhline(-entry_z, color=LOSS, linestyle="--", alpha=0.7)
    ax.axhline(exit_z, color=BENCH, linestyle=":", alpha=0.8, label=f"±{exit_z} exit")
    ax.axhline(-exit_z, color=BENCH, linestyle=":", alpha=0.8)
    ax.axhline(0, color="black", linewidth=0.5)
    _style(ax, None, "Z-score")


def plot_zscore(
    z: pd.Series,
    entry_z: float = 2.0,
    exit_z: float = 0.5,
    positions: pd.Series | None = None,
    title: str = "Z-Score",
) -> Figure:
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    _zscore_axes(ax, z, entry_z, exit_z)
    if positions is not None:
        lo, hi = np.nanmin(z.to_numpy()), np.nanmax(z.to_numpy())
        pos = positions.reindex(z.index).fillna(0.0)
        ax.fill_between(
            z.index, lo, hi, where=list(pos > 0), alpha=0.1, color=GAIN, label="long spread"
        )
        ax.fill_between(
            z.index, lo, hi, where=list(pos < 0), alpha=0.1, color=LOSS, label="short spread"
        )
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    ax.legend(loc="upper right", frameon=False, fontsize=8, ncol=2)
    fig.tight_layout()
    return fig


def plot_rolling_beta(beta_series: pd.Series, title: str = "Rolling Hedge Ratio") -> Figure:
    fig = Figure(figsize=(10, 4))
    ax = fig.subplots()
    ax.plot(beta_series.index, beta_series.to_numpy(), linewidth=1.0, color=STRATEGY)
    _style(ax, title, "Beta (shares of x per share of y)")
    fig.tight_layout()
    return fig


def plot_correlation_heatmap(returns: pd.DataFrame, title: str = "Return Correlation") -> Figure:
    corr = returns.corr()
    cv = corr.to_numpy()
    fig = Figure(figsize=(8, 6))
    ax = fig.subplots()
    im = ax.imshow(cv, cmap="RdBu_r", vmin=-1, vmax=1)
    fig.colorbar(im, ax=ax, shrink=0.8)
    tickers = list(corr.columns)
    ax.set_xticks(range(len(tickers)))
    ax.set_yticks(range(len(tickers)))
    ax.set_xticklabels(tickers, rotation=45, ha="right")
    ax.set_yticklabels(tickers)
    for i in range(len(tickers)):
        for j in range(len(tickers)):
            ax.text(j, i, f"{cv[i, j]:.2f}", ha="center", va="center", fontsize=8)
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


def plot_tearsheet(
    returns: pd.Series,
    title: str = "Strategy",
    benchmark: dict[str, pd.Series] | None = None,
    rolling_window: int = 126,
) -> Figure:
    """Equity, drawdown and rolling Sharpe on one page.

    ``benchmark`` maps label -> daily return series overlaid on the equity panel.
    The equity axis switches to log scale only when growth spans more than 2.5x.
    Rolling Sharpe is blanked where the strategy was flat for most of the window,
    since a handful of non-zero days produces meaningless spikes.
    """
    r = returns.fillna(0.0)
    eq = (1.0 + r).cumprod()
    dd = eq / eq.cummax() - 1.0
    roll = r.rolling(rolling_window)
    active = (r != 0).rolling(rolling_window).mean() >= 0.5
    roll_sr = (roll.mean() / roll.std(ddof=0) * np.sqrt(252)).where(active)

    fig = Figure(figsize=(11, 8))
    gs = fig.add_gridspec(3, 1, height_ratios=[2.2, 1, 1], hspace=0.12)
    ax_eq = fig.add_subplot(gs[0])
    ax_dd = fig.add_subplot(gs[1], sharex=ax_eq)
    ax_sr = fig.add_subplot(gs[2], sharex=ax_eq)

    curves = [eq]
    ax_eq.plot(eq.index, eq.to_numpy(), color=STRATEGY, linewidth=1.4, label=title)
    palette = [BENCH, "#c9a227", "#7d3c98"]
    for i, (label, br) in enumerate((benchmark or {}).items()):
        beq = (1.0 + br.reindex(eq.index).fillna(0.0)).cumprod()
        curves.append(beq)
        ax_eq.plot(
            beq.index, beq.to_numpy(), color=palette[i % len(palette)], linewidth=1.0, label=label
        )
    lo = min(float(c.min()) for c in curves)
    hi = max(float(c.max()) for c in curves)
    log_scale = lo > 0 and hi / lo > 2.5
    if log_scale:
        ax_eq.set_yscale("log")
    ax_eq.yaxis.set_major_formatter(lambda v, _: f"{v:.2f}")
    ax_eq.yaxis.set_minor_formatter(lambda v, _: "")
    ax_eq.axhline(1.0, color="black", linewidth=0.5, alpha=0.6)
    if benchmark:
        ax_eq.legend(frameon=False, loc="upper left")
    _style(ax_eq, title, "Growth of $1" + (" (log)" if log_scale else ""))

    ax_dd.fill_between(dd.index, dd.to_numpy(), 0, color=LOSS, alpha=0.45, linewidth=0)
    _percent_axis(ax_dd)
    _style(ax_dd, None, "Drawdown")

    ax_sr.plot(roll_sr.index, roll_sr.to_numpy(), color=STRATEGY, linewidth=0.9)
    ax_sr.axhline(0, color="black", linewidth=0.6)
    _style(ax_sr, None, f"Rolling {rolling_window}d Sharpe")

    for ax in (ax_eq, ax_dd):
        for lbl in ax.get_xticklabels():
            lbl.set_visible(False)
    fig.subplots_adjust(left=0.08, right=0.98, top=0.95, bottom=0.06)
    return fig


def plot_heatmap(
    table: pd.DataFrame,
    title: str,
    fmt: str = "{:.2f}",
    cmap: str = "RdBu",
    center: float = 0.0,
    highlight: tuple[Any, Any] | None = None,
) -> Figure:
    """Annotated heatmap of a 2-D table (rows x columns), diverging around ``center``."""
    vals = table.to_numpy(dtype=float)
    span = float(np.nanmax(np.abs(vals - center))) or 1.0
    fig = Figure(figsize=(1.1 * table.shape[1] + 2.5, 0.6 * table.shape[0] + 1.8))
    ax = fig.subplots()
    im = ax.imshow(vals, cmap=cmap, vmin=center - span, vmax=center + span, aspect="auto")
    fig.colorbar(im, ax=ax, shrink=0.85)
    ax.set_xticks(range(table.shape[1]))
    ax.set_xticklabels([str(c) for c in table.columns])
    ax.set_yticks(range(table.shape[0]))
    ax.set_yticklabels([str(i) for i in table.index])
    ax.set_xlabel(str(table.columns.name or ""))
    ax.set_ylabel(str(table.index.name or ""))
    for i in range(table.shape[0]):
        for j in range(table.shape[1]):
            v = vals[i, j]
            if np.isfinite(v):
                dark = abs(v - center) > 0.6 * span
                ax.text(
                    j,
                    i,
                    fmt.format(v),
                    ha="center",
                    va="center",
                    fontsize=9,
                    color="white" if dark else "black",
                )
    if highlight is not None:
        i = list(table.index).index(highlight[0])
        j = list(table.columns).index(highlight[1])
        ax.add_patch(_rect(j - 0.5, i - 0.5))
    ax.set_title(title, loc="left", fontsize=11, fontweight="bold")
    fig.tight_layout()
    return fig


# Fixed categorical order (validated for colour-vision deficiency, light surface).
# Slots 3-4 are below 3:1 contrast, so multi-series charts direct-label their lines.
SERIES = ("#2a78d6", "#eb6834", "#1baf7a", "#eda100")


def _end_labels(ax, x: float, ys: dict[str, float], colors: dict[str, str]) -> None:
    """Direct labels at the right end of lines, nudged apart so they don't collide."""
    lo, hi = ax.get_ylim()
    gap = 0.045 * (hi - lo)
    placed: list[float] = []
    for name, y in sorted(ys.items(), key=lambda kv: kv[1]):
        yy = y if not placed else max(y, placed[-1] + gap)
        placed.append(yy)
        ax.annotate(
            name,
            xy=(x, y),
            xytext=(8, (yy - y) / (hi - lo) * ax.bbox.height * 0.72),
            textcoords="offset points",
            va="center",
            fontsize=9,
            color="#52514e",
        )
        ax.plot([x], [y], "o", color=colors[name], markersize=4)


def plot_cost_curve(
    curve: pd.DataFrame,
    title: str = "Net Sharpe vs trading cost",
    mark_cost: float | None = 5.0,
    mark_label: str = "paper's assumption",
) -> Figure:
    """Net Sharpe (y) against one-way cost in bps (x), one line per column."""
    fig = Figure(figsize=(10, 4.8))
    ax = fig.subplots()
    colors = {c: SERIES[i % len(SERIES)] for i, c in enumerate(curve.columns)}
    x = curve.index.to_numpy(dtype=float)
    for c in curve.columns:
        ax.plot(
            x, curve[c].to_numpy(), color=colors[c], linewidth=2, label=c, marker="o", markersize=4
        )
    ax.axhline(0, color="black", linewidth=0.7)
    if mark_cost is not None:
        ax.axvline(mark_cost, color="#9a9a9a", linewidth=1, linestyle="--")
        ax.annotate(
            mark_label,
            xy=(mark_cost, 1.0),
            xycoords=("data", "axes fraction"),
            xytext=(4, -12),
            textcoords="offset points",
            fontsize=9,
            color="#52514e",
        )
    ax.set_xlim(x.min(), x.max() * 1.42)  # room for the end labels
    ax.set_xticks([t for t in ax.get_xticks() if x.min() <= t <= x.max()])
    _style(ax, title, "Annualised net Sharpe")
    ax.set_xlabel("One-way trading cost (bps)")
    _end_labels(ax, float(x.max()), {c: float(curve[c].iloc[-1]) for c in curve.columns}, colors)
    ax.legend(frameon=False, loc="upper right", fontsize=9)
    fig.tight_layout()
    return fig


def plot_ranking(
    values: pd.Series,
    title: str,
    highlight: str | None = None,
    xlabel: str = "Annualised net Sharpe",
) -> Figure:
    """Horizontal bars, best at the top; ``highlight`` (e.g. the selected variant) in colour."""
    v = values.sort_values()
    fig = Figure(figsize=(10, 0.42 * len(v) + 1.4))
    ax = fig.subplots()
    colors = [SERIES[0] if k == highlight else BENCH for k in v.index]
    ax.barh(range(len(v)), v.to_numpy(), color=colors, height=0.62)
    ax.set_yticks(range(len(v)))
    ax.set_yticklabels([str(k) for k in v.index], fontsize=9)
    ax.axvline(0, color="black", linewidth=0.7)
    for i, x in enumerate(v.to_numpy()):
        ax.annotate(
            f"{x:.2f}",
            xy=(x, i),
            xytext=(4 if x >= 0 else -4, 0),
            textcoords="offset points",
            ha="left" if x >= 0 else "right",
            va="center",
            fontsize=8,
            color="#52514e",
        )
    _style(ax, title)
    ax.set_xlabel(xlabel)
    ax.grid(True, axis="x", alpha=0.25, linewidth=0.6)
    ax.grid(False, axis="y")
    lo, hi = float(min(v.min(), 0.0)), float(max(v.max(), 0.0))
    pad = 0.15 * (hi - lo or 1.0)
    ax.set_xlim(lo - pad, hi + pad)
    fig.tight_layout()
    return fig


def plot_capacity(table: pd.DataFrame, title: str) -> Figure:
    """Net Sharpe (y) against capital (x, log scale), one line per column."""
    fig = Figure(figsize=(10, 4.4))
    ax = fig.subplots()
    x = table.index.to_numpy(dtype=float)
    for i, c in enumerate(table.columns):
        ax.plot(
            x,
            table[c].to_numpy(),
            color=SERIES[i % len(SERIES)],
            linewidth=2,
            marker="o",
            markersize=4,
            label=str(c),
        )
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([_money(v) for v in x])
    ax.minorticks_off()
    _style(ax, title, "Annualised net Sharpe")
    ax.set_xlabel("Capital deployed")
    ax.legend(frameon=False, fontsize=9)
    fig.tight_layout()
    return fig


def plot_live_tracking(daily: pd.DataFrame, title: str) -> Figure:
    """Cumulative realised (paper account) against predicted (backtest) return."""
    fig = Figure(figsize=(10, 4.4))
    ax = fig.subplots()
    for i, c in enumerate(["predicted", "realised"]):
        if c in daily and daily[c].notna().any():
            cum = (1 + daily[c].fillna(0.0)).cumprod() - 1
            ax.plot(cum.index, cum.to_numpy(), color=SERIES[i], linewidth=2, label=c)
    ax.axhline(0, color="black", linewidth=0.7)
    _percent_axis(ax)
    _style(ax, title, "Cumulative net return")
    ax.legend(frameon=False, fontsize=9)
    fig.autofmt_xdate()
    fig.tight_layout()
    return fig


def _money(v: float) -> str:
    for unit, div in (("bn", 1e9), ("m", 1e6), ("k", 1e3)):
        if v >= div:
            return f"${v / div:g}{unit}"
    return f"${v:g}"


def plot_yearly_sharpe(yearly: pd.DataFrame, title: str = "Sharpe ratio by year") -> Figure:
    """Grouped bars: gross (before costs) and net Sharpe per calendar year."""
    fig = Figure(figsize=(10, 4.2))
    ax = fig.subplots()
    years = yearly.index.to_numpy()
    w = 0.38
    ax.bar(years - w / 2 - 0.01, yearly["gross_sharpe"], width=w, color=BENCH, label="before costs")
    ax.bar(
        years + w / 2 + 0.01, yearly["net_sharpe"], width=w, color=SERIES[0], label="after costs"
    )
    ax.axhline(0, color="black", linewidth=0.7)
    ax.set_xticks(years)
    ax.set_xticklabels([str(y) for y in years], rotation=45, fontsize=8)
    ax.legend(frameon=False, loc="lower left", fontsize=9)
    _style(ax, title, "Annualised Sharpe")
    fig.tight_layout()
    return fig


def plot_scaled_cumulative(
    series: dict[str, pd.Series],
    title: str,
    target_vol: float = 0.10,
    scale_on: str | None = None,
) -> Figure:
    """Cumulative return of several daily series, all levered by one common factor
    so that ``scale_on`` (default: the first series) has ``target_vol`` ex post.
    Leverage does not change a Sharpe ratio; it only makes small books readable."""
    key = scale_on or next(iter(series))
    lev = target_vol / (series[key].std() * np.sqrt(252))
    fig = Figure(figsize=(10, 4.6))
    ax = fig.subplots()
    colors = {n: (BENCH if i == 0 else SERIES[(i - 1) % len(SERIES)]) for i, n in enumerate(series)}
    ends = {}
    for n, r in series.items():
        cum = (lev * r.fillna(0.0)).cumsum()
        ax.plot(
            cum.index, cum.to_numpy(), color=colors[n], linewidth=2 if n != key else 1.6, label=n
        )
        ends[n] = float(cum.iloc[-1])
    ax.axhline(0, color="black", linewidth=0.6)
    _percent_axis(ax)
    _style(ax, title, f"Sum of daily returns, {target_vol:.0%}-vol book")
    first, last = next(iter(series.values())).index[[0, -1]]
    ax.set_xlim(right=last + (last - first) * 0.2)
    import matplotlib.dates as mdates

    # set_xticks widens the view to include every tick, so keep only visible ones
    left = ax.get_xlim()[0]
    ax.set_xticks([t for t in ax.get_xticks() if left <= t <= mdates.date2num(last)])
    ax.xaxis.set_major_formatter(mdates.DateFormatter("%Y"))
    _end_labels(ax, last, ends, colors)
    ax.legend(frameon=False, loc="upper left", fontsize=9)
    fig.tight_layout()
    return fig


def plot_universe_coverage(coverage: pd.DataFrame, title: str) -> Figure:
    """Reconstructed index members vs members that still have free price history."""
    yearly = coverage[["members", "with_data"]].resample("YE").mean()
    fig = Figure(figsize=(10, 3.8))
    ax = fig.subplots()
    x = yearly.index.year
    ax.fill_between(x, yearly["with_data"], yearly["members"], color=LOSS, alpha=0.18, linewidth=0)
    ax.plot(x, yearly["members"], color=BENCH, linewidth=2, label="index members (reconstructed)")
    ax.plot(
        x, yearly["with_data"], color=SERIES[0], linewidth=2, label="members with Yahoo history"
    )
    picks = {0: "left", len(x) // 2: "center", len(x) - 1: "right"}
    for k, ha in picks.items():
        m, d = float(yearly["members"].iloc[k]), float(yearly["with_data"].iloc[k])
        ax.annotate(
            f"{1 - d / m:.0%} of members missing",
            xy=(x[k], d),
            xytext=(0, -16),
            textcoords="offset points",
            ha=ha,
            fontsize=8,
            color="#52514e",
        )
    ax.set_ylim(0, max(520, float(yearly["members"].max()) * 1.05))
    ax.legend(frameon=False, loc="lower right", fontsize=9)
    _style(ax, title, "Stocks (yearly average)")
    fig.tight_layout()
    return fig


def _rect(x: float, y: float):
    from matplotlib.patches import Rectangle

    return Rectangle((x, y), 1, 1, fill=False, edgecolor="black", linewidth=2.0)


def save_figure(fig: Figure, path: str | Path, dpi: int = 150) -> None:
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=dpi, bbox_inches="tight")
