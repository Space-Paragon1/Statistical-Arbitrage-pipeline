from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from matplotlib.figure import Figure

from sarb.viz.charts import (
    plot_correlation_heatmap,
    plot_drawdown,
    plot_equity_curve,
    plot_rolling_beta,
    plot_spread,
    plot_tearsheet,
    plot_zscore,
    save_figure,
)


def test_plot_equity_curve(synthetic_prices):
    eq = (1 + synthetic_prices["Y"].pct_change().fillna(0)).cumprod()
    fig = plot_equity_curve(eq)
    assert isinstance(fig, Figure)


def test_plot_equity_curve_with_benchmark(synthetic_prices):
    eq = (1 + synthetic_prices["Y"].pct_change().fillna(0)).cumprod()
    bm = (1 + synthetic_prices["X"].pct_change().fillna(0)).cumprod()
    fig = plot_equity_curve(eq, benchmark=bm)
    assert isinstance(fig, Figure)


def test_plot_drawdown(synthetic_prices):
    eq = (1 + synthetic_prices["Y"].pct_change().fillna(0)).cumprod()
    fig = plot_drawdown(eq)
    assert isinstance(fig, Figure)


def test_plot_spread(synthetic_prices):
    spread = synthetic_prices["Y"] - 1.2 * synthetic_prices["X"]
    z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
    fig = plot_spread(spread, z)
    assert isinstance(fig, Figure)


def test_plot_zscore(synthetic_prices):
    spread = synthetic_prices["Y"] - 1.2 * synthetic_prices["X"]
    z = (spread - spread.rolling(60).mean()) / spread.rolling(60).std()
    fig = plot_zscore(z)
    assert isinstance(fig, Figure)


def test_plot_rolling_beta():
    rng = np.random.default_rng(42)
    beta = pd.Series(
        1.2 + np.cumsum(rng.normal(0, 0.01, 200)), index=pd.bdate_range("2020-01-01", periods=200)
    )
    fig = plot_rolling_beta(beta)
    assert isinstance(fig, Figure)


def test_plot_correlation_heatmap(synthetic_returns):
    fig = plot_correlation_heatmap(synthetic_returns)
    assert isinstance(fig, Figure)


def test_save_figure(tmp_path, synthetic_prices):
    eq = (1 + synthetic_prices["Y"].pct_change().fillna(0)).cumprod()
    fig = plot_equity_curve(eq)
    path = str(tmp_path / "test.png")
    save_figure(fig, path)
    assert (tmp_path / "test.png").exists()


def test_tearsheet_drawdown_labels_keep_half_percents():
    # A fixed "{:.0%}" format labelled ticks at -2.5% and -7.5% as "-2%" and "-8%".
    r = pd.Series(
        np.r_[np.full(60, 0.001), np.full(110, -0.001), np.full(60, 0.001)],
        index=pd.bdate_range("2022-01-03", periods=230),
    )
    ax_dd = plot_tearsheet(r).axes[1]
    assert ax_dd.get_ylabel() == "Drawdown"
    ticks = [-0.1, -0.075, -0.05, -0.025, 0.0]
    ax_dd.set_yticks(ticks)
    labels = ax_dd.yaxis.get_major_formatter().format_ticks(ticks)
    parsed = [float(s.replace("\N{MINUS SIGN}", "-").rstrip("%")) / 100 for s in labels]
    assert parsed == pytest.approx(ticks)
