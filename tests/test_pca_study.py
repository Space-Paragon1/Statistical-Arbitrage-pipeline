"""PCA study runner and ``sarb pca`` on a synthetic, offline market."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sarb.cli import main
from sarb.data.ingest import PricePanel
from sarb.research.pca_study import assemble_data, paper_style_costs, run_pca_study
from sarb.strategy.pca_residual import PCAConfig

SMALL = {
    "k3": PCAConfig(corr_window=120, resid_window=40, n_factors=3, min_stocks=20),
    "k3_entry": PCAConfig(
        corr_window=120, resid_window=40, n_factors=3, min_stocks=20, hedge_mode="entry"
    ),
}


def synthetic_market(n_stocks: int = 40, n_days: int = 400, seed: int = 11):
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.01, (n_days, 3))
    load = rng.normal(1.0, 0.4, (3, n_stocks)) * np.array([[1.0], [0.6], [0.4]])
    x = np.zeros((n_days, n_stocks))
    for t in range(1, n_days):
        x[t] = 0.85 * x[t - 1] + rng.normal(0, 0.008, n_stocks)
    r = f @ load + np.diff(np.vstack([np.zeros(n_stocks), x]), axis=0)
    idx = pd.bdate_range("2014-01-01", periods=n_days)
    cols = [f"S{i:02d}" for i in range(n_stocks)]
    close = pd.DataFrame(100 * np.exp(np.cumsum(r, axis=0)), index=idx, columns=cols)
    gap = pd.DataFrame(rng.normal(0, 0.003, close.shape), index=idx, columns=cols)
    open_ = (close.shift(1) * (1 + gap)).fillna(close)
    dv = pd.DataFrame(5e7, index=idx, columns=cols)
    membership = pd.DataFrame(True, index=idx, columns=[*cols, "DEAD"])  # DEAD: member, no data
    return PricePanel(close, open_, dv), membership


@pytest.fixture(scope="module")
def study():
    panel, membership = synthetic_market()
    data = assemble_data(panel, membership)
    return run_pca_study(data, "2014-09-01", "2015-07-31", SMALL, cost_bps=2.0, headline="k3")


def test_assemble_data_reports_missing_members():
    panel, membership = synthetic_market(n_days=50)
    data = assemble_data(panel, membership)
    assert "DEAD" not in data.membership.columns
    np.testing.assert_allclose(data.coverage["missing_frac"], 1 / 41)


def test_summary_covers_every_variant_and_execution(study):
    summ = study.summary()
    assert set(summ.index) == {(v, e) for v in SMALL for e in ("close", "next_open", "next_close")}
    assert (summ["ann_turnover"] > 0).all()
    assert (summ["net_sharpe"] < summ["gross_sharpe"]).all()


def test_cost_curve_starts_at_gross_and_falls(study):
    curve = study.cost_curve()
    gross = study.summary().xs("next_open", level="execution")["gross_sharpe"]
    np.testing.assert_allclose(curve.loc[0.0], gross[curve.columns])
    assert (curve.diff().dropna() < 0).all().all()


def test_paper_cost_accounting_is_cheaper_than_charging_every_trade(study):
    v = study.variants["k3"]
    assert 0 < v.paper_costs.sum() < v.backtests["close"]["costs"].sum()
    acct = study.cost_accounting()
    assert acct["full_costs"] < acct["paper_style_costs"] < acct["gross"]
    assert v.signals is not None
    np.testing.assert_allclose(
        paper_style_costs(v.signals, 2.0).iloc[1:].sum(), v.paper_costs.sum()
    )


def test_inference_and_deflation(study):
    inf = study.inference()
    assert inf["ci_low"] < inf["net_sharpe"] < inf["ci_high"]
    best, _sr, dsr = study.best_variant()
    assert best in SMALL and 0.0 <= dsr <= 1.0
    assert set(study.yearly().index) == {2014, 2015}


def test_cli_pca_offline(tmp_path, capsys):
    panel, membership = synthetic_market(n_stocks=60, n_days=520)
    d = tmp_path / "panel"
    d.mkdir()
    for name, frame in [
        ("close", panel.close),
        ("open", panel.open),
        ("dollar_volume", panel.dollar_volume),
        ("membership", membership.astype(int)),
    ]:
        frame.to_csv(d / f"{name}.csv.gz")
    out = tmp_path / "figs"
    rc = main(
        [
            "pca",
            "--panel-dir",
            str(d),
            "--start",
            "2015-01-01",
            "--end",
            "2015-12-31",
            "--variants",
            "paper_k15",
            "paper_var55",
            "--cost-bps",
            "2",
            "--out",
            str(out),
            "--label",
            "t",
        ]
    )
    assert rc == 0
    text = capsys.readouterr().out
    assert "Headline: paper_k15" in text and "deflated Sharpe" in text
    for f in [
        "t_cost_curve.png",
        "t_yearly.png",
        "t_cumulative.png",
        "t_coverage.png",
        "t_summary.csv",
    ]:
        assert (out / f).exists()
