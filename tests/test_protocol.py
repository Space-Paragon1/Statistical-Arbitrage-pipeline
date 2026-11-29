"""Pre-registered protocol runner, trial registry and `sarb pca-protocol`, offline."""

from __future__ import annotations

import json
from dataclasses import replace

import numpy as np
import pandas as pd
import pytest

from sarb.cli import main
from sarb.research.pca_protocol import RealisticCosts, run_protocol, select_candidate
from sarb.research.pca_study import PCAStudy, VariantResult, assemble_data
from sarb.research.registry import config_hash, count_trials, panel_fingerprint, record_trials
from sarb.strategy.pca_residual import PCAConfig
from test_pca_study import synthetic_market

SMALL = PCAConfig(corr_window=120, resid_window=40, n_factors=3, min_stocks=20)
CANDS = {
    "daily": SMALL,
    "entry": replace(SMALL, hedge_mode="entry"),
    "entry_band": replace(SMALL, hedge_mode="entry", no_trade_band=0.5),
}
DESIGN = ("2014-07-01", "2015-03-31")
HOLDOUT = ("2015-04-01", "2015-12-31")


@pytest.fixture(scope="module")
def protocol(tmp_path_factory):
    panel, membership = synthetic_market(n_stocks=40, n_days=520)
    data = assemble_data(panel, membership)
    reg = tmp_path_factory.mktemp("reg") / "trials.csv"
    res = run_protocol(
        data,
        registry=reg,
        candidates=CANDS,
        design=DESIGN,
        holdout=HOLDOUT,
        realistic=RealisticCosts(capitals=(1e6, 1e10)),
        n_boot=200,
    )
    return res, reg


def test_selection_follows_the_rule(protocol):
    res, _ = protocol
    assert res.selected == res.design_sharpes.idxmax()
    assert list(res.design_sharpes.index) == list(CANDS)
    assert set(res.holdout.variants) == {res.selected}  # the holdout runs one candidate


def test_registry_records_every_trial_in_order(protocol):
    res, reg = protocol
    log = pd.read_csv(reg)
    stages = log["study"].str.split(":").str[1].tolist()
    assert stages == ["design"] * 3 + ["holdout"] + ["posthoc"] * 2
    assert log.loc[3, "variant"] == res.selected
    assert set(log["data_fingerprint"]) == {res.fingerprint}
    assert count_trials(reg, "pca-protocol-v0.4:design") == 3


def test_verdict_applies_both_criteria(protocol):
    res, _ = protocol
    s = res.holdout_stats
    assert res.rescued == (s["ci_low"] > 0 and s["dsr"] > 0.95)
    assert s["n_trials"] == 3 and 0.0 <= s["dsr"] <= 1.0
    assert ("NOT RESCUED" in res.verdict()) != res.rescued


def test_posthoc_and_capacity_tables(protocol):
    res, _ = protocol
    assert list(res.posthoc.index) == list(CANDS)
    assert res.posthoc.loc[res.selected, "holdout_net_sharpe"] == pytest.approx(
        res.holdout_stats["net_sharpe"]
    )
    assert list(res.capacity.columns) == ["design", "holdout", "full"]
    # More capital, more impact per dollar: net Sharpe falls in every period.
    assert (res.capacity.loc[1e10] < res.capacity.loc[1e6]).all()


def _fake_study(returns: dict[str, pd.Series]) -> PCAStudy:
    idx = next(iter(returns.values())).index
    variants = {
        n: VariantResult(
            config=SMALL,
            backtests={"next_open": pd.DataFrame({"ret_net": r, "ret_gross": r})},
            paper_costs=pd.Series(0.0, index=idx),
            n_positions=pd.Series(0, index=idx),
            n_eligible=pd.Series(0, index=idx),
        )
        for n, r in returns.items()
    }
    return PCAStudy(idx[0], idx[-1], 5.0, variants, pd.DataFrame())


def test_ties_go_to_the_earlier_candidate():
    idx = pd.bdate_range("2020-01-01", periods=50)
    r = pd.Series(np.random.default_rng(1).normal(0.001, 0.01, 50), index=idx)
    study = _fake_study({"first": r, "second": r.copy(), "worse": r - 0.001})
    best, srs = select_candidate(study, ("first", "second", "worse"))
    assert best == "first" and srs["first"] == srs["second"]
    best, _ = select_candidate(study, ("second", "first", "worse"))
    assert best == "second"


def test_config_hash_and_fingerprint():
    assert config_hash(SMALL) == config_hash(replace(SMALL))
    assert config_hash(SMALL) != config_hash(replace(SMALL, no_trade_band=0.5))
    assert len(config_hash(SMALL)) == 12
    panel, _ = synthetic_market(n_stocks=5, n_days=30)
    fp = panel_fingerprint(panel)
    bumped = panel.close.copy()
    bumped.iloc[10, 2] *= 1.0001
    assert panel_fingerprint(replace(panel, close=bumped)) != fp
    assert panel_fingerprint(panel) == fp


def test_record_trials_appends_with_one_header(tmp_path, protocol):
    res, _ = protocol
    path = tmp_path / "log.csv"
    assert count_trials(path) == 0
    record_trials(path, "s", res.design, fingerprint="abc")
    record_trials(path, "s", res.design, fingerprint="abc")
    log = pd.read_csv(path)
    assert len(log) == 6 and count_trials(path) == 3 and count_trials(path, "other") == 0


def test_cli_protocol_offline(tmp_path, capsys):
    panel, membership = synthetic_market(n_stocks=60, n_days=700)
    d = tmp_path / "panel"
    d.mkdir()
    for name, frame in [
        ("close", panel.close),
        ("open", panel.open),
        ("dollar_volume", panel.dollar_volume),
        ("membership", membership.astype(int)),
    ]:
        frame.to_csv(d / f"{name}.csv.gz")
    out, reg = tmp_path / "out", tmp_path / "trials.csv"
    rc = main(
        [
            "pca-protocol",
            "--panel-dir", str(d),
            "--design-start", "2015-01-01",
            "--design-end", "2015-06-30",
            "--holdout-start", "2015-07-01",
            "--holdout-end", "2016-08-31",
            "--registry", str(reg),
            "--n-boot", "100",
            "--out", str(out),
            "--label", "t",
        ]
    )  # fmt: skip
    assert rc == 0
    text = capsys.readouterr().out
    assert "Selected by the protocol's rule" in text and "RESCUED" in text
    result = json.loads((out / "t_result.json").read_text())
    assert result["selected"] in result["design_net_sharpe"]
    assert len(pd.read_csv(reg)) == 10 + 1 + 9
    for f in ["t_design_ranking.png", "t_design_cost_curve.png", "t_holdout_yearly.png",
              "t_capacity.png", "t_design.csv", "t_posthoc.csv", "t_capacity.csv"]:  # fmt: skip
        assert (out / f).exists(), f
