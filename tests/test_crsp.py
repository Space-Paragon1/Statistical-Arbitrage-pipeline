"""CRSP adapter: total-return index, delisting returns, membership, and a full study."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from sarb.backtest.engine import backtest_targets
from sarb.data.crsp import crsp_membership, load_crsp_daily, load_crsp_sp500
from sarb.research.pca_study import crsp_study_data, run_pca_study
from sarb.strategy.pca_residual import PCAConfig

DAYS = [20200102, 20200103, 20200106, 20200107, 20200108, 20200109, 20200110, 20200113]


def _rows():
    rows = []
    p1 = [10.0, 10.2, 10.1, 10.5, 10.4, 10.8, 11.0, 11.1]
    for i, d in enumerate(DAYS):
        ret = "" if i == 0 else f"{p1[i] / p1[i - 1] - 1:.10f}"
        if i == 3:
            ret = "C"  # letter code: the price change is used instead
        if i == 5:
            ret = f"{p1[i] / p1[i - 1] - 1 + 0.01:.10f}"  # a dividend: RET above price change
        prc = -p1[i] if i == 4 else p1[i]  # negative PRC = bid/ask midpoint
        rows.append(
            dict(
                PERMNO=10001,
                date=d,
                TICKER="AAA",
                PRC=prc,
                OPENPRC=p1[i] * 0.99,
                RET=ret,
                VOL=1000,
                DLRET="",
            )
        )
    p2 = [50.0, 51.0, 49.0, 48.0, 47.5]
    for i, d in enumerate(DAYS[:5]):
        rows.append(
            dict(
                PERMNO=10002,
                date=d,
                TICKER="BBB" if i < 3 else "BBX",
                PRC=p2[i],
                OPENPRC="",
                RET="" if i == 0 else f"{p2[i] / p2[i - 1] - 1:.10f}",
                VOL=500,
                DLRET="-0.3" if i == 4 else "",
            )
        )
    for i, d in enumerate(DAYS[3:]):  # lists on day 3
        rows.append(
            dict(
                PERMNO=10003,
                date=d,
                TICKER="CCC",
                PRC=20.0 + i,
                OPENPRC=20.0 + i,
                RET="" if i == 0 else f"{(20.0 + i) / (19.0 + i) - 1:.10f}",
                VOL=10,
                DLRET="",
            )
        )
    return pd.DataFrame(rows)


def test_total_return_index_and_open_basis():
    panel, tickers = load_crsp_daily(_rows())
    assert list(panel.close.columns) == ["P10001", "P10002", "P10003"]
    assert tickers == {"P10001": "AAA", "P10002": "BBX", "P10003": "CCC"}
    r = panel.returns()["P10001"]
    p1 = np.array([10.0, 10.2, 10.1, 10.5, 10.4, 10.8, 11.0, 11.1])
    expected = p1[1:] / p1[:-1] - 1
    expected[4] += 0.01  # day 5 carries the dividend
    np.testing.assert_allclose(r.iloc[1:], expected, atol=1e-9)  # RET written to 1e-10
    assert panel.close["P10001"].iloc[0] == 10.0
    ratio = panel.open["P10001"] / panel.close["P10001"]
    np.testing.assert_allclose(ratio, 0.99)
    assert panel.dollar_volume["P10001"].iloc[4] == pytest.approx(10.4 * 1000)
    assert panel.close["P10003"].iloc[:3].isna().all() and panel.close["P10003"].iloc[3] == 20.0


def test_delisting_return_is_an_overnight_bar_after_the_last_price():
    panel, _ = load_crsp_daily(_rows())
    c, o = panel.close["P10002"], panel.open["P10002"]
    assert c.iloc[5] == pytest.approx(c.iloc[4] * 0.7)  # DLRET -30% on the next day
    assert o.iloc[5] == c.iloc[5]  # all of it overnight
    assert c.iloc[6:].isna().all() and o.iloc[6:].isna().all()
    assert np.isnan(panel.dollar_volume["P10002"].iloc[5])
    # Missing OPENPRC: no overnight move.
    assert o.iloc[2] == c.iloc[1]


def test_date_filters_and_required_columns():
    panel, _ = load_crsp_daily(_rows(), start="2020-01-06", end="2020-01-09")
    assert panel.close.index[0] == pd.Timestamp("2020-01-06")
    assert panel.close.index[-1] == pd.Timestamp("2020-01-09")
    with pytest.raises(ValueError, match="RET"):
        load_crsp_daily(_rows().drop(columns="RET"))


def test_membership_spells_in_both_formats():
    dates = pd.bdate_range("2020-01-01", "2020-01-31")
    old = pd.DataFrame(
        {"PERMNO": [1, 2], "start": ["20200106", "2020-01-01"], "ending": ["20200110", ""]}
    )
    new = pd.DataFrame(
        {
            "permno": [1, 2],
            "mbrstartdt": ["2020-01-06", "2020-01-01"],
            "mbrenddt": ["2020-01-10", None],
        }
    )
    for spells in (old, new):
        m = crsp_membership(load_crsp_sp500(spells), dates)
        assert m["P1"].sum() == 5 and m["P1"].loc["2020-01-06"] and not m["P1"].loc["2020-01-13"]
        assert m["P2"].all()  # no end date: still a member
    with pytest.raises(ValueError, match="start"):
        load_crsp_sp500(pd.DataFrame({"PERMNO": [1], "x": [1]}))
    with pytest.raises(ValueError, match="PERMNO"):
        load_crsp_sp500(pd.DataFrame({"start": ["2020-01-01"], "ending": ["2020-02-01"]}))


def _crsp_market(n_stocks: int = 30, n_days: int = 330, seed: int = 2):
    rng = np.random.default_rng(seed)
    f = rng.normal(0, 0.01, (n_days, 2))
    load = rng.normal(1.0, 0.3, (2, n_stocks))
    x = np.zeros((n_days, n_stocks))
    for t in range(1, n_days):
        x[t] = 0.85 * x[t - 1] + rng.normal(0, 0.01, n_stocks)
    r = f @ load + np.diff(np.vstack([np.zeros(n_stocks), x]), axis=0)
    dates = pd.bdate_range("2018-01-01", periods=n_days)
    price = 50 * np.exp(np.cumsum(r, axis=0))
    rows, spells = [], []
    for j in range(n_stocks):
        last = 250 if j == 0 else n_days  # stock 0 is taken over (DLRET +25%) on day 250
        for t in range(last):
            rows.append(
                dict(
                    PERMNO=100 + j,
                    date=dates[t].strftime("%Y%m%d"),
                    PRC=price[t, j],
                    OPENPRC=price[t, j],
                    RET="" if t == 0 else price[t, j] / price[t - 1, j] - 1,
                    VOL=1e6,
                    DLRET="0.25" if (j == 0 and t == last - 1) else "",
                )
            )
        spells.append(
            dict(
                PERMNO=100 + j,
                start="20180101",
                ending="" if j else dates[last - 1].strftime("%Y%m%d"),
            )
        )
    return pd.DataFrame(rows), pd.DataFrame(spells)


def test_study_runs_on_survivorship_free_data_with_a_delisting():
    daily, members = _crsp_market()
    data = crsp_study_data(daily, members, min_dollar_volume=1e6)
    assert data.on_missing == "liquidate"
    assert data.eligible["P100"].iloc[251:].eq(False).all()  # removed from the index
    cfg = {"k2": PCAConfig(corr_window=120, resid_window=40, n_factors=2, min_stocks=10)}
    study = run_pca_study(data, "2018-07-02", "2019-04-30", cfg, cost_bps=1.0)
    for bt in study.variants["k2"].backtests.values():
        assert bt[["ret_gross", "ret_net"]].notna().all().all()
    # A position held through the takeover earns the +25% delisting return, then is cash.
    close, open_ = data.panel.close, data.panel.open
    targets = pd.DataFrame(0.0, index=close.index, columns=close.columns)
    targets["P100"] = 0.5
    bt = backtest_targets(targets, close, open_, "next_open", on_missing="liquidate")
    day = close.index[250]  # the delisting bar
    assert bt.loc[day, "ret_gross"] == pytest.approx(0.5 * 0.25, rel=1e-9)
    assert (bt["gross_exposure"].iloc[252:] == 0).all()
    with pytest.raises(ValueError):
        backtest_targets(targets, close, open_, "next_open")
