from __future__ import annotations

import pandas as pd

from sarb.data.ingest import load_csv_prices


def test_load_csv_prices(tmp_path):
    # Write two temporary CSV files
    dates = pd.bdate_range("2020-01-01", periods=50)
    for tkr, base in [("A", 100), ("B", 50)]:
        df = pd.DataFrame({"Date": dates, "Adj Close": [base + i for i in range(50)]})
        df.to_csv(tmp_path / f"{tkr}.csv", index=False)

    paths = {"A": str(tmp_path / "A.csv"), "B": str(tmp_path / "B.csv")}
    px = load_csv_prices(paths, date_col="Date", price_col="Adj Close")

    assert isinstance(px, pd.DataFrame)
    assert list(px.columns) == ["A", "B"]
    assert len(px) == 50
    assert px.isna().sum().sum() == 0


def test_yfinance_loader_caches_and_validates(tmp_path, monkeypatch):
    import sys
    import types

    import pytest

    from sarb.data.ingest import load_yfinance_prices

    dates = pd.bdate_range("2020-01-01", periods=5)
    calls = []

    def fake_download(tickers, **kw):
        calls.append(tickers)
        cols = pd.MultiIndex.from_product([["Adj Close", "Close"], tickers])
        data = [[10.0 + i] * len(cols) for i in range(5)]
        df = pd.DataFrame(data, index=dates, columns=cols)
        df.iloc[2, 0] = float("nan")  # short gap -> forward-filled
        return df

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    px = load_yfinance_prices(["A", "B"], "2020-01-01", "2020-01-10", cache_dir=tmp_path)
    assert list(px.columns) == ["A", "B"]
    assert px.isna().sum().sum() == 0
    assert px.loc[dates[2], "A"] == px.loc[dates[1], "A"]

    again = load_yfinance_prices(["A", "B"], "2020-01-01", "2020-01-10", cache_dir=tmp_path)
    assert len(calls) == 1, "second call should hit the cache"
    pd.testing.assert_frame_equal(px, again, check_freq=False)

    monkeypatch.setitem(
        sys.modules, "yfinance", types.SimpleNamespace(download=lambda *a, **k: pd.DataFrame())
    )
    with pytest.raises(RuntimeError, match="no data"):
        load_yfinance_prices(["Z"], "2020-01-01", "2020-01-10", cache_dir=None)


def test_panel_loader_adjusts_opens_retries_and_reports_missing(tmp_path, monkeypatch):
    import sys
    import types

    import numpy as np

    from sarb.data.ingest import load_yfinance_panel

    dates = pd.bdate_range("2020-01-01", periods=6)
    calls: list[list[str]] = []
    flaky = {"B": 1}  # B fails on the first attempt only; DEAD never has data

    def fake_download(tickers, **kw):
        calls.append(list(tickers))
        fields = ["Adj Close", "Close", "Open", "Volume"]
        cols = pd.MultiIndex.from_product([fields, tickers])
        df = pd.DataFrame(np.nan, index=dates, columns=cols)
        for t in tickers:
            if t == "DEAD" or flaky.get(t, 0) > 0:
                flaky[t] = flaky.get(t, 0) - 1
                continue
            df[("Close", t)] = 100.0
            df[("Adj Close", t)] = 50.0  # adjustment factor 0.5
            df[("Open", t)] = 102.0
            df[("Volume", t)] = 1000.0
        return df

    monkeypatch.setitem(sys.modules, "yfinance", types.SimpleNamespace(download=fake_download))
    panel = load_yfinance_panel(
        ["A", "B", "DEAD"], "2020-01-01", "2020-01-10", cache_dir=tmp_path, retry_pause=0.0
    )
    assert list(panel.close.columns) == ["A", "B"]
    assert panel.missing == ("DEAD",)
    assert calls[0] == ["A", "B", "DEAD"] and set(calls[1]) <= {"B", "DEAD"}
    np.testing.assert_allclose(panel.open.to_numpy(), 51.0)  # open on the adjusted basis
    np.testing.assert_allclose(panel.dollar_volume.to_numpy(), 100_000.0)  # unadjusted
    assert (panel.returns().iloc[1:] == 0).all().all()

    n = len(calls)
    again = load_yfinance_panel(["DEAD", "B", "A"], "2020-01-01", "2020-01-10", cache_dir=tmp_path)
    assert len(calls) == n, "second call should hit the cache"
    pd.testing.assert_frame_equal(panel.close, again.close, check_freq=False)
