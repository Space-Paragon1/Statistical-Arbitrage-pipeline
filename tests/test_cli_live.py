"""`sarb live run` and `sarb live report` on a frozen synthetic dataset (no network)."""

from __future__ import annotations

import json
from datetime import datetime, timezone

import pandas as pd
import pytest

from sarb import cli
from sarb.cli import _last_session, main
from sarb.live.alpaca import opg_window_open
from test_pca_study import synthetic_market


@pytest.fixture(scope="module")
def panel_dir(tmp_path_factory):
    """A dataset in ``sarb pca --save-panel`` format, big enough for the real variants."""
    panel, membership = synthetic_market(n_stocks=60, n_days=330)
    d = tmp_path_factory.mktemp("panel")
    for name, frame in [
        ("close", panel.close),
        ("open", panel.open),
        ("dollar_volume", panel.dollar_volume),
        ("membership", membership.astype(int)),
    ]:
        frame.to_csv(d / f"{name}.csv.gz")
    return d, panel.close.index


def args(panel, state, *extra):
    return [
        "--panel-dir",
        str(panel),
        "--state-dir",
        str(state),
        "--capital",
        "1000000",
        "--max-name-weight",
        "0.2",
        "--max-order",
        "0.2",
        *extra,
    ]


def test_live_run_sim_then_report(panel_dir, tmp_path, capsys, monkeypatch):
    monkeypatch.delenv("SARB_KILL_SWITCH", raising=False)
    panel, index = panel_dir
    state = tmp_path / "state"
    for d in index[300:312]:
        assert (
            main(["live", "run", *args(panel, state), "--broker", "sim", "--as-of", str(d.date())])
            == 0
        )
    out = capsys.readouterr().out
    assert "status=submitted" in out and "record:" in out
    # A second run for the same day does nothing.
    assert (
        main(
            [
                "live",
                "run",
                *args(panel, state),
                "--broker",
                "sim",
                "--as-of",
                str(index[311].date()),
            ]
        )
        == 0
    )
    assert "already decided" in capsys.readouterr().out

    md = tmp_path / "summary.md"
    figs = tmp_path / "figs"
    assert (
        main(["live", "report", *args(panel, state), "--markdown", str(md), "--out", str(figs)])
        == 0
    )
    out = capsys.readouterr().out
    assert "tracking error (ann.)" in out and "days compared" in out
    assert "| tracking error (ann.) |" in md.read_text()
    assert (figs / "live_var55_entry_volume_band05_tracking.png").exists()
    daily = pd.read_csv(figs / "live_var55_entry_volume_band05_daily.csv", index_col=0)
    assert len(daily) == 11 and daily["realised"].notna().all()


def test_kill_switch_exits_non_zero(panel_dir, tmp_path, capsys, monkeypatch):
    panel, index = panel_dir
    monkeypatch.setenv("SARB_KILL_SWITCH", "1")
    code = main(["live", "run", *args(panel, tmp_path), "--as-of", str(index[305].date())])
    assert code == 2
    assert "BLOCKED: kill switch" in capsys.readouterr().out
    rec = json.loads((tmp_path / "runs" / f"{index[305].date()}.json").read_text())
    assert rec["status"] == "blocked" and not (tmp_path / "state.json").exists()


def test_report_needs_runs(panel_dir, tmp_path):
    panel, _ = panel_dir
    with pytest.raises(SystemExit, match="No run records"):
        main(["live", "report", *args(panel, tmp_path)])


def test_alpaca_refuses_outside_the_opening_auction_window(panel_dir, tmp_path, monkeypatch):
    panel, _ = panel_dir

    class Noon(datetime):
        @classmethod
        def now(cls, tz=None):
            return datetime(2025, 1, 2, 17, 0, tzinfo=timezone.utc)  # noon Eastern

    monkeypatch.setattr(cli, "datetime", Noon)
    with pytest.raises(SystemExit, match="7:00 pm to 9:28 am"):
        main(["live", "run", *args(panel, tmp_path), "--broker", "alpaca"])
    monkeypatch.delenv("ALPACA_API_KEY_ID", raising=False)
    with pytest.raises(ValueError, match="ALPACA_API_KEY_ID"):
        main(["live", "run", *args(panel, tmp_path), "--broker", "alpaca", "--ignore-window"])


def test_opg_window_and_last_session():
    et = lambda h, m: datetime(2025, 1, 2, h, m, tzinfo=timezone.utc)  # noqa: E731  (UTC = ET + 5h)
    assert opg_window_open(et(0, 30))  # 7:30 pm Eastern
    assert opg_window_open(et(14, 27))  # 9:27 am
    assert not opg_window_open(et(14, 28))  # 9:28 am
    assert not opg_window_open(et(23, 59))  # 6:59 pm
    with pytest.raises(ValueError, match="timezone"):
        opg_window_open(datetime(2025, 1, 2, 12))
    assert _last_session(et(21, 0)) == pd.Timestamp("2025-01-01")  # 4:00 pm: not closed yet
    assert _last_session(et(21, 30)) == pd.Timestamp("2025-01-02")  # 4:30 pm
