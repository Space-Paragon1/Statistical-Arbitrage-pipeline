"""The public dashboard: its data layer, and every tab rendered headlessly."""

from __future__ import annotations

import io
import json
import sys
import tarfile
from pathlib import Path

import pytest

APP = Path(__file__).resolve().parents[1] / "app"
sys.path.insert(0, str(APP))

import demo_data as dd


def _archive(records: list[dict], folder: str = dd.RUNS_DIR) -> bytes:
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w:gz") as tar:
        for r in records:
            body = json.dumps(r).encode()
            info = tarfile.TarInfo(f"repo-branch/{folder}{r['decision_date']}.json")
            info.size = len(body)
            tar.addfile(info, io.BytesIO(body))
    return buf.getvalue()


def _record(date: str, equity: float) -> dict:
    return {
        "decision_date": date,
        "status": "submitted",
        "equity": equity,
        "orders": [{}, {}],
        "n_long": 3,
        "n_short": 2,
        "n_eligible": 10,
        "risk": [{"passed": True}, {"passed": False}],
    }


def test_linked_pairs_earn_and_broken_links_do_not() -> None:
    def median_sharpe(scenario: str) -> float:
        runs = [
            dd.run_pair(dd.simulate_pair(scenario, s), 2.0, 0.5, 1.5, "ols")[1]["sharpe"]
            for s in range(15)
        ]
        return sorted(runs)[len(runs) // 2]

    linked = median_sharpe("Prices stay linked")
    assert linked > 0.5
    assert linked > median_sharpe("Link breaks halfway")
    assert abs(median_sharpe("Never linked")) < 0.5


def test_costs_reduce_the_pair_result() -> None:
    px = dd.simulate_pair("Prices stay linked", 7)
    assert (
        dd.run_pair(px, 2.0, 0.5, 0.0, "ols")[1]["sharpe"]
        > dd.run_pair(px, 2.0, 0.5, 20.0, "ols")[1]["sharpe"]
    )


@pytest.mark.parametrize("variant", list(dd.VARIANTS))
def test_cost_curve_crosses_zero_at_the_reported_break_even(variant: str) -> None:
    curve = dd.cost_curve("2010_2025")[variant]
    assert dd.sharpe_at(curve, dd.study_row(variant)["break_even_bps"]) == pytest.approx(
        0, abs=0.02
    )


def test_archive_keeps_only_this_strategys_runs_in_date_order() -> None:
    blob = _archive([_record("2026-12-07", 1_000_245.0), _record("2026-12-04", 1_000_000.0)])
    runs, live = dd.load_paper_runs(lambda _url: blob)
    assert live
    assert runs["equity"].tolist() == [1_000_000.0, 1_000_245.0]
    assert runs.loc[0, ["orders", "checks_passed", "checks"]].tolist() == [2, 1, 2]
    with pytest.raises(ValueError, match="no paper-trading runs"):
        dd.runs_from_archive(_archive([_record("2026-12-04", 1.0)], "dry-run/x/runs/"))


def _offline(_url: str) -> bytes:
    raise OSError("offline")


@pytest.mark.parametrize("fetch", [_offline, lambda _url: b"not a tarball"])
def test_falls_back_to_the_snapshot(fetch) -> None:
    runs, live = dd.load_paper_runs(fetch)
    assert not live
    assert len(runs) >= 11
    assert runs["date"].is_monotonic_increasing


def test_every_tab_renders_and_responds(monkeypatch: pytest.MonkeyPatch) -> None:
    testing = pytest.importorskip("streamlit.testing.v1")
    monkeypatch.setattr(dd, "_download", _offline)
    monkeypatch.setattr(dd.load_paper_runs, "__defaults__", (_offline,))
    app = testing.AppTest.from_file(str(APP / "streamlit_app.py"), default_timeout=60).run()
    assert not app.exception
    assert len(app.tabs) == 3
    assert any("saved copy" in w.value for w in app.warning)

    before = {m.label: m.value for m in app.metric}
    app.slider[2].set_value(20.0)  # pairs cost
    app.slider[3].set_value(0.0)  # PCA cost
    app.radio[0].set_value("kalman")
    app.run()
    assert not app.exception
    after = {m.label: m.value for m in app.metric}
    assert before["Sharpe at 5.0 bps, 2010–2025"] == "-1.54"
    assert after["Sharpe at 0.0 bps, 2010–2025"] == "0.51"
    assert before["Sharpe after costs"] != after["Sharpe after costs"]
