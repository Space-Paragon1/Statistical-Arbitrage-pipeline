"""Data behind the dashboard, kept free of Streamlit so it can be tested directly.

Three sources, none of which needs Yahoo or an API key: simulated price pairs, the
PCA study's committed result files, and the paper account's run records.
"""

from __future__ import annotations

import io
import json
import tarfile
import urllib.request
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from sarb.backtest.walkforward import walkforward_pairs_backtest
from sarb.metrics.performance import performance_summary, trade_statistics

ROOT = Path(__file__).resolve().parents[1]
FIGURES = ROOT / "docs" / "figures"
SNAPSHOT = Path(__file__).resolve().parent / "paper_runs_snapshot.csv"

REPO = "Space-Paragon1/Statistical-Arbitrage-pipeline"
STATE_BRANCH = "paper-trading-state"
RUNS_DIR = "sim/var55_entry_volume_band05/runs/"
ARCHIVE_URL = f"https://codeload.github.com/{REPO}/tar.gz/refs/heads/{STATE_BRANCH}"

TRAIN_LOOKBACK = 504
SCENARIOS = {
    "Prices stay linked": "The two prices keep returning to a common relationship.",
    "Link breaks halfway": "The relationship holds, then stops halfway through.",
    "Never linked": "Two unrelated random walks. Any profit here is luck.",
}
VARIANTS = {
    "paper_k15": "Paper's 15 factors",
    "paper_var55": "55% of variance",
    "k15_entry_hedge": "15 factors, fixed hedge",
    "var55_entry_hedge": "55% of variance, fixed hedge",
}


# --------------------------------------------------------------------------- pairs
def simulate_pair(scenario: str, seed: int, n: int = 2500) -> pd.DataFrame:
    """Simulated daily prices for a pair (Y, X); the scenario sets the spread's behaviour."""
    if scenario not in SCENARIOS:
        raise ValueError(f"unknown scenario {scenario!r}")
    rng = np.random.default_rng(seed)
    log_x = np.cumsum(rng.normal(0.0002, 0.011, n))
    shocks = rng.normal(0.0, 0.006, n)
    phi = np.full(n, 0.95)  # half-life of about 13 days
    if scenario == "Link breaks halfway":
        phi[n // 2 :] = 1.0
    spread = np.zeros(n)
    for t in range(1, n):
        spread[t] = phi[t] * spread[t - 1] + shocks[t]
    if scenario == "Never linked":
        log_y = np.cumsum(rng.normal(0.0002, 0.011, n))
    else:
        log_y = 0.9 * log_x + spread
    return pd.DataFrame(
        {"Y": 60.0 * np.exp(log_y), "X": 100.0 * np.exp(log_x)},
        index=pd.bdate_range("2015-01-01", periods=n, name="date"),
    )


def run_pair(
    prices: pd.DataFrame,
    entry_z: float,
    exit_z: float,
    cost_bps: float,
    hedge: str,
    z_lookback: int = 60,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """The project's own walk-forward backtest, reported after the first training window."""
    bt = walkforward_pairs_backtest(
        prices,
        "Y",
        "X",
        train_lookback=TRAIN_LOOKBACK,
        z_lookback=z_lookback,
        entry_z=entry_z,
        exit_z=exit_z,
        fee_bps=cost_bps,
        slippage_bps=0.0,
        hedge_method=hedge,
    ).iloc[TRAIN_LOOKBACK:]
    return bt, performance_summary(bt)


def trade_count(bt: pd.DataFrame) -> int:
    return int(trade_statistics(bt["pos"], bt["ret_net"])["n_trades"])


# --------------------------------------------------------------------------- PCA study
def cost_curve(period: str) -> pd.DataFrame:
    """Net Sharpe by one-way cost (index, bps) and variant; ``period`` like ``2010_2025``."""
    return pd.read_csv(FIGURES / f"pca_{period}_cost_curve.csv", index_col="cost_bps")


def sharpe_at(curve: pd.Series, cost_bps: float) -> float:
    """Net Sharpe at any cost, interpolated between the study's computed points."""
    return float(np.interp(cost_bps, curve.index.to_numpy(dtype=float), curve.to_numpy()))


def study_row(variant: str) -> pd.Series:
    """The 2010-2025 summary for a variant with next-open fills."""
    df = pd.read_csv(FIGURES / "pca_2010_2025_summary.csv")
    return df[(df["variant"] == variant) & (df["execution"] == "next_open")].iloc[0]


def yearly_sharpe() -> pd.DataFrame:
    return pd.read_csv(FIGURES / "pca_2010_2025_yearly.csv")


# --------------------------------------------------------------------------- paper account
def summarise_run(record: dict[str, Any]) -> dict[str, Any]:
    checks = record.get("risk", [])
    return {
        "date": record["decision_date"],
        "status": record["status"],
        "equity": float(record["equity"]),
        "orders": len(record.get("orders", [])),
        "long": int(record.get("n_long", 0)),
        "short": int(record.get("n_short", 0)),
        "eligible": int(record.get("n_eligible", 0)),
        "checks_passed": sum(bool(c["passed"]) for c in checks),
        "checks": len(checks),
    }


def runs_from_archive(blob: bytes) -> pd.DataFrame:
    """One row per run from a tarball of the state branch, read in memory."""
    rows = []
    with tarfile.open(fileobj=io.BytesIO(blob), mode="r:gz") as tar:
        for member in tar:
            if not (member.isfile() and member.name.endswith(".json")):
                continue
            if RUNS_DIR not in member.name:
                continue
            handle = tar.extractfile(member)
            if handle is not None:
                rows.append(summarise_run(json.load(handle)))
    if not rows:
        raise ValueError("no paper-trading runs in the archive")
    return _tidy(pd.DataFrame(rows))


def _tidy(df: pd.DataFrame) -> pd.DataFrame:
    df["date"] = pd.to_datetime(df["date"])
    return df.sort_values("date").reset_index(drop=True)


def _download(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=10) as resp:
        return resp.read()


def load_paper_runs(fetch: Callable[[str], bytes] = _download) -> tuple[pd.DataFrame, bool]:
    """Paper-account runs and whether they are live; falls back to the committed snapshot."""
    try:
        return runs_from_archive(fetch(ARCHIVE_URL)), True
    except (OSError, ValueError, KeyError, TypeError, tarfile.TarError, EOFError):
        return _tidy(pd.read_csv(SNAPSHOT)), False


if __name__ == "__main__":  # refresh the snapshot: python app/demo_data.py (with src installed)
    runs_from_archive(_download(ARCHIVE_URL)).to_csv(SNAPSHOT, index=False)
