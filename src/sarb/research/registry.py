"""Trial registry: an append-only log of every strategy variant evaluated.

A deflated Sharpe ratio is only as honest as the trial count fed into it. The
registry makes that count auditable: every study run appends one row per
variant, with a hash of the variant's full configuration and a fingerprint of
the data it ran on, so anyone can check how many distinct things were tried
before a result was reported.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from sarb.backtest.engine import break_even_cost_bps
from sarb.data.ingest import PricePanel
from sarb.metrics.performance import TRADING_DAYS, sharpe
from sarb.research.pca_study import PCAStudy
from sarb.strategy.pca_residual import PCAConfig

REGISTRY_COLUMNS = (
    "run_at",
    "study",
    "variant",
    "config_hash",
    "start",
    "end",
    "execution",
    "cost_bps",
    "net_sharpe",
    "gross_sharpe",
    "ann_turnover",
    "break_even_bps",
    "data_fingerprint",
)


def config_hash(config: PCAConfig) -> str:
    """Stable 12-character hash of every field of a configuration."""
    payload = json.dumps(asdict(config), sort_keys=True, default=str)
    return hashlib.sha256(payload.encode()).hexdigest()[:12]


def panel_fingerprint(panel: PricePanel) -> str:
    """SHA-256 (16 characters) of the prices, opens and dollar volumes, with labels."""
    h = hashlib.sha256()
    for frame in (panel.close, panel.open, panel.dollar_volume):
        h.update(",".join(map(str, frame.columns)).encode())
        h.update(pd.util.hash_pandas_object(frame, index=True).to_numpy().tobytes())
    return h.hexdigest()[:16]


def record_trials(
    path: str | Path,
    study_name: str,
    study: PCAStudy,
    execution: str = "next_open",
    fingerprint: str = "",
) -> pd.DataFrame:
    """Append one row per variant of ``study`` (metrics under ``execution``)."""
    run_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
    rows = []
    for name, v in study.variants.items():
        bt = v.backtests[execution]
        rows.append(
            {
                "run_at": run_at,
                "study": study_name,
                "variant": name,
                "config_hash": config_hash(v.config),
                "start": study.start.date().isoformat(),
                "end": study.end.date().isoformat(),
                "execution": execution,
                "cost_bps": study.cost_bps,
                "net_sharpe": sharpe(bt["ret_net"]),
                "gross_sharpe": sharpe(bt["ret_gross"]),
                "ann_turnover": bt["turnover"].mean() * TRADING_DAYS,
                "break_even_bps": break_even_cost_bps(bt),
                "data_fingerprint": fingerprint,
            }
        )
    df = pd.DataFrame(rows, columns=list(REGISTRY_COLUMNS))
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(p, mode="a", header=not p.exists(), index=False, float_format="%.6g")
    return df


def count_trials(path: str | Path, study_name: str | None = None) -> int:
    """Distinct configurations in the registry (optionally for one study)."""
    p = Path(path)
    if not p.exists():
        return 0
    reg = pd.read_csv(p)
    if study_name is not None:
        reg = reg[reg["study"] == study_name]
    return int(reg["config_hash"].nunique())
