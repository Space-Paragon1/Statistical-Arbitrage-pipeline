"""The Phase 3 protocol (``docs/research_protocol.md``) as code.

Steps, in the order the protocol fixes them:

1. Run all ten candidates on the design period (2010-2017) and record them.
2. Select the candidate with the highest design-period net Sharpe (next-open
   fills, 5 bps per side); ties go to the earlier candidate.
3. Run the selected candidate on the holdout (2018-2025) once and record it.
4. Judge it: rescued only if the 95% bootstrap CI of the holdout net Sharpe is
   above zero and its deflated Sharpe (ten trials, design-period variance of
   per-period Sharpe ratios) is above 0.95.
5. Only then, post-hoc: every other candidate on the holdout, and a capacity
   table for the selected candidate under the realistic cost model.

Nothing here feeds a later result back into an earlier choice.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np
import pandas as pd

from sarb.backtest.costs import impact_model_from_prices
from sarb.metrics.performance import sharpe
from sarb.research.pca_study import (
    ALL_VARIANTS,
    PCAStudy,
    StudyData,
    run_pca_study,
    variant_backtest,
    variant_signals,
)
from sarb.research.registry import panel_fingerprint, record_trials
from sarb.stats.bootstrap import bootstrap_sharpe_ci
from sarb.stats.sharpe_inference import (
    deflated_sharpe_ratio,
    per_period_sharpe,
    probabilistic_sharpe_ratio,
)
from sarb.strategy.pca_residual import PCAConfig

STUDY = "pca-protocol-v0.4"
DESIGN = ("2010-01-01", "2017-12-31")
HOLDOUT = ("2018-01-01", "2025-12-31")
FULL = (DESIGN[0], HOLDOUT[1])
EXECUTION = "next_open"
COST_BPS = 5.0
CANDIDATE_ORDER = (
    "paper_k15",
    "paper_var55",
    "k15_entry_hedge",
    "var55_entry_hedge",
    "var55_volume",
    "var55_entry_volume",
    "var55_entry_band05",
    "var55_entry_band10",
    "var55_entry_volume_band05",
    "k15_entry_band05",
)
CANDIDATES: dict[str, PCAConfig] = {k: ALL_VARIANTS[k] for k in CANDIDATE_ORDER}


@dataclass(frozen=True)
class RealisticCosts:
    """Secondary cost model, fixed by the protocol."""

    fixed_bps: float = 1.0
    impact_coef: float = 1.0
    borrow_bps: float = 50.0
    window: int = 20
    capitals: tuple[float, ...] = (1e6, 1e7, 1e8, 1e9)


@dataclass
class ProtocolResult:
    design: PCAStudy
    selected: str
    design_sharpes: pd.Series  # annualised, next-open, 5 bps
    holdout: PCAStudy  # the selected candidate only
    holdout_stats: dict[str, float]
    rescued: bool
    posthoc: pd.DataFrame = field(default_factory=pd.DataFrame)  # every candidate, holdout
    capacity: pd.DataFrame = field(default_factory=pd.DataFrame)  # capital x period
    fingerprint: str = ""

    def verdict(self) -> str:
        s = self.holdout_stats
        state = "RESCUED" if self.rescued else "NOT RESCUED"
        return (
            f"{state}: {self.selected} on the holdout has net Sharpe {s['net_sharpe']:.2f} "
            f"(95% CI {s['ci_low']:.2f} to {s['ci_high']:.2f}), deflated Sharpe "
            f"{s['dsr']:.2f} over {int(s['n_trials'])} trials. The protocol requires the CI "
            "to be above 0 and the deflated Sharpe above 0.95."
        )


def select_candidate(design: PCAStudy, order: tuple[str, ...]) -> tuple[str, pd.Series]:
    """Highest design-period net Sharpe; ties go to the earlier candidate."""
    srs = pd.Series({n: sharpe(design.variants[n].backtests[EXECUTION]["ret_net"]) for n in order})
    best = max(order, key=lambda n: (srs[n], -order.index(n)))
    return best, srs


def run_protocol(
    data: StudyData,
    registry: str | Path | None = None,
    candidates: dict[str, PCAConfig] | None = None,
    design: tuple[str, str] = DESIGN,
    holdout: tuple[str, str] = HOLDOUT,
    realistic: RealisticCosts | None = None,
    n_boot: int = 2000,
    progress: bool = False,
) -> ProtocolResult:
    cands = candidates or CANDIDATES
    order = tuple(cands)
    costs = realistic or RealisticCosts()
    fp = panel_fingerprint(data.panel)

    def log(msg: str) -> None:
        if progress:
            print(msg, flush=True)

    # 1-2. Design period, all candidates; select.
    log(f"[1/4] Design period {design[0]} .. {design[1]}: {len(cands)} candidates")
    design_study = run_pca_study(
        data,
        *design,
        cands,
        COST_BPS,
        executions=(EXECUTION,),
        headline=order[0],
        progress=progress,
    )
    if registry is not None:
        record_trials(registry, f"{STUDY}:design", design_study, EXECUTION, fp)
    selected, design_srs = select_candidate(design_study, order)
    log(f"      selected: {selected} (design net Sharpe {design_srs[selected]:.2f})")

    # 3. Holdout, the selected candidate once.
    log(f"[2/4] Holdout {holdout[0]} .. {holdout[1]}: {selected} only")
    hold = run_pca_study(
        data, *holdout, {selected: cands[selected]}, COST_BPS, executions=(EXECUTION,)
    )
    if registry is not None:
        record_trials(registry, f"{STUDY}:holdout", hold, EXECUTION, fp)

    # 4. Judge.
    r = hold.variants[selected].backtests[EXECUTION]["ret_net"]
    per_period = [
        per_period_sharpe(design_study.variants[n].backtests[EXECUTION]["ret_net"]) for n in order
    ]
    sr_var = float(np.var(per_period, ddof=1)) if len(order) > 1 else 0.0
    ci = bootstrap_sharpe_ci(r, n_boot=n_boot)
    stats = {
        "net_sharpe": ci["sharpe"],
        "ci_low": ci["ci_low"],
        "ci_high": ci["ci_high"],
        "psr": probabilistic_sharpe_ratio(r),
        "dsr": deflated_sharpe_ratio(r, n_trials=len(order), sr_variance=sr_var),
        "n_trials": float(len(order)),
        "gross_sharpe": sharpe(hold.variants[selected].backtests[EXECUTION]["ret_gross"]),
    }
    rescued = bool(stats["ci_low"] > 0 and stats["dsr"] > 0.95)
    result = ProtocolResult(
        design_study, selected, design_srs, hold, stats, rescued, fingerprint=fp
    )
    log(f"      {result.verdict()}")

    # 5a. Post-hoc: every other candidate on the holdout.
    log("[3/4] Post-hoc: the other candidates on the holdout")
    others = {n: cands[n] for n in order if n != selected}
    rows = {selected: _row(hold, selected)}
    if others:
        post = run_pca_study(
            data, *holdout, others, COST_BPS, executions=(EXECUTION,), progress=progress
        )
        if registry is not None:
            record_trials(registry, f"{STUDY}:posthoc", post, EXECUTION, fp)
        rows.update({n: _row(post, n) for n in others})
    result.posthoc = pd.DataFrame(rows).T.loc[list(order)]
    result.posthoc.insert(0, "design_net_sharpe", design_srs)

    # 5b. Capacity under the realistic cost model.
    log("[4/4] Capacity of the selected candidate under the realistic cost model")
    result.capacity = capacity_table(
        data,
        cands[selected],
        {"design": design, "holdout": holdout, "full": (design[0], holdout[1])},
        costs,
    )
    return result


def _row(study: PCAStudy, name: str) -> dict[str, float]:
    summ = study.summary()
    pick = {
        "holdout_net_sharpe": "net_sharpe",
        "holdout_gross_sharpe": "gross_sharpe",
        "break_even_bps": "break_even_bps",
        "ann_turnover": "ann_turnover",
    }
    row = summ.xs((name, EXECUTION)).astype(float)
    return {k: float(row[col]) for k, col in pick.items()}


def capacity_table(
    data: StudyData,
    config: PCAConfig,
    periods: dict[str, tuple[str, str]],
    costs: RealisticCosts,
) -> pd.DataFrame:
    """Net Sharpe at each capital level (rows) for each period (columns)."""
    base = impact_model_from_prices(
        data.panel.close, data.panel.dollar_volume, 1.0, costs.impact_coef, costs.window
    )
    out: dict[str, dict[float, float]] = {}
    for label, (start, end) in periods.items():
        sig = variant_signals(data, config, start, end)
        out[label] = {}
        for capital in costs.capitals:
            impact = replace(base, capital=capital)
            bt = variant_backtest(
                sig, config, data, EXECUTION, costs.fixed_bps, costs.borrow_bps, impact
            )
            out[label][capital] = sharpe(bt["ret_net"])
    return pd.DataFrame(out).rename_axis("capital")
