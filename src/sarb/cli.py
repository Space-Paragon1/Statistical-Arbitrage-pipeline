"""Command-line interface: ``sarb {backtest,scan,portfolio,sweep,paper,pca,pca-protocol,live}``.

Every command accepts ``--prices-csv`` (a wide Date x ticker CSV) so results can be
reproduced offline from a frozen dataset instead of a live Yahoo download.
"""

from __future__ import annotations

import argparse
import sys
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from sarb import __version__
from sarb.config import DEFAULT_UNIVERSE, PairConfig

PCT_KEYS = {
    "cagr",
    "ann_vol",
    "max_drawdown",
    "total_return",
    "time_in_market",
    "hit_rate",
    "cost_drag_ann",
    "avg_trade_return",
    "costs_pct_of_gross",
}


# --------------------------------------------------------------------------- helpers
def _fmt(key: str, v: object) -> str:
    if isinstance(v, float):
        if v != v:  # NaN
            return "n/a"
        return f"{v:.2%}" if key in PCT_KEYS else f"{v:.2f}"
    return str(v)


def _print_table(title: str, rows: dict[str, dict[str, float]]) -> None:
    df = pd.DataFrame(rows)
    print(f"\n=== {title} ===")
    print(df.apply(lambda col: [_fmt(k, v) for k, v in col.items()]).to_string())


def _load(tickers: Sequence[str], args: argparse.Namespace) -> pd.DataFrame:
    if args.prices_csv:
        from sarb.data.ingest import load_price_panel_csv

        px = load_price_panel_csv(args.prices_csv)
        missing = [t for t in tickers if t not in px.columns]
        if missing:
            raise SystemExit(f"{args.prices_csv} has no columns for {missing}")
        px = px[list(tickers)].loc[args.start : args.end]
    else:
        from sarb.data.ingest import load_yfinance_prices

        px = load_yfinance_prices(
            list(tickers),
            args.start,
            args.end,
            cache_dir=None if args.no_cache else args.cache_dir,
            refresh=args.refresh,
        )
    full = px.dropna(axis=1, how="any")
    dropped = sorted(set(px.columns) - set(full.columns))
    if dropped:
        print(f"[data] dropping tickers without full history: {dropped}", file=sys.stderr)
    return full


def _add_data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("data")
    g.add_argument("--start", default=PairConfig.start)
    g.add_argument("--end", default=PairConfig.end)
    g.add_argument("--prices-csv", help="wide CSV (Date index, one column per ticker)")
    g.add_argument("--cache-dir", default="data/cache")
    g.add_argument("--no-cache", action="store_true")
    g.add_argument("--refresh", action="store_true", help="re-download even if cached")


def _add_signal_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("signal")
    g.add_argument("--z-lookback", type=int, default=PairConfig.lookback_z)
    g.add_argument("--entry-z", type=float, default=PairConfig.entry_z)
    g.add_argument("--exit-z", type=float, default=PairConfig.exit_z)
    g.add_argument("--stop-z", type=float, default=None)
    g.add_argument("--max-holding", type=int, default=None)
    g = p.add_argument_group("costs")
    g.add_argument("--fee-bps", type=float, default=PairConfig.fee_bps)
    g.add_argument("--slippage-bps", type=float, default=PairConfig.slippage_bps)
    g.add_argument("--borrow-bps", type=float, default=0.0, help="annualised short borrow")


# --------------------------------------------------------------------------- backtest
def cmd_backtest(args: argparse.Namespace) -> int:
    from sarb.backtest.walkforward import walkforward_pairs_backtest
    from sarb.features.spread import compute_spread
    from sarb.metrics.performance import performance_summary
    from sarb.split.time_split import time_train_test_split
    from sarb.stats.bootstrap import bootstrap_sharpe_ci
    from sarb.stats.cointegration import engle_granger_test, estimate_half_life
    from sarb.stats.sharpe_inference import probabilistic_sharpe_ratio

    y, x = args.y, args.x
    prices = _load([y, x], args)
    train_px, test_px = time_train_test_split(prices, 1.0 - args.test_frac)

    eg = engle_granger_test(train_px[y], train_px[x])
    hl = estimate_half_life(compute_spread(train_px[y], train_px[x], eg.alpha, eg.beta))
    print(
        f"=== {y}/{x} diagnostics (in-sample, {train_px.index[0].date()} .. "
        f"{train_px.index[-1].date()}) ==="
    )
    print(f"Engle-Granger p-value: {eg.pvalue:.4f}   (t = {eg.stat:.2f})")
    print(
        f"Hedge ratio: {y} = {eg.alpha:.3f} + {eg.beta:.3f} x {x}   "
        f"(dollar ratio ~ {eg.beta * train_px[x].iloc[-1] / train_px[y].iloc[-1]:.2f})"
    )
    print(f"Half-life: {hl:.1f} days")

    bt = walkforward_pairs_backtest(
        prices,
        y,
        x,
        train_lookback=args.train_lookback,
        z_lookback=args.z_lookback,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        hedge_method=args.hedge,
        stop_z=args.stop_z,
        max_holding=args.max_holding,
        short_borrow_cost_bps=args.borrow_bps,
    )
    bt_test = bt.loc[test_px.index]
    summ = performance_summary(bt_test)
    ci = bootstrap_sharpe_ci(bt_test["ret_net"], n_boot=args.n_boot)
    summ["sharpe_ci_low"], summ["sharpe_ci_high"] = ci["ci_low"], ci["ci_high"]
    summ["psr"] = probabilistic_sharpe_ratio(bt_test["ret_net"])
    _print_table(
        f"{y}/{x} walk-forward, out-of-sample {test_px.index[0].date()} .. "
        f"{test_px.index[-1].date()} ({args.hedge})",
        {"OOS": summ},
    )

    if args.out:
        from sarb.viz.report import save_backtest_report

        saved = save_backtest_report(
            bt_test,
            bt_test["spread"],
            bt_test["z"],
            args.entry_z,
            args.exit_z,
            output_dir=args.out,
            prefix=f"{y}_{x}",
        )
        print(f"\nFigures: {', '.join(saved)}")
    return 0


# --------------------------------------------------------------------------- scan
def cmd_scan(args: argparse.Namespace) -> int:
    from sarb.backtest.engine import backtest_pairs
    from sarb.features.spread import compute_spread, rolling_zscore
    from sarb.metrics.performance import max_drawdown, sharpe
    from sarb.research.select_pairs import scan_pairs_report
    from sarb.split.time_split import time_train_val_test_split
    from sarb.stats.bootstrap import bootstrap_sharpe_ci
    from sarb.strategy.pairs import generate_spread_positions

    prices = _load(args.tickers, args)
    tickers = list(prices.columns)
    train, val, test = time_train_val_test_split(prices, train_frac=0.6, val_frac=0.2)

    rep = scan_pairs_report(
        prices,
        tickers,
        train.index,
        val.index,
        args.z_lookback,
        args.entry_z,
        args.exit_z,
        args.fee_bps,
        args.slippage_bps,
        corr_threshold=args.corr_threshold,
        max_pairs=args.max_pairs,
        fdr_q=args.fdr_q,
        top_k=args.top_k,
        prefilter_method=args.prefilter,
        fallback_to_lowest_p=args.fallback,
    )
    print(
        f"Candidates after prefilter: {rep.n_candidates}   tested: {len(rep.tested)}   "
        f"pass BH-FDR(q={args.fdr_q}): {rep.n_fdr_pass}"
    )
    if not rep.selected:
        print(
            "No pair survives FDR control -> nothing to trade. "
            "(--fallback trades the lowest p-values anyway, voiding FDR control.)"
        )
        return 0

    rows = []
    cost = args.fee_bps + args.slippage_bps
    for r in rep.selected:
        spread = compute_spread(prices[r.y], prices[r.x], r.alpha, r.beta)
        pos = generate_spread_positions(
            rolling_zscore(spread, args.z_lookback), args.entry_z, args.exit_z
        )
        bt = backtest_pairs(prices[[r.y, r.x]], r.y, r.x, r.alpha, r.beta, pos, cost, 0.0)
        oos = bt.loc[test.index, "ret_net"]
        ci = bootstrap_sharpe_ci(oos, n_boot=args.n_boot)
        rows.append(
            {
                "pair": f"{r.y}/{r.x}",
                "EG p": r.adf_p,
                "half-life": r.half_life,
                "val SR": r.val_sharpe,
                "val DSR": r.val_dsr,
                "test SR": sharpe(oos),
                "test SR 95% CI": f"[{ci['ci_low']:.2f}, {ci['ci_high']:.2f}]",
                "test MaxDD": max_drawdown((1 + oos).cumprod()),
            }
        )
    df = pd.DataFrame(rows).set_index("pair")
    print("\n=== Selected on TRAIN/VAL, evaluated on untouched TEST ===")
    print(df.to_string(float_format=lambda v: f"{v:.3f}"))
    return 0


# --------------------------------------------------------------------------- portfolio
def cmd_portfolio(args: argparse.Namespace) -> int:
    from sarb.metrics.performance import performance_summary
    from sarb.research.walkforward_portfolio import WFConfig, walkforward_quarterly_portfolio
    from sarb.risk.limits import RiskLimits
    from sarb.split.rebalance import rolling_windows_by_quarter

    prices = _load(args.tickers, args)
    tickers = list(prices.columns)
    windows = rolling_windows_by_quarter(prices, train_days=args.train_days, val_days=args.val_days)
    common = dict(
        top_k=args.top_k,
        corr_threshold=args.corr_threshold,
        fdr_q=args.fdr_q,
        z_lookback=args.z_lookback,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        stop_z=args.stop_z,
        max_holding=args.max_holding,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        short_borrow_cost_bps=args.borrow_bps,
        fallback_to_lowest_p=args.fallback,
        hedge_method=args.hedge,
    )
    configs = {
        "equal_weight": WFConfig(**common, use_vol_targeting=False),
        "vol_target": WFConfig(**common, use_vol_targeting=True, target_daily_vol=args.target_vol),
        "risk_managed": WFConfig(
            **common,
            use_vol_targeting=True,
            target_daily_vol=args.target_vol,
            use_correlation_weights=True,
            risk_limits=RiskLimits(
                max_position_size=0.4, max_gross_exposure=2.0, max_drawdown_pct=0.15
            ),
        ),
    }
    results, summaries = {}, {}
    for name in args.modes:
        res = walkforward_quarterly_portfolio(prices, tickers, windows, configs[name])
        results[name] = res
        summaries[name] = performance_summary(res.returns)

    first = results[args.modes[0]]
    span = f"{first.returns.index[0].date()} .. {first.returns.index[-1].date()}"
    _print_table(f"Walk-forward portfolio, {len(windows)} quarters, {span}", summaries)
    meta = first.meta
    significant = int((meta["n_fdr_pass"] > 0).sum())
    traded = int((meta["n_pairs"] > 0).sum())
    print(
        f"\nQuarters with >=1 FDR-significant pair: {significant}/{len(meta)}   "
        f"quarters traded: {traded}/{len(meta)}"
    )
    print(meta.tail(args.show_quarters).to_string(index=False))

    if args.out:
        from sarb.viz.charts import plot_tearsheet, save_figure

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        # No equity benchmark: the book is market-neutral, so the right comparison is cash.
        for name, res in results.items():
            fig = plot_tearsheet(res.returns["ret_net"], title=f"Portfolio: {name}")
            save_figure(fig, out / f"portfolio_{name}.png")
            res.meta.to_csv(out / f"portfolio_{name}_quarters.csv", index=False)
        pd.DataFrame(summaries).to_csv(out / "portfolio_summary.csv")
        print(f"\nFigures and tables written to {out}/")
    return 0


# --------------------------------------------------------------------------- sweep
def cmd_sweep(args: argparse.Namespace) -> int:
    from sarb.research.sweep import parameter_sweep
    from sarb.split.time_split import time_train_test_split

    y, x = args.y, args.x
    prices = _load([y, x], args)
    _, test_px = time_train_test_split(prices, 1.0 - args.test_frac)
    res = parameter_sweep(
        prices,
        y,
        x,
        args.entry_grid,
        args.lookback_grid,
        test_px.index,
        exit_z=args.exit_z,
        train_lookback=args.train_lookback,
        fee_bps=args.fee_bps,
        slippage_bps=args.slippage_bps,
        hedge_method=args.hedge,
    )
    print(
        f"=== {y}/{x}: out-of-sample Sharpe over {res.n_trials} configurations "
        f"({test_px.index[0].date()} .. {test_px.index[-1].date()}) ==="
    )
    print(res.sharpe.to_string(float_format=lambda v: f"{v:.2f}"))
    lb, ez = res.best
    print(f"\nBest cell: z_lookback={lb}, entry_z={ez}  Sharpe {res.best_sharpe:.2f}")
    print(
        f"Best Sharpe expected from luck alone across {res.n_trials} tries: "
        f"{res.expected_max_sharpe_ann:.2f}"
    )
    print(
        f"PSR (ignores the search): {res.best_psr:.2f}   "
        f"Deflated Sharpe (accounts for it): {res.best_dsr:.2f}"
    )
    if args.out:
        from sarb.viz.charts import plot_heatmap, save_figure

        fig = plot_heatmap(
            res.sharpe,
            title=f"{y}/{x} OOS Sharpe by parameters  (best DSR = {res.best_dsr:.2f})",
            highlight=res.best,
        )
        path = Path(args.out) / f"{y}_{x}_sweep.png"
        save_figure(fig, path)
        print(f"\nFigure: {path}")
    return 0


# --------------------------------------------------------------------------- paper
def cmd_paper(args: argparse.Namespace) -> int:
    from sarb.live.paper_broker import PaperBroker
    from sarb.live.runner import LiveConfig, LiveState, run_live_step
    from sarb.metrics.performance import performance_summary

    pairs = [tuple(p.split("/")) for p in args.pairs]
    tickers = list(dict.fromkeys(t for p in pairs for t in p))
    prices = _load(tickers, args)
    broker = PaperBroker(
        initial_capital=args.capital, fee_bps=args.fee_bps, slippage_bps=args.slippage_bps
    )
    cfg = LiveConfig(
        pairs=pairs,
        notional_per_pair=args.notional,
        lookback_z=args.z_lookback,
        entry_z=args.entry_z,
        exit_z=args.exit_z,
        stop_z=args.stop_z,
        max_holding=args.max_holding,
    )
    state = LiveState()
    start = cfg.train_lookback + cfg.lookback_z
    values = {}
    for i in range(start, len(prices)):
        hist = prices.iloc[: i + 1]
        broker.set_current_prices({t: float(hist[t].iloc[-1]) for t in tickers})
        run_live_step(hist, cfg, broker, state)
        values[prices.index[i]] = broker.get_account_value()

    equity = pd.Series(values)
    summ = performance_summary(pd.DataFrame({"ret_net": equity.pct_change().fillna(0.0)}))
    summ["final_value"] = equity.iloc[-1]
    summ["fills"] = float(len(broker.get_fill_history()))
    _print_table(
        f"Paper trading {', '.join(args.pairs)} "
        f"({equity.index[0].date()} .. {equity.index[-1].date()})",
        {"paper": summ},
    )
    return 0


# --------------------------------------------------------------------------- pca
PANEL_FILES = ("close", "open", "dollar_volume", "membership")


def _frozen_data(panel_dir: str | Path, min_dollar_volume: float):
    """A dataset written by ``sarb pca --save-panel``."""
    from sarb.data.ingest import PricePanel
    from sarb.research.pca_study import assemble_data

    d = Path(panel_dir)
    frames = {f: pd.read_csv(d / f"{f}.csv.gz", index_col=0, parse_dates=True) for f in PANEL_FILES}
    panel = PricePanel(frames["close"], frames["open"], frames["dollar_volume"])
    return assemble_data(panel, frames["membership"].astype(bool), min_dollar_volume)


def _load_pca_data(args: argparse.Namespace):
    from sarb.research.pca_study import build_sp500_data

    if getattr(args, "crsp_daily", None):
        from sarb.research.pca_study import crsp_study_data

        if not args.crsp_sp500:
            raise SystemExit("--crsp-daily needs --crsp-sp500 (S&P 500 membership spells)")
        return crsp_study_data(
            args.crsp_daily, args.crsp_sp500, args.min_dollar_volume, args.data_start, args.end
        )
    if args.panel_dir:
        return _frozen_data(args.panel_dir, args.min_dollar_volume)
    data = build_sp500_data(args.data_start, args.end, args.min_dollar_volume)
    if args.save_panel:
        from sarb.data.universe import sp500_membership

        d = Path(args.save_panel)
        d.mkdir(parents=True, exist_ok=True)
        full = sp500_membership(pd.DatetimeIndex(data.panel.close.index))
        for name, frame in [
            ("close", data.panel.close),
            ("open", data.panel.open),
            ("dollar_volume", data.panel.dollar_volume),
            ("membership", full.astype(int)),
        ]:
            frame.to_csv(d / f"{name}.csv.gz", float_format="%.10g")
        print(f"Frozen dataset written to {d}/ (reproduce with --panel-dir {d})")
    return data


def cmd_pca(args: argparse.Namespace) -> int:
    from sarb.research.pca_study import ALL_VARIANTS, HEADLINE, VARIANT_LABELS, run_pca_study

    data = _load_pca_data(args)
    variants = {k: ALL_VARIANTS[k] for k in args.variants}
    print(f"Running {len(variants)} variant(s), {args.start} .. {args.end}:")
    study = run_pca_study(
        data,
        args.start,
        args.end,
        variants,
        cost_bps=args.cost_bps,
        short_borrow_cost_bps=args.borrow_bps,
        headline=HEADLINE,
        progress=True,
    )
    if args.registry:
        from sarb.research.registry import panel_fingerprint, record_trials

        record_trials(args.registry, "pca", study, fingerprint=panel_fingerprint(data.panel))
        print(f"Trials appended to {args.registry}")
    cov = study.coverage
    elig = study.variants[study.headline].n_eligible
    print(f"\n=== Universe ({study.start.date()} .. {study.end.date()}) ===")
    print(
        f"Reconstructed S&P 500 members per day: {cov['members'].mean():.0f}; with Yahoo history: "
        f"{cov['with_data'].mean():.0f} ({cov['missing_frac'].iloc[0]:.0%} missing at the start, "
        f"{cov['missing_frac'].iloc[-1]:.0%} at the end); tradable after screens: {elig.mean():.0f}"
    )

    summ = study.summary()
    print(f"\n=== All variants, one-way cost {args.cost_bps:g} bps ===")
    print(
        summ.to_string(
            formatters={
                "gross_sharpe": "{:.2f}".format,
                "net_sharpe": "{:.2f}".format,
                "break_even_bps": "{:.1f}".format,
                "ann_turnover": "{:.0f}x".format,
                "avg_gross_exposure": "{:.2f}".format,
                "avg_positions": "{:.0f}".format,
            }
        )
    )
    inf = study.inference()
    acct = study.cost_accounting()
    print(f"\n=== Headline: {study.headline} (paper's parameters), next-open fills ===")
    print(
        f"Net Sharpe {inf['net_sharpe']:.2f}  95% CI [{inf['ci_low']:.2f}, {inf['ci_high']:.2f}]  "
        f"PSR {inf['psr']:.2f}  ann. return {inf['ann_return']:.2%}  vol {inf['ann_vol']:.2%}  "
        f"max DD {inf['max_drawdown']:.1%}"
    )
    print(
        f"Same-close fills - gross {acct['gross']:.2f}, with the paper's cost accounting "
        f"{acct['paper_style_costs']:.2f}, charging every trade {acct['full_costs']:.2f}"
    )
    best, best_sr, dsr = study.best_variant()
    print(
        f"Best of {len(variants)} variants (next open): {best}, net Sharpe {best_sr:.2f}, "
        f"deflated Sharpe {dsr:.2f}"
    )
    curve = study.cost_curve()
    print("\n=== Net Sharpe vs one-way cost (next-open fills) ===")
    print(curve.to_string(float_format=lambda v: f"{v:.2f}"))
    yearly = study.yearly()
    print(f"\n=== {study.headline} by year (next-open fills) ===")
    print(
        yearly.to_string(
            formatters={"net_return": "{:.2%}".format}, float_format=lambda v: f"{v:.2f}"
        )
    )

    if args.out:
        from sarb.viz.charts import (
            plot_cost_curve,
            plot_scaled_cumulative,
            plot_universe_coverage,
            plot_yearly_sharpe,
            save_figure,
        )

        out = Path(args.out)
        tag = args.label or f"pca_{study.start.year}_{study.end.year}"
        span = f"{study.start.year}-{study.end.year}"
        save_figure(
            plot_cost_curve(
                curve.rename(columns=VARIANT_LABELS),
                f"PCA stat-arb, S&P 500 {span}: net Sharpe vs cost (next-open fills)",
            ),
            out / f"{tag}_cost_curve.png",
        )
        save_figure(
            plot_yearly_sharpe(
                yearly, f"{VARIANT_LABELS[study.headline]}: Sharpe by year, next-open fills"
            ),
            out / f"{tag}_yearly.png",
        )
        head = study.variants[study.headline].backtests
        save_figure(
            plot_scaled_cumulative(
                {
                    "before costs": head["next_open"]["ret_gross"],
                    f"after {args.cost_bps:g} bps, next open": head["next_open"]["ret_net"],
                    f"after {args.cost_bps:g} bps, same close": head["close"]["ret_net"],
                },
                f"{VARIANT_LABELS[study.headline]}, S&P 500 {span}: costs vs the gross signal",
            ),
            out / f"{tag}_cumulative.png",
        )
        save_figure(
            plot_universe_coverage(study.coverage, f"Point-in-time S&P 500 universe, {span}"),
            out / f"{tag}_coverage.png",
        )
        summ.to_csv(out / f"{tag}_summary.csv")
        curve.to_csv(out / f"{tag}_cost_curve.csv")
        yearly.to_csv(out / f"{tag}_yearly.csv")
        print(f"\nFigures and tables written to {out}/")
    return 0


def cmd_pca_protocol(args: argparse.Namespace) -> int:
    import json

    from sarb.research.pca_protocol import EXECUTION, run_protocol
    from sarb.research.pca_study import VARIANT_LABELS

    data = _load_pca_data(args)
    design = (args.design_start, args.design_end)
    holdout = (args.holdout_start, args.holdout_end)
    res = run_protocol(
        data,
        registry=args.registry or None,
        design=design,
        holdout=holdout,
        n_boot=args.n_boot,
        progress=True,
    )
    fmt2 = "{:.2f}".format
    print(f"\n=== Design period {design[0]} .. {design[1]}: net Sharpe, next open, 5 bps ===")
    summ = res.design.summary().reset_index(level="execution", drop=True)  # one execution
    print(
        summ.to_string(
            formatters={
                "gross_sharpe": fmt2,
                "net_sharpe": fmt2,
                "break_even_bps": "{:.1f}".format,
                "ann_turnover": "{:.0f}x".format,
                "avg_gross_exposure": fmt2,
                "avg_positions": "{:.0f}".format,
            }
        )
    )
    print(f"\nSelected by the protocol's rule: {res.selected}")
    print(f"\n=== Holdout {holdout[0]} .. {holdout[1]} (run once) ===")
    st = res.holdout_stats
    print(
        f"Gross Sharpe {st['gross_sharpe']:.2f}, net Sharpe {st['net_sharpe']:.2f} "
        f"[95% CI {st['ci_low']:.2f}, {st['ci_high']:.2f}], PSR {st['psr']:.2f}, "
        f"deflated Sharpe {st['dsr']:.2f} ({int(st['n_trials'])} trials)"
    )
    print(res.verdict())
    print("\n=== Post-hoc: every candidate on the holdout (not used for selection) ===")
    print(res.posthoc.to_string(float_format=lambda v: f"{v:.2f}"))
    print("\n=== Capacity: net Sharpe of the selected candidate, realistic costs ===")
    print("(1 bp fixed + square-root impact, coefficient 1.0, + 50 bps/yr borrow)")
    print(res.capacity.to_string(float_format=lambda v: f"{v:.2f}"))
    print(f"\nData fingerprint: {res.fingerprint}")
    if args.registry:
        print(f"Trials appended to {args.registry}")

    if args.out:
        from sarb.viz.charts import (
            plot_capacity,
            plot_cost_curve,
            plot_ranking,
            plot_yearly_sharpe,
            save_figure,
        )

        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        tag = args.label
        label = VARIANT_LABELS.get(res.selected, res.selected)
        save_figure(
            plot_ranking(
                res.design_sharpes.rename(index=VARIANT_LABELS),
                f"Design period {design[0][:4]}-{design[1][:4]}: net Sharpe at 5 bps, next open",
                highlight=label,
            ),
            out / f"{tag}_design_ranking.png",
        )
        save_figure(
            plot_cost_curve(
                res.design.cost_curve(EXECUTION).rename(columns=VARIANT_LABELS),
                f"Design period {design[0][:4]}-{design[1][:4]}: net Sharpe vs cost",
            ),
            out / f"{tag}_design_cost_curve.png",
        )
        save_figure(
            plot_yearly_sharpe(
                res.holdout.yearly(res.selected, EXECUTION),
                f"Holdout: {label}, Sharpe by year (next open, 5 bps)",
            ),
            out / f"{tag}_holdout_yearly.png",
        )
        save_figure(
            plot_capacity(
                res.capacity,
                f"{label}: net Sharpe vs capital (impact + 1 bp + borrow)",
            ),
            out / f"{tag}_capacity.png",
        )
        summ.to_csv(out / f"{tag}_design.csv")
        res.posthoc.to_csv(out / f"{tag}_posthoc.csv")
        res.capacity.to_csv(out / f"{tag}_capacity.csv")
        (out / f"{tag}_result.json").write_text(
            json.dumps(
                {
                    "selected": res.selected,
                    "rescued": res.rescued,
                    "holdout": res.holdout_stats,
                    "design_net_sharpe": res.design_sharpes.to_dict(),
                    "design": list(design),
                    "holdout_period": list(holdout),
                    "data_fingerprint": res.fingerprint,
                },
                indent=2,
            )
            + "\n"
        )
        print(f"\nFigures and tables written to {out}/")
    return 0


# --------------------------------------------------------------------------- main
def _add_pca_data_args(p: argparse.ArgumentParser) -> None:
    g = p.add_argument_group("data")
    g.add_argument("--data-start", default="1999-01-01", help="first date loaded (warm-up)")
    g.add_argument("--end", default="2025-12-31", help="last date loaded")
    g.add_argument("--min-dollar-volume", type=float, default=5e6)
    g.add_argument("--panel-dir", default=None, help="frozen dataset (offline reproduction)")
    g.add_argument("--save-panel", default=None, help="write the downloaded dataset here")
    g.add_argument("--crsp-daily", default=None, help="WRDS CRSP daily stock file (CSV)")
    g.add_argument("--crsp-sp500", default=None, help="WRDS CRSP S&P 500 constituents (CSV)")


# --------------------------------------------------------------------------- live
def _last_session(now: datetime) -> pd.Timestamp:
    """The latest US session whose close (with a 15-minute margin) has passed."""
    from sarb.live.alpaca import EASTERN

    et = now.astimezone(EASTERN)
    day = pd.Timestamp(et.date())
    if et.hour * 60 + et.minute < 16 * 60 + 15:
        day -= pd.Timedelta(days=1)
    return day


def _truncate(data, as_of: pd.Timestamp):
    """The data a run after the close of ``as_of`` may use (no later rows)."""
    from dataclasses import replace

    p = data.panel
    keep = p.close.index <= as_of
    panel = replace(
        p, close=p.close.loc[keep], open=p.open.loc[keep], dollar_volume=p.dollar_volume.loc[keep]
    )
    return replace(
        data,
        panel=panel,
        membership=data.membership.loc[keep],
        eligible=data.eligible.loc[keep],
    )


def _live_data(args: argparse.Namespace, as_of: pd.Timestamp, start: pd.Timestamp):
    from sarb.research.pca_study import build_sp500_data

    if args.panel_dir:
        data = _frozen_data(args.panel_dir, args.min_dollar_volume)
    else:
        cache = None if args.no_cache else args.cache_dir
        data = build_sp500_data(
            f"{start:%Y-%m-%d}", f"{as_of:%Y-%m-%d}", args.min_dollar_volume, cache_dir=cache
        )
    data = _truncate(data, as_of)
    if data.panel.close.empty:
        raise SystemExit(f"No price data up to {as_of:%Y-%m-%d}")
    return data


def _live_job(args: argparse.Namespace):
    from sarb.live.orders import RiskConfig
    from sarb.live.pca_live import LiveJob

    risk = RiskConfig(
        max_gross=args.max_gross,
        max_name_weight=args.max_name_weight,
        max_order_notional=args.max_order,
        max_turnover=args.max_turnover,
        min_order_notional=args.min_order,
    )
    return LiveJob(
        variant=args.variant,
        broker=getattr(args, "broker", "dry-run"),
        capital=args.capital,
        cost_bps=args.cost_bps,
        risk=risk,
    )


def _state_dir(args: argparse.Namespace) -> Path:
    return Path(args.state_dir or f"state/{args.variant}")


def cmd_live_run(args: argparse.Namespace) -> int:
    from sarb.live.state import StateStore

    job = _live_job(args)
    now = datetime.now(timezone.utc)
    as_of = pd.Timestamp(args.as_of) if args.as_of else _last_session(now)
    broker = None
    if job.broker == "alpaca":
        from sarb.live.alpaca import AlpacaBroker, opg_window_open

        if job.time_in_force == "opg" and not opg_window_open(now) and not args.ignore_window:
            raise SystemExit(
                "Alpaca accepts market-on-open orders from 7:00 pm to 9:28 am US Eastern; "
                "run the job in that window (or pass --ignore-window)."
            )
        broker = AlpacaBroker.from_env(paper=not args.live, allow_live=args.live)
    store = StateStore(_state_dir(args))
    start = as_of - pd.Timedelta(days=args.history_days)
    data = _live_data(args, as_of, start)
    from sarb.live.pca_live import run_live

    rec = run_live(job, data, store, broker=broker, now=now)
    print(f"{rec['decision_date']}  {job.variant}  broker={job.broker}  status={rec['status']}")
    if rec["status"] == "skipped":
        print("  already decided; nothing to do")
        return 0
    gross = sum(abs(w) for w in rec["target_weights"].values())
    print(
        f"  eligible {rec['n_eligible']}  factors {rec['n_factors']}  "
        f"long {rec['n_long']}  short {rec['n_short']}  target gross {gross:.2f}"
    )
    if rec["caught_up"]:
        print(f"  stepped through missed days: {', '.join(rec['caught_up'])}")
    notional = sum(o["quantity"] * o["price"] for o in rec["orders"] if o["quantity"] > 0)
    print(
        f"  equity ${rec['equity']:,.0f}  orders {len(rec['orders'])}  "
        f"bought ${notional:,.0f}  held by band {len(rec['held_by_band'])}"
    )
    if rec["unmanaged_positions"]:
        print(f"  left alone (no price in the universe): {sorted(rec['unmanaged_positions'])}")
    if rec["status"] == "blocked":
        for reason in rec["blocked_by"]:
            print(f"  BLOCKED: {reason}")
        return 2
    for r in rec.get("rejected", []):
        print(f"  REJECTED {r['ticker']}: {r['error']}")
    print(f"  record: {store.runs_dir / (rec['decision_date'] + '.json')}")
    return 1 if rec["status"] == "partial" else 0


def cmd_live_report(args: argparse.Namespace) -> int:
    from sarb.live.pca_live import live_report
    from sarb.live.state import StateStore

    store = StateStore(_state_dir(args))
    runs = store.runs()
    if not runs:
        raise SystemExit(f"No run records in {store.runs_dir}")
    first = pd.Timestamp(min(r["decision_date"] for r in runs))
    as_of = pd.Timestamp(max(r["decision_date"] for r in runs))
    start = first - pd.Timedelta(days=args.history_days)
    report = live_report(store, _live_data(args, as_of, start), args.cost_bps)
    for k, v in report.summary.items():
        shown = f"{v:.4f}" if isinstance(v, float) else str(v)
        print(f"{k:>24}  {shown}")
    if args.markdown:
        title = f"### Paper trading: {args.variant}\n\n"
        with open(args.markdown, "a", encoding="utf-8") as fh:
            fh.write(title + report.to_markdown())
    if args.out:
        from sarb.viz.charts import plot_live_tracking, save_figure

        out = Path(args.out)
        fig = plot_live_tracking(report.daily, f"{args.variant}: paper account vs backtest")
        save_figure(fig, out / f"live_{args.variant}_tracking.png")
        report.daily.to_csv(out / f"live_{args.variant}_daily.csv")
        print(f"Figures written to {out}/")
    return 0


def _add_live_args(p: argparse.ArgumentParser) -> None:
    from sarb.live.pca_live import DEFAULT_VARIANT
    from sarb.research.pca_study import ALL_VARIANTS

    p.add_argument("--variant", choices=list(ALL_VARIANTS), default=DEFAULT_VARIANT)
    p.add_argument("--state-dir", default=None, help="default: state/<variant>")
    p.add_argument("--capital", type=float, default=1_000_000.0, help="dry-run and sim capital")
    p.add_argument("--cost-bps", type=float, default=5.0, help="sim fills and the report")
    p.add_argument("--history-days", type=int, default=600, help="calendar days of history")
    g = p.add_argument_group("data")
    g.add_argument("--min-dollar-volume", type=float, default=5e6)
    g.add_argument("--panel-dir", default=None, help="frozen dataset instead of a download")
    g.add_argument("--cache-dir", default="data/cache")
    g.add_argument("--no-cache", action="store_true")
    r = p.add_argument_group("risk limits")
    r.add_argument("--max-gross", type=float, default=1.0)
    r.add_argument("--max-name-weight", type=float, default=0.05)
    r.add_argument("--max-order", type=float, default=0.05, help="largest order / equity")
    r.add_argument("--max-turnover", type=float, default=1.0, help="per run, / equity")
    r.add_argument("--min-order", type=float, default=50.0, help="dollars")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="sarb", description="Statistical arbitrage research CLI")
    p.add_argument("--version", action="version", version=f"%(prog)s {__version__}")
    sub = p.add_subparsers(dest="command", required=True)

    b = sub.add_parser("backtest", help="walk-forward backtest of one pair")
    b.add_argument("--y", default=PairConfig.y_ticker)
    b.add_argument("--x", default=PairConfig.x_ticker)
    b.add_argument("--hedge", choices=["ols", "kalman"], default="ols")
    b.add_argument("--train-lookback", type=int, default=PairConfig.train_lookback)
    b.add_argument("--test-frac", type=float, default=1.0 - PairConfig.train_frac)
    b.add_argument("--n-boot", type=int, default=2000)
    b.add_argument("--out", default="reports/figures", help="figure directory ('' to skip)")
    _add_data_args(b)
    _add_signal_args(b)
    b.set_defaults(func=cmd_backtest)

    s = sub.add_parser("scan", help="scan a universe with FDR-controlled selection")
    s.add_argument("--tickers", nargs="+", default=list(DEFAULT_UNIVERSE))
    s.add_argument("--corr-threshold", type=float, default=0.6)
    s.add_argument("--max-pairs", type=int, default=300)
    s.add_argument("--fdr-q", type=float, default=0.10)
    s.add_argument("--top-k", type=int, default=5)
    s.add_argument("--prefilter", choices=["correlation", "ml"], default="correlation")
    s.add_argument(
        "--fallback",
        action="store_true",
        help="trade lowest p-values if nothing passes FDR (voids FDR control)",
    )
    s.add_argument("--n-boot", type=int, default=2000)
    _add_data_args(s)
    _add_signal_args(s)
    s.set_defaults(func=cmd_scan)

    w = sub.add_parser("portfolio", help="quarterly walk-forward multi-pair portfolio")
    w.add_argument("--tickers", nargs="+", default=list(DEFAULT_UNIVERSE))
    w.add_argument(
        "--modes",
        nargs="+",
        default=["equal_weight", "vol_target", "risk_managed"],
        choices=["equal_weight", "vol_target", "risk_managed"],
    )
    w.add_argument("--hedge", choices=["ols", "kalman"], default="ols")
    w.add_argument("--train-days", type=int, default=504)
    w.add_argument("--val-days", type=int, default=126)
    w.add_argument("--corr-threshold", type=float, default=0.6)
    w.add_argument("--fdr-q", type=float, default=0.10)
    w.add_argument("--top-k", type=int, default=5)
    w.add_argument("--target-vol", type=float, default=0.008, help="daily vol target per pair")
    w.add_argument(
        "--fallback",
        action="store_true",
        help="trade lowest p-values if nothing passes FDR (voids FDR control)",
    )
    w.add_argument("--show-quarters", type=int, default=8)
    w.add_argument("--out", default="reports/figures", help="output directory ('' to skip)")
    _add_data_args(w)
    _add_signal_args(w)
    w.set_defaults(func=cmd_portfolio)

    sw = sub.add_parser("sweep", help="parameter grid with a deflated-Sharpe haircut")
    sw.add_argument("--y", default=PairConfig.y_ticker)
    sw.add_argument("--x", default=PairConfig.x_ticker)
    sw.add_argument("--hedge", choices=["ols", "kalman"], default="ols")
    sw.add_argument("--train-lookback", type=int, default=PairConfig.train_lookback)
    sw.add_argument("--test-frac", type=float, default=1.0 - PairConfig.train_frac)
    sw.add_argument("--entry-grid", type=float, nargs="+", default=[1.0, 1.5, 2.0, 2.5, 3.0])
    sw.add_argument("--lookback-grid", type=int, nargs="+", default=[20, 40, 60, 90, 120])
    sw.add_argument("--out", default="reports/figures", help="figure directory ('' to skip)")
    _add_data_args(sw)
    _add_signal_args(sw)
    sw.set_defaults(func=cmd_sweep)

    pp = sub.add_parser("paper", help="replay history through the live runner + paper broker")
    pp.add_argument("--pairs", nargs="+", default=["KO/PEP", "XOM/CVX"])
    pp.add_argument("--capital", type=float, default=100_000.0)
    pp.add_argument("--notional", type=float, default=20_000.0, help="gross notional per pair")
    _add_data_args(pp)
    _add_signal_args(pp)
    pp.set_defaults(func=cmd_paper, start="2020-01-01")

    from sarb.research import pca_protocol as proto
    from sarb.research.pca_study import ALL_VARIANTS, VARIANTS

    pc = sub.add_parser(
        "pca", help="Avellaneda-Lee PCA residual strategy on a point-in-time S&P 500"
    )
    pc.add_argument("--start", default="2010-01-01")
    _add_pca_data_args(pc)
    pc.add_argument("--variants", nargs="+", default=list(VARIANTS), choices=list(ALL_VARIANTS))
    pc.add_argument("--cost-bps", type=float, default=5.0, help="one-way cost (paper: 5)")
    pc.add_argument("--borrow-bps", type=float, default=0.0, help="annual short borrow fee")
    pc.add_argument("--registry", default=None, help="append the variants to this trial log")
    pc.add_argument("--label", default=None, help="prefix for output files")
    pc.add_argument("--out", default="reports/figures", help="output directory ('' to skip)")
    pc.set_defaults(func=cmd_pca)

    pr = sub.add_parser(
        "pca-protocol",
        help="the pre-registered Phase 3 study (docs/research_protocol.md)",
    )
    _add_pca_data_args(pr)
    pr.add_argument("--design-start", default=proto.DESIGN[0])
    pr.add_argument("--design-end", default=proto.DESIGN[1])
    pr.add_argument("--holdout-start", default=proto.HOLDOUT[0])
    pr.add_argument("--holdout-end", default=proto.HOLDOUT[1])
    pr.add_argument("--registry", default="docs/trials.csv", help="trial log ('' to skip)")
    pr.add_argument("--n-boot", type=int, default=2000)
    pr.add_argument("--label", default="pca_protocol", help="prefix for output files")
    pr.add_argument("--out", default="reports/figures", help="output directory ('' to skip)")
    pr.set_defaults(func=cmd_pca_protocol)

    lv = sub.add_parser("live", help="the daily PCA paper-trading job (docs/live_trading.md)")
    lsub = lv.add_subparsers(dest="live_command", required=True)
    lr = lsub.add_parser("run", help="decide after the close and send market-on-open orders")
    _add_live_args(lr)
    lr.add_argument("--broker", choices=["dry-run", "sim", "alpaca"], default="dry-run")
    lr.add_argument("--as-of", default=None, help="decision date (default: last closed session)")
    lr.add_argument(
        "--live", action="store_true", help="Alpaca's LIVE endpoint (real money); default paper"
    )
    lr.add_argument("--ignore-window", action="store_true", help="send outside Alpaca's opg window")
    lr.set_defaults(func=cmd_live_run)
    lp = lsub.add_parser("report", help="paper P&L against the backtest, and tracking error")
    _add_live_args(lp)
    lp.add_argument("--markdown", default=None, help="append a markdown table to this file")
    lp.add_argument("--out", default="", help="directory for a chart and daily CSV")
    lp.set_defaults(func=cmd_live_report)
    return p


def main(argv: Sequence[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args))


if __name__ == "__main__":
    raise SystemExit(main())
