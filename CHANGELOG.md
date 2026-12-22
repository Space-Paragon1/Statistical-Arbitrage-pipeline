# Changelog

## Unreleased (v1.1: a forward track record)

### Paper trading

* The scheduled paper-trading workflow is on in this repository, with the `sim` broker (roadmap 6.1). The first run decided 2026-12-04: 491 eligible names, 15 factors, 55 long and 55 short, 111 orders on a $1M account. Each trading evening adds one commit to the `paper-trading-state` branch.

### Dashboard

* `app/`: a Streamlit dashboard with three tabs (roadmap 6.4). The pairs tab runs the real walk-forward backtest on simulated prices, the PCA tab reads the study's saved results, and the paper tab reads the `paper-trading-state` branch, with a committed snapshot if GitHub can't be reached. CI tests it from the requirements file the host installs. It is [live on Streamlit Community Cloud](https://statistical-arbitrage-pipeline-k6cxnquzk7zsbztl7dd8cy.streamlit.app/).

### Changed

* The submission page's pairs table and KO/PEP charts now come from the README's setup (2015–2024, out of sample 2022–2024) and the same `sarb backtest` run, replacing numbers from an older run on 2018–2025 (roadmap 6.2). KO/PEP is −0.49 [−1.61, 0.75] in both places.
* The README and submission page say the simulated account's 0.99998 tracking correlation comes from tests on synthetic data, and the README lists the live universe's fixed index membership (after 2026-08-10) as a limitation.

### Fixed

* Percent axes on the tearsheet's drawdown panel, the drawdown chart and the scaled cumulative chart rounded labels to whole percents, so ticks at −2.5% and −7.5% read "−2%" and "−8%". They now keep the decimals the axis range needs (`test_tearsheet_drawdown_labels_keep_half_percents`). The KO/PEP and portfolio figures are regenerated; their numbers are unchanged.

## 1.0.0: complete

Every item on the [roadmap](ROADMAP.md) is done. The steps that remain need an account or a licence and are listed in [docs/owner_actions.md](docs/owner_actions.md).

### What 1.0 contains

| Phase | Question | Result |
|---|---|---|
| Pairs (0.1–0.2) | Do textbook pairs have an out-of-sample edge? | No: FDR control kept the book flat in 26 of 28 quarters; KO/PEP out of sample −0.49. |
| PCA (0.3) | Does Avellaneda & Lee survive publication? | The signal does (gross 0.80), the profit doesn't (−1.54 at 5 bps). |
| Rescue (0.4) | Does trading less rescue it, under a pre-registered test? | No: holdout +0.34, CI includes zero, deflated Sharpe 0.12. |
| Execution (0.5) | Does the research code run unchanged in production? | Yes: bit-identical live/backtest weights; the sim tracks the backtest with a correlation of 0.99998. |

### New in 1.0

* **README** restructured: findings first, an architecture diagram, and how live trading works.
* **[docs/architecture.md](docs/architecture.md)**: design principles, module map, data flow for the study and a live run, timing conventions, state, and the testing strategy.
* **[docs/owner_actions.md](docs/owner_actions.md)**: the CRSP run, enabling scheduled paper trading, and optional PyPI and GitHub Pages publishing, with instructions.
* **Release workflow**: a `v*` tag builds the wheel and sdist, checks that the tag matches the package version, installs and smoke-tests the wheel, and creates a GitHub release with both files attached and this CHANGELOG section as its notes.
* **Submission page** refreshed with the pre-registered test and paper execution.

### Changed

* Packaging uses an SPDX license expression (`license = "MIT"`, setuptools ≥ 77). The old table form is deprecated, and setuptools stops building it in February 2027.

## 0.5.0: from research to paper execution

The research code now runs unchanged as a daily paper-trading job. Runbook: [docs/live_trading.md](docs/live_trading.md).

### New

* **One signal path.** The PCA strategy's daily loop is now `pca_step`, which advances an explicit `PCAState`. The backtest calls it for every day, and the live job calls it for one day (`pca_live_decision`). A parity test replays 160 days through the live path, with a short history and the state sent through JSON every day, and requires bit-identical weights.
* **`sarb live run`**: one decision after the close, then market-on-open orders. It does nothing if the day is already decided, and steps through missed days before trading. Brokers: `dry-run`, `sim` (the local paper broker, filling at the next open) and `alpaca` (Alpaca's paper API; the live endpoint needs `--live`).
* **Order planning and risk** (`sarb.live.orders`): whole shares netted against positions, flips split into a close and an open, the variant's no-trade band applied as the engine applies it. Checks on gross exposure, single-name weight, order size and turnover, plus a kill switch (`SARB_KILL_SWITCH`). A failed check blocks every order and is recorded.
* **State** (`sarb.live.state`): an atomically written JSON state with a schema version and the configuration's hash, plus one record per run.
* **Alpaca adapter** (`sarb.live.alpaca`): standard library only. Deterministic client order ids make resubmission safe. A refused order is recorded and the rest are sent; a server error stops the run, and a rerun is safe.
* **`sarb live report`**: realised paper P&L against the backtest engine's prediction for the same targets, with the annualised tracking error and correlation, as a table, markdown and a chart.
* **Scheduling**: `.github/workflows/paper-trading.yml`, off until `PAPER_TRADING_ENABLED` is set. It runs after 7 pm ET on trading days and keeps state and run records on the `paper-trading-state` branch. The runbook has a local cron example.
* **Container**: a `Dockerfile` (multi-stage, non-root) for research runs and the live job, built and smoke-tested in CI.

### Changed

* `volume_multiplier` sums each day's window in a fixed order, so its value doesn't depend on where the series starts. The v0.4 design results are unchanged to six decimals.
* `PaperBroker` gains `to_dict` / `from_dict`. `Order` gains `time_in_force` and `client_order_id`.
* New dependency: `tzdata`, for US Eastern time where the system has no zone database.

### Fixed during development

* The first version of the live band only held positions that already existed. The engine also declines to open a new position within the band of zero, which applies to most small hedge legs. The tracking report showed it as a 0.92 correlation with the backtest; after the fix it is 0.99998, and a test guards it.

## 0.4.0: a pre-registered attempt to rescue PCA stat-arb

v0.3 found the signal intact but eaten by costs. v0.4 tests whether trading less, plus the paper's own volume-adjusted signal, changes that, under a protocol committed before any of it was run ([docs/research_protocol.md](docs/research_protocol.md)). Write-up: [research note, v0.4 section](docs/research_note.md#can-it-be-rescued-a-pre-registered-test-v04).

### Result: not rescued

| Selected candidate (55% of variance, fixed hedge, volume-adjusted, band 0.5) | Design 2010–2017 | Holdout 2018–2025 |
|---|---:|---:|
| Net Sharpe, 5 bps, next-open fills | −0.48 | +0.34, 95% CI [−0.51, 1.03] |
| Deflated Sharpe, 10 trials (pass mark 0.95) | | 0.12 |
| Break-even cost per side | 2.7 bps | 8.2 bps |
| Net Sharpe with impact + 1 bp + borrow, at $1M / $10M / $100M / $1B | 0.10 / −0.22 / −1.23 / −4.41 | 0.63 / 0.49 / 0.04 / −1.42 |

All ten candidates lose money over the design period. The rule's pick is also the best on the holdout, but every candidate improves there by 0.65 to 1.52, so the period accounts for most of the gain.

### New

* `sarb pca-protocol`: runs the protocol end to end. It ranks the ten candidates on the design period, runs the selected one once on the holdout, applies the pass mark, and then runs the post-hoc holdout for every candidate and the capacity table. It writes the figures, three CSVs and a JSON verdict carrying a fingerprint of the price data.
* `sarb.research.registry`: an append-only trial registry ([docs/trials.csv](docs/trials.csv)) with a configuration hash per trial and a SHA-256 fingerprint of the data. `sarb pca --registry PATH` logs to it too.
* `sarb.backtest.costs.ImpactModel`: square-root market impact `coef · σ · √(trade$ / ADV)` per dollar traded, at a stated capital, with σ and ADV lagged one day. With no impact model, the engine's results are unchanged.
* No-trade band in `backtest_targets` / `backtest_weights`: a position within the band of its target is held rather than resized. Closing trades are always executed, and the decision uses only the book at decision time. A zero band reproduces the plain backtest exactly.
* `PCAConfig(volume_adjusted=True)`: the paper's §6 "trading time" signal. Returns in the residual regression are scaled by trailing volume over today's volume. `PCAConfig(no_trade_band=c)` sets the band to `c` stock legs.
* `sarb.data.crsp`: loads a WRDS CRSP daily stock file and S&P 500 membership spells into the study's panel and membership objects. Stocks are keyed by PERMNO, and a delisting return becomes a final overnight bar. `sarb pca --crsp-daily FILE --crsp-sp500 FILE` uses it.
* `backtest_targets(..., on_missing="liquidate")`: a holding whose prices stop (a delisting) is closed at its last price instead of raising an error.
* Charts: candidate ranking and net Sharpe against capital.

### Checked

* `sarb pca --variants paper_k15` still gives v0.3's numbers exactly: net Sharpe −1.54, 95% CI [−2.09, −1.00], gross 0.51 with next-open fills.

## 0.3.0: PCA statistical arbitrage on a point-in-time S&P 500

An out-of-sample test of Avellaneda & Lee (2010), the standard industrial form of stat-arb, written up in [docs/research_note.md](docs/research_note.md).

### Results (paper's parameters, 15 factors)

| | 2000–2007 (paper's period) | 2010–2025 (out of sample) |
|---|---:|---:|
| Gross Sharpe, same-close fills | 1.31 | 0.80 |
| Net Sharpe at 5 bps, next-open fills | −0.47 | −1.54, 95% CI [−2.09, −1.00] |
| Break-even cost per side, next-open fills | 3.6 bps | 1.3 bps |
| Best of 4 variants, deflated Sharpe | 0.17 | 0.00 |

The signal survives before costs but has decayed, and at roughly 38× annual turnover no variant survives realistic costs.

### New

* `sarb pca`: the paper's PCA residual strategy with its published parameters (252-day correlation matrix, 15 eigenportfolios or 55% of variance, 60-day OU fit, κ > 8.4, entry ±1.25, exits −0.50 / +0.75, centred s-scores, 5 bps per side). Reports every variant under three execution assumptions, a cost-sensitivity curve, break-even cost, results by year, a block-bootstrap CI, PSR, and a deflated Sharpe over the variants tried.
* `sarb.data.universe`: point-in-time S&P 500 membership rebuilt from a pinned Wikipedia revision (current constituents plus change log, walked backwards). Coverage of members with price data is reported per date.
* `sarb.data.ingest.load_yfinance_panel`: chunked download of adjusted close, adjusted open and dollar volume for hundreds of tickers, with retries and a list of tickers Yahoo no longer has.
* `sarb.backtest.engine.backtest_targets`: fills at the signal's own close (the usual academic assumption), the next open, or the next close; `break_even_cost_bps`.
* Point-in-time liquidity screen (trailing median dollar volume ≥ $5M). Besides tradability, it removes recycled tickers whose Yahoo history belongs to a different, tiny security.
* Charts: cost curve, Sharpe by year, volatility-scaled cumulative return, universe coverage.
* `sarb pca --save-panel DIR` / `--panel-dir DIR` freeze and replay the exact dataset offline.

### Fixed

* Cached price panels are read back as floats (whole-number prices previously came back as integers).

## 0.2.0: methodology audit

A line-by-line audit of v0.1 found several issues that changed results, not just code quality. Each is listed with its impact and the test that now guards it.

### Correctness fixes

| # | Issue in v0.1 | Impact | Fix | Guarded by |
|---|---|---|---|---|
| 1 | **Hedge-ratio units.** β came from a *price-level* regression (a share ratio) but was used as a *dollar* weight (`w_x = −β`). | For KO/PEP the share ratio is ~0.3 and the dollar ratio ~0.8, so roughly half the gross was an unintended net-long KO bet. The backtest did not trade the spread its z-score described. Same bug in `live/runner.py`. | `pair_weights` converts β to dollar weights with prices; the live runner sizes shares with ratio β. | `test_pair_pnl_equals_spread_pnl`, `test_target_shares_use_share_hedge_ratio` |
| 2 | **Lookahead in risk-managed allocation.** `correlation_aware_weights` was fit on the returns of the quarter being traded. | Portfolio weights used future returns. | Allocation estimated on TRAIN+VAL returns only. | `test_portfolio_walkforward_has_no_lookahead` |
| 3 | **Cointegration p-values.** Plain ADF on in-sample OLS residuals. | Anti-conservative: OLS picks the β that makes residuals look most stationary. KO/PEP over 2018–2025 shows naive p = 0.028 but Engle-Granger p = 0.091, which is *not* significant. | `engle_granger_test` uses MacKinnon cointegration critical values. | `test_engle_granger_is_more_conservative_than_naive_adf`, `test_engle_granger_rejects_independent_random_walks` |
| 4 | **FDR fallback.** If no pair passed Benjamini-Hochberg, the lowest p-values were traded anyway. | FDR control had no effect on what got traded. In practice ~26 of 28 quarters were fallback trades. | Strict by default; `fallback_to_lowest_p=True` / `--fallback` kept only for comparison. | `test_scan_report_strict_fdr` |
| 5 | **Drawdown breaker never re-armed.** It checked the worst-ever drawdown. | After one trip, trading was halted for the rest of the backtest. | Checks *current* drawdown; flattens for one quarter, then resumes from a fresh high-water mark. | `test_drawdown_breaker_rearms` |
| 6 | **Costs at quarter boundaries.** Each pair was backtested separately and sliced to the trade window. | Positions inherited from the validation period, or open at quarter end, were never charged entry/exit costs; no netting across pairs. | Pair books are summed into one asset-level weight matrix and simulated once. | `test_costs_charged_at_quarter_boundaries` |
| 7 | **Zero-padded warm-up.** The portfolio return series included ~2.5 years of zeros before the first trade window. | Diluted CAGR and Sharpe. | Results span the walk-forward period only. | `test_portfolio_runs_and_reports` |
| 8 | **"Ledoit-Wolf" was not Ledoit-Wolf.** It used an ad-hoc shrinkage intensity. | Mislabelled estimator. | Exact LW (2004) formula. | `test_ledoit_wolf_matches_sklearn` (1e-10) |
| 9 | **"Correlation-aware" weights ignored correlation.** Inverse-vol weights were scaled to a vol target, then renormalized (undoing the target). | Equivalent to capped inverse-vol. | Long-only minimum variance on the LW covariance. | `test_correlation_aware_weights_split_correlated_risk` |
| 10 | **Walk-forward path inconsistency.** Each day the state machine was re-run over all history with that day's β, so the "held" position came from a re-written past. Also O(n²). | Positions did not correspond to any path a live trader could follow; 2.2 s per 10-year backtest. | One persistent state machine; O(n) rolling moments give an identical z-score. **≈275× faster** (8 ms). | `test_time_varying_zscore_matches_full_recompute`, `test_live_signal_matches_backtest` |
| 11 | **Exit rule.** Exit required `abs(z) ≤ exit_z`. | A long entered at z = −3 stayed open if z jumped straight to +2.5. | One-sided exit: longs close once `z ≥ −exit_z`. | `test_overshoot_through_band_exits` |
| 12 | **IID bootstrap** on autocorrelated strategy returns. | Confidence intervals too narrow. | Stationary block bootstrap (default). | `test_block_bootstrap_is_wider_for_autocorrelated_returns` |
| 13 | **ML prefilter scaling.** `StandardScaler` was applied to `returns.T`, standardizing each *date* across tickers. | Distances were not correlation distances. | Per-ticker standardization over time (distance² = 2(1 − ρ)). | `test_features_encode_correlation_distance` |
| 14 | **Data loader** dropped every row where *any* ticker was missing. | One late-listing ticker silently truncated the whole panel. | Bounded forward-fill; leading NaNs kept; callers drop explicitly. | `test_yfinance_loader_caches_and_validates` |

### Before / after (same data, 2015–2024)

| | v0.1 | v0.2 |
|---|---|---|
| KO/PEP walk-forward OOS Sharpe (2022–2024) | −0.60 | −0.49, 95% CI [−1.61, 0.75] |
| Portfolio Sharpe: equal / vol-target / risk-managed | 0.02 / −0.05 / −0.39 *(fallback trades, zero-padded)* | −0.20 / −0.24 / −0.46 *(strict FDR, 6% in market)* |
| Same, with the v0.1 fallback behaviour | — | −0.50 / −0.44 / −0.43 |
| Single-pair walk-forward runtime | 2.2 s | 8 ms |
| Tests | 59 (30 s) | 113 (~15 s, 93% branch coverage), including lookahead-invariance and live-parity tests |

### New

* `sarb` CLI (`backtest`, `scan`, `portfolio`, `sweep`, `paper`) with `--prices-csv` for offline reproduction.
* Deflated / Probabilistic Sharpe Ratio; `sarb sweep` reports the DSR of the best parameter cell.
* Stop-loss (`stop_z`) and time stop (`max_holding`) with re-entry lockout.
* Kalman innovation variance and z-score; prior/posterior timing documented.
* Performance summary: Sortino, Calmar, drawdown duration, turnover, cost drag, trade statistics.
* Live runner carries per-pair state and nets orders across pairs sharing a ticker.
* On-disk price cache; tearsheet and heatmap figures; object-oriented matplotlib (no global backend switch).
* Packaging (`[build-system]`, typed, console script), GitHub Actions CI (3.10–3.13), ruff, mypy, pre-commit, Makefile.
* `bridgewater_submission.html`: results table, technical claims and charts corrected to match v0.2 (Engle-Granger p-values, corrected hedge units, no partial-fill or expanding-window claims).

### Breaking changes

* `walkforward_quarterly_portfolio` returns `PortfolioBacktest(returns, meta, weights)` instead of a 2-tuple.
* `correlation_aware_weights(returns, max_weight)` no longer takes `target_vol`.
* `RiskLimits.short_borrow_cost_bps` moved to `WFConfig.short_borrow_cost_bps` (it is a cost, not a limit).
* `scan_pairs` no longer falls back to the lowest p-values unless `fallback_to_lowest_p=True`.

## 0.1.0

Initial release.
