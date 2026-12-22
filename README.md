# Statistical Arbitrage Research Pipeline

[![CI](https://github.com/Space-Paragon1/Statistical-Arbitrage-pipeline/actions/workflows/ci.yml/badge.svg)](https://github.com/Space-Paragon1/Statistical-Arbitrage-pipeline/actions/workflows/ci.yml)
[![Python](https://img.shields.io/badge/python-3.10%E2%80%933.13-blue)](pyproject.toml)
[![Typed](https://img.shields.io/badge/typing-mypy-informational)](https://mypy-lang.org/)
[![Lint](https://img.shields.io/badge/lint-ruff-informational)](https://docs.astral.sh/ruff/)
[![Live demo](https://img.shields.io/badge/demo-live-brightgreen)](https://statistical-arbitrage-pipeline-k6cxnquzk7zsbztl7dd8cy.streamlit.app/)
[![License: MIT](https://img.shields.io/badge/license-MIT-green)](LICENSE)

A statistical-arbitrage research pipeline (pairs trading and PCA residual reversion) built around one question: **does the edge survive honest testing?** It covers everything from point-in-time data to a scheduled paper-trading job that runs the research code unchanged.

Most stat-arb backtests answer a different question: can I find a strategy and parameters that looked good? This pipeline is built so that it can tell you **not** to trade. Every number below is out of sample, each claim about rigor is enforced by a named test, and the one attempt to rescue a strategy was pre-registered before it was run.

**[Try the live dashboard](https://statistical-arbitrage-pipeline-k6cxnquzk7zsbztl7dd8cy.streamlit.app/)**: run a backtest in your browser, nothing to install.

## Findings at a glance

| Question | Answer | Details |
|---|---|---|
| Do textbook pairs have an out-of-sample edge? | **No.** FDR control kept the book flat in 26 of 28 quarters, and KO/PEP's out-of-sample Sharpe is −0.49. | [Pairs results](#pairs-trading-results-20152024-daily-out-of-sample) |
| Does Avellaneda & Lee's PCA stat-arb survive publication? | **The signal does, the profit doesn't.** Gross Sharpe 0.80 over 2010–2025, but −1.54 after the paper's own 5 bps. The same code reproduces the paper's period (gross 1.31, 2000–2007). | [Research note](docs/research_note.md) |
| Can it be rescued by trading less? *(pre-registered)* | **No.** The break-even cost rises from 1.3 to 8.2 bps, but the holdout Sharpe of +0.34 has a CI that includes zero and a deflated Sharpe of 0.12. Under market impact it stops working between $10M and $100M. | [Protocol](docs/research_protocol.md), [results](docs/research_note.md#can-it-be-rescued-a-pre-registered-test-v04) |
| Does the research code run unchanged in production? | **Yes.** The backtest and the live job share one step function. The live path reproduces the backtest's weights bit for bit, and in tests on synthetic data a simulated account tracks the backtest with a correlation of 0.99998. A forward record on market data has been building since December 2026. | [Live trading](#live-trading-paper), [runbook](docs/live_trading.md) |

## Architecture

```mermaid
flowchart LR
    subgraph data["Point-in-time data"]
        prices["Prices<br/>Yahoo or CRSP"]
        members["S&P 500 membership<br/>from the change log"]
    end
    subgraph strategy["Strategies"]
        pairs["Pairs<br/>Engle-Granger, BH-FDR"]
        pca["PCA residuals<br/>pca_step(state)"]
    end
    subgraph research["Research"]
        engine["Backtest engine<br/>fills, costs, impact, band"]
        stats["Bootstrap CI, PSR,<br/>deflated Sharpe"]
        protocol["Pre-registered protocol<br/>and trial registry"]
    end
    subgraph live["Paper trading"]
        job["sarb live run"]
        risk["Orders and<br/>risk checks"]
        broker["dry-run / sim / Alpaca"]
        report["sarb live report"]
    end
    prices --> pairs & pca
    members --> pca
    pairs --> engine
    pca --> engine --> stats --> protocol
    pca -->|same step function| job --> risk --> broker
    broker -->|equity| report
    engine -->|prediction| report
```

Module map, data flow and timing conventions: [docs/architecture.md](docs/architecture.md).

---

## Headline study: does Avellaneda & Lee (2010) survive publication?

Avellaneda & Lee's PCA strategy trades every stock against the market's main statistical factors and reports a net Sharpe of **1.44 over 1997–2007**. I re-ran it with the paper's own parameters, unchanged, on a **point-in-time S&P 500** (membership rebuilt from the index change log) over **2010–2025**, which starts after the paper's sample ends. Full write-up: **[docs/research_note.md](docs/research_note.md)**.

| 15 factors (paper's headline spec), 2010–2025 | Same-close fills (paper's assumption) | Next-open fills |
|---|---:|---:|
| Sharpe before costs | 0.80 | 0.51 |
| Sharpe after 5 bps per side (paper's cost) | −1.23 | **−1.54** [95% CI −2.09, −1.00] |
| Break-even cost per side | 2.0 bps | 1.3 bps |
| Turnover | 38× / yr | 38× / yr |

The reversion signal is still there before costs, but the strategy trades about 38 times its capital a year and breaks even at 1–2 bps per side. None of the four variants survives the paper's cost assumption; the best breaks even at 2.7 bps and has a deflated Sharpe of 0.00. Charging costs the way the paper's P&L equation does (stock legs only, at entry and exit) still gives −0.24, so the result isn't an artefact of a harsher cost model.

![Net Sharpe vs cost](docs/figures/pca_2010_2025_cost_curve.png)

### Can it be rescued? A pre-registered test (v0.4)

Trying variants until one works proves nothing, so the rescue attempt was fixed in advance ([protocol](docs/research_protocol.md), committed before any of it ran). There were ten candidates: v0.3's four, plus six that add a no-trade band and the paper's own volume-adjusted signal. A fixed rule picked the best on **2010–2017**, and only that one was run, once, on **2018–2025**.

| Selected: 55% of variance, hedge fixed at entry, volume-adjusted, band 0.5 | Design 2010–2017 | Holdout 2018–2025 |
|---|---:|---:|
| Net Sharpe, 5 bps, next-open fills | −0.48 | **+0.34** [95% CI −0.51, 1.03] |
| Break-even cost per side | 2.7 bps | 8.2 bps |
| Turnover | 19× / yr | 19× / yr |
| Deflated Sharpe (10 trials); pass mark 0.95 | | **0.12** |

**Not rescued.** Trading less raised the break-even from 1.3 to about 8 bps, but the holdout result is not distinguishable from luck after ten trials. Run after the verdict, every candidate does better on 2018–2025 (by 0.65 to 1.52), so most of the improvement is the period, not the design. Under square-root market impact, the strategy stops working between $10M and $100M of capital. Details: [research note](docs/research_note.md#can-it-be-rescued-a-pre-registered-test-v04).

![Design-period ranking](docs/figures/pca_protocol_design_ranking.png)

<details>
<summary>Cumulative returns, Sharpe by year, and universe coverage</summary>

![Costs vs gross signal](docs/figures/pca_2010_2025_cumulative.png)
![Sharpe by year](docs/figures/pca_2010_2025_yearly.png)
![Universe coverage](docs/figures/pca_2010_2025_coverage.png)

</details>

## Pairs trading results (2015–2024, daily, out of sample)

```
data ─▶ prefilter ─▶ Engle-Granger ─▶ BH-FDR ─▶ rank on VAL ─▶ deflate ─▶ size & allocate ─▶ asset-level engine
         (TRAIN)       (TRAIN)        (all pairs)   (frozen β)     (DSR)      (TRAIN+VAL only)    (costs, borrow, netting)
```

### 1. On a 16-ticker US universe, the pipeline declines to trade, and that is the right call

The quarterly walk-forward portfolio selects pairs on two years of training data plus six months of validation, then trades the next quarter. In **26 of 28 quarters** no pair survived Benjamini-Hochberg FDR control, so the book stayed flat. If you force it to trade the lowest p-values anyway (the "fallback" that v0.1 used silently), it is in the market 91% of the time and draws down 29%.

![Strict FDR vs fallback](docs/figures/fdr_discipline.png)

| Portfolio (vol-targeted) | Sharpe | CAGR | Max DD | Time in market | Turnover / yr |
|---|---:|---:|---:|---:|---:|
| Strict BH-FDR (default) | −0.24 | −0.5% | −7.2% | 6% | 0.9× |
| Fallback: lowest p-values | −0.44 | −4.0% | −29.3% | 91% | 24.1× |

Every quarter's selection is logged in [`docs/figures/portfolio_vol_target_quarters.csv`](docs/figures/portfolio_vol_target_quarters.csv): candidates, pairs tested, FDR survivors, pairs traded, sizes and breaker state.

The two quarters that did pass FDR (Q4 2021 and Q1 2022) were trained on windows that contained the COVID crash. PEP-vs-index pairs looked cointegrated in that window but weren't afterwards, which is a textbook structural break.

### 2. KO/PEP, the textbook pair, has no out-of-sample edge, and it isn't a parameter problem

| KO/PEP walk-forward (daily OLS refit) | In-sample 2015–2021 | Out-of-sample 2022–2024 |
|---|---|---|
| Engle-Granger p-value | **0.026** | — |
| Sharpe [95% stationary-bootstrap CI] | — | **−0.49** [−1.61, 0.75] |
| Probabilistic Sharpe Ratio P(SR > 0) | — | 0.20 |
| Hit rate / avg trade | — | 73% / −0.57% (many small wins, few large losses) |

All 25 `(z_lookback, entry_z)` configurations lose money out of sample. The best cell's Sharpe (−0.02) is below the **0.44** you'd expect from the best of 25 skill-less strategies by luck alone, giving a **Deflated Sharpe Ratio of 0.22**.

![Parameter sweep](docs/figures/KO_PEP_sweep.png)

<details>
<summary>KO/PEP tearsheet and positions</summary>

![KO/PEP tearsheet](docs/figures/KO_PEP_tearsheet.png)
![KO/PEP positions](docs/figures/KO_PEP_positions.png)

</details>

Reproduce everything above with `make results` (downloads once, then caches under `data/cache/`).

---

## Live trading (paper)

`sarb live run` runs the PCA strategy once a day after the close:

1. It loads the saved state. If the day was already decided it stops, and it steps through any missed days without trading.
2. It decides with **the backtest's own step function**, so the weights are the ones the backtest would hold.
3. It turns them into whole-share orders against the account, with the variant's no-trade band and pre-trade risk checks (gross exposure, name weight, order size, turnover, kill switch).
4. It sends market-on-open orders, the fill the backtest's `next_open` execution assumes, through a dry run, a local simulated account or **Alpaca's paper API**.
5. It records everything and saves the state atomically.

`sarb live report` then compares the account's P&L with what the backtest engine predicts for the same targets, and reports the tracking error. A GitHub Actions workflow runs the job every trading evening and commits each run to a `paper-trading-state` branch. In this repository it has run on the simulated broker since 4 December 2026, so a forward track record is building there; in a fork it is off until enabled. A Dockerfile packages it.

```bash
sarb live run --broker sim         # or dry-run (default), or alpaca with paper keys
sarb live report --out reports/live
```

Setup, safety controls, failure modes and recovery: **[docs/live_trading.md](docs/live_trading.md)**.

---

## What makes it rigorous

Every guarantee below is enforced in code **and** checked by a named test.

| Guarantee | How it is enforced | Test |
|---|---|---|
| **No lookahead** | Hedge params at *t* are fit on `[t−T, t)`; positions are lagged one bar; portfolio sizing and allocation use TRAIN+VAL only | [`test_lookahead.py`](tests/test_lookahead.py) corrupts every price after date *T* and requires **bit-identical** output up to *T* for the pair backtest (OLS and Kalman) and the full portfolio walk-forward; `test_signals_have_no_lookahead` does the same for the PCA strategy |
| **No survivorship by construction** | PCA universe = index members *on each date*, rebuilt from the S&P 500 change log; the share of members without free price history is reported, not hidden | `test_membership_walks_the_change_log_backwards` (leavers, joiners, re-joiners) |
| **Faithful replication** | Avellaneda & Lee's parameters unchanged; vectorised implementation | `test_fit_day_matches_reference_implementation` (slow stock-by-stock re-implementation of the paper's appendix, to 1e-8) |
| **Hedges really hedge** | Each position is hedged with its eigenportfolio betas, netted across stocks | `test_hedged_book_has_zero_in_sample_factor_exposure` (to 1e-12) |
| **Execution realism** | Same-close, next-open or next-close fills; next open splits the day into overnight and intraday returns | `test_next_open_equals_close_when_no_overnight_moves`, `…_equals_next_close_when_no_intraday_moves` |
| **Backtest = live** | One signal path per strategy, shared by the backtest and the live job: `compute_pair_signals` + `next_state` for pairs, `pca_step` over an explicit state for PCA | `test_live_signal_matches_backtest` (pairs); `test_live_replay_reproduces_the_backtest_exactly` replays 160 days through the PCA live path, with a short history and the state sent through JSON every day, and requires **bit-identical** weights |
| **No result-driven research** | Phase 3's candidates, selection rule and pass mark were committed before any of it ran; every trial is logged with a configuration hash and a data fingerprint | `test_selection_follows_the_rule`, `test_verdict_applies_both_criteria`, `test_registry_records_every_trial_in_order` |
| **Realistic costs** | Square-root market impact from volatility and volume known before the trade; a no-trade band that never uses the fill price | `test_impact_scales_with_size_to_the_power_one_and_a_half`, `test_impact_uses_estimates_from_before_the_trade`, `test_band_backtest_has_no_lookahead` |
| **Safe execution** | Runs are idempotent per date, client order ids make resent orders duplicates, a failed check or the kill switch blocks every order, the live endpoint needs explicit consent | `test_dry_run_plans_records_and_is_idempotent`, `test_resubmitting_the_same_order_does_not_double_trade`, `test_kill_switch_blocks_everything_and_the_day_can_be_rerun`, `test_paper_is_the_default_and_live_needs_explicit_consent` |
| **Live tracks the backtest** | A report compares the paper account with the engine's prediction for the same targets | `test_sim_fills_at_the_next_open_and_tracks_the_backtest` (correlation > 0.999) |
| **Correct hedge units** | β from a price regression is a *share* ratio and is converted to dollar weights with prices | `test_pair_pnl_equals_spread_pnl`: engine P&L ≡ ΔSpread / gross notional, to 1e-12 |
| **Valid cointegration p-values** | Engle-Granger test with MacKinnon critical values, not plain ADF on fitted residuals | `test_engle_granger_rejects_independent_random_walks` (≈5% size), `…_more_conservative_than_naive_adf` |
| **Multiple-testing control** | Benjamini-Hochberg across *all* tested pairs; strict by default (no silent fallback) | `test_benjamini_hochberg_matches_statsmodels`, `test_scan_report_strict_fdr` |
| **Selection-bias haircut** | Deflated Sharpe Ratio (Bailey & López de Prado, 2014) on every selected pair and parameter sweep | `test_probabilistic_and_deflated_sharpe`, `test_parameter_sweep_deflates_best_cell` |
| **Honest costs** | One asset-level engine with drift-adjusted turnover, cross-pair netting, quarter-boundary entries/exits and short borrow | `test_backtest_weights_hand_computed`, `test_costs_charged_at_quarter_boundaries` |
| **Honest uncertainty** | Stationary block bootstrap (Politis & Romano, 1994) for autocorrelated returns | `test_block_bootstrap_is_wider_for_autocorrelated_returns` |
| **Real shrinkage** | Exact Ledoit-Wolf (2004) estimator, no sklearn dependency | `test_ledoit_wolf_matches_sklearn` (to 1e-10) |
| **Risk controls that work** | Drawdown breaker on *current* drawdown with re-arming; daily gross-exposure cap | `test_drawdown_breaker_rearms`, `test_gross_exposure_cap` |

219 tests, 94% branch coverage, about 35 s, all on synthetic data with no network. CI runs ruff, mypy and pytest on Python 3.10–3.13 and builds the Docker image.

---

## Methodology

### Model and timing

For a pair (Y, X), each day *t* the pipeline:

1. fits `Y = α + β·X` on the previous `T` days, `[t−T, t)` (rolling OLS, or the one-step-ahead prior of a Kalman filter);
2. computes the spread `sₜ = Yₜ − αₜ − βₜXₜ` and its z-score over a trailing window evaluated with **today's** parameters (O(n) via rolling moments; tested equal to brute-force recomputation);
3. updates a position state machine at the close: enter at |z| ≥ `entry_z`, take profit once z reverts past `exit_z`, plus optional `stop_z` stop-loss and `max_holding` time stop (with re-entry lockout);
4. **holds that position over the next bar**. One unit of spread is +1 share of Y and −β shares of X, so dollar weights are `(P_Y, −β·P_X)` scaled to the target gross leverage.

```
close t-1                     close t                       close t+1
   │  params fit on [t-T, t)     │  observe z_t, decide pos      │
   │──── hold pos_{t} ──────────▶│──── hold pos_{t+1} ──────────▶│
                                 trade at close t, cost booked on bar t+1
```

### Pair selection (`sarb scan`, and every quarter in `sarb portfolio`)

1. **Prefilter** on TRAIN returns: |correlation| ≥ threshold, or OPTICS/DBSCAN clustering on standardized returns (`--prefilter ml`).
2. **Engle-Granger** cointegration p-value on TRAIN prices.
3. **Benjamini-Hochberg** at `q` across every tested pair. If nothing survives, nothing is traded.
4. **Rank** survivors by VALIDATION Sharpe with the hedge ratio frozen from TRAIN, and report each one's **Deflated Sharpe** given the number of pairs tried.

### Portfolio construction (`sarb portfolio`)

* Per-pair **volatility targeting** estimated on TRAIN+VAL returns.
* Allocation: equal weight, or **long-only minimum variance on the Ledoit-Wolf covariance** (correlated pairs share a risk budget).
* Per-pair caps, a **daily gross-exposure cap**, and a **drawdown breaker** that flattens for one quarter, then re-arms from a fresh high-water mark.
* Pair books are summed into a dated **asset-level weight matrix** and simulated once, so costs reflect real trades, including netting when two pairs share a ticker.

### PCA residual strategy (`sarb pca`)

Avellaneda & Lee (2010), with the paper's parameters. Each day, for the stocks that are index members, liquid (trailing median dollar volume ≥ $5M) and have a full year of returns:

1. take the correlation matrix of the last 252 daily returns; its top 15 eigenvectors (or as many as explain 55% of variance), divided by each stock's volatility, are the eigenportfolios;
2. regress each stock's last 60 returns on the eigenportfolio returns and fit an AR(1) to the cumulative residual, giving mean-reversion speed `κ` and an s-score (distance from equilibrium in standard deviations, means centred across stocks);
3. trade only stocks with `κ > 252/30`: open at |s| > 1.25, close longs at s > −0.50 and shorts at s < 0.75, and close any trade whose stock fails the `κ` test;
4. hold $1 of the stock against −β dollars of each eigenportfolio, with all hedges netted into one weight vector.

### Cost model

`cost = turnover × (fee_bps + slippage_bps)`, where turnover is `Σ|wₜ − w̃ₜ₋₁|` and `w̃` is yesterday's weights after drifting with yesterday's returns. Holding shares costs nothing; only real trades do. Short borrow is charged daily on short notional (`--borrow-bps`, annualized).

Optionally, a square-root market-impact term `coef · σ · √(trade$ / ADV)` per dollar traded is added at a stated capital, with σ and ADV taken from the 20 days before the trade ([`backtest/costs.py`](src/sarb/backtest/costs.py)). A no-trade band leaves a position alone while it is within the band of its target. Closing trades always go through, and the decision uses only the book at decision time. Delisted holdings can be liquidated at their last price (`on_missing="liquidate"`).

---

## Dashboard

**[Open the live dashboard](https://statistical-arbitrage-pipeline-k6cxnquzk7zsbztl7dd8cy.streamlit.app/)**, an interactive version of the results ([`app/`](app/)): run the pairs backtest on simulated prices, move the trading cost in the PCA study, and see the paper account's latest state. If it has gone to sleep, it takes a moment to wake up. To run it locally:

```bash
pip install -r app/requirements.txt
streamlit run app/streamlit_app.py
```

It needs no API keys and doesn't call Yahoo. To host your own copy, see [owner actions](docs/owner_actions.md#5-host-the-dashboard).

---

## Quickstart

```bash
pip install -e ".[all]"          # Python 3.10+

sarb backtest                     # KO/PEP walk-forward, OOS metrics, bootstrap CI, figures
sarb backtest --hedge kalman --stop-z 3.5 --max-holding 90
sarb scan                         # FDR-controlled universe scan, evaluated on an untouched test set
sarb portfolio                    # quarterly walk-forward portfolio: equal / vol-target / risk-managed
sarb sweep                        # parameter grid with a deflated-Sharpe haircut
sarb paper                        # replay history through the live runner and paper broker
sarb pca                          # Avellaneda-Lee on a point-in-time S&P 500, 2010-2025 (~5 min)
sarb pca --start 2000-01-01 --end 2007-12-31   # the paper's own period, as a sanity check
sarb pca-protocol                 # v0.4: pre-registered design/holdout test, logs every trial to docs/trials.csv
sarb pca --crsp-daily dsf.csv.gz --crsp-sp500 msp500list.csv  # survivorship-free run on a WRDS CRSP export
sarb live run --broker sim        # the daily paper-trading job (docs/live_trading.md)
sarb live report                  # paper P&L against the backtest, and tracking error
sarb <command> --help             # every option
```

Every pairs command accepts `--prices-csv path.csv` (wide Date × ticker) for fully offline, frozen-data reproduction; `sarb pca --save-panel DIR` freezes its dataset and `--panel-dir DIR` replays it. The old `scripts/*.py` entry points still work as thin wrappers around the CLI.

The library is importable directly:

```python
from sarb.data.ingest import load_yfinance_prices
from sarb.backtest.walkforward import walkforward_pairs_backtest
from sarb.metrics.performance import performance_summary

px = load_yfinance_prices(["KO", "PEP"], "2015-01-01", "2025-01-01")
bt = walkforward_pairs_backtest(
    px,
    "KO",
    "PEP",
    train_lookback=504,
    z_lookback=60,
    entry_z=2.0,
    exit_z=0.5,
    fee_bps=1.0,
    slippage_bps=0.5,
)
performance_summary(bt.loc["2022":])
```

---

## Project layout

```
src/sarb/
├── cli.py                    # `sarb` command-line entry point
├── config.py                 # defaults and the research universe
├── data/
│   ├── ingest.py             # Yahoo Finance / CSV loaders; chunked OHLC panel with retries
│   ├── universe.py           # point-in-time S&P 500 membership from the index change log
│   └── crsp.py               # WRDS CRSP daily + S&P 500 membership, delisting returns, PERMNO keys
├── features/
│   ├── spread.py             # rolling OLS hedge, O(n) time-varying z-score, shared signal path
│   └── kalman.py             # online Kalman hedge ratio (prior/posterior timing documented)
├── strategy/
│   ├── pairs.py              # entry/exit/stop/time-stop state machine (shared with live)
│   └── pca_residual.py       # Avellaneda-Lee eigenportfolios, OU s-scores, netted hedges
├── backtest/
│   ├── engine.py             # asset-level weight engine; fills, no-trade band, delisting liquidation
│   ├── costs.py              # square-root market impact from trailing volatility and ADV
│   └── walkforward.py        # daily-refit single-pair walk-forward backtest
├── research/
│   ├── select_pairs.py       # prefilter → Engle-Granger → BH-FDR → rank → DSR
│   ├── walkforward_portfolio.py  # quarterly multi-pair walk-forward portfolio
│   ├── sweep.py              # parameter grid + deflated Sharpe of the best cell
│   ├── pca_study.py          # the Avellaneda-Lee out-of-sample study behind `sarb pca`
│   ├── pca_protocol.py       # the pre-registered design/holdout test behind `sarb pca-protocol`
│   ├── registry.py           # append-only trial registry (config hash, data fingerprint)
│   └── ml_select.py          # OPTICS/DBSCAN prefilter on correlation distance
├── stats/
│   ├── cointegration.py      # Engle-Granger (MacKinnon), ADF, OU half-life
│   ├── multiple_testing.py   # Benjamini-Hochberg
│   ├── bootstrap.py          # stationary block bootstrap CIs
│   └── sharpe_inference.py   # PSR, deflated Sharpe, expected max Sharpe
├── portfolio/vol_target.py   # per-pair volatility targeting
├── risk/
│   ├── covariance.py         # Ledoit-Wolf shrinkage, long-only min-variance weights
│   └── limits.py             # position/gross caps, re-arming drawdown breaker, borrow
├── live/
│   ├── pca_live.py           # the daily PCA job: decide, plan, check, send, record; tracking report
│   ├── orders.py             # whole-share order planning and pre-trade risk checks
│   ├── state.py              # atomic JSON state with schema version and config hash
│   ├── alpaca.py             # Alpaca paper API (REST, standard library), market-on-open orders
│   └── broker.py, paper_broker.py, runner.py   # broker interface, paper broker, pairs runner
└── viz/                      # tearsheet, spread/z-score, heatmap (object-oriented matplotlib)

tests/                        # 219 tests, all synthetic data, no network
notebooks/01_eda_pairs.ipynb  # guided walkthrough, including why naive ADF over-rejects
scripts/make_readme_figures.py
```

## Development

```bash
make install     # editable install with dev extras
make check       # ruff + format check + mypy + pytest (what CI runs)
make results     # regenerate README figures and numbers
pre-commit install
```

## Limitations and next steps

* **Survivorship bias.** The pairs universe is today's familiar large caps and ETFs. The PCA study uses point-in-time index membership, but Yahoo drops delisted companies, so 33% of 2010's members (3% of 2025's) have no price history and can't be traded. That most likely flatters the strategy. The pipeline can load a WRDS CRSP export with delisting returns (`--crsp-daily`, `--crsp-sp500`), but running it needs a WRDS licence.
* **Small universe.** 16 tickers give 120 pairs. Sector- or industry-matched candidates over a broad universe is the natural next step, with FDR control doing more work as the number of tests grows.
* **Execution.** Pairs fills happen at the signal close (a market-on-close assumption); the PCA study also reports next-open and next-close fills. Headline costs are linear in turnover; square-root impact and a borrow fee are a secondary analysis with a literature coefficient, not one calibrated to real fills. There is no borrow-availability constraint in the backtest; in paper trading, Alpaca's refusals are recorded per order.
* **Live universe.** The paper-trading job takes S&P 500 membership from a pinned Wikipedia revision, the last with the change-log table, so index changes after 10 August 2026 are not tracked: names removed since then stay eligible while they still trade (acquired or delisted ones drop out for lack of prices), and names added since then are never traded.
* **Engle-Granger asymmetry.** EG tests Y on X only. Johansen's test is symmetric and handles baskets of more than two assets.
* **Structural breaks.** The test above caught the COVID-era false positives after the fact. A break test such as CUSUM on the spread, or a regime filter, could catch them before trading.

See [CHANGELOG.md](CHANGELOG.md) for each release, including the v0.2 methodology corrections and their before/after impact; [docs/research_note.md](docs/research_note.md) for the PCA study; [docs/live_trading.md](docs/live_trading.md) for the paper-trading runbook; [ROADMAP.md](ROADMAP.md) for the plan, with what is done; and [docs/owner_actions.md](docs/owner_actions.md) for the steps that need an account or licence (CRSP, Alpaca keys, PyPI).

## License

MIT. See [LICENSE](LICENSE).
