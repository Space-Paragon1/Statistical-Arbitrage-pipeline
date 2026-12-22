# Roadmap

This project answers two questions, and every item below serves one of them.

1. **Research.** Does equity statistical arbitrage survive honest testing, and if not, exactly why?
2. **Engineering.** Can a research signal be taken to (paper) execution with the same guarantees the backtest has: no lookahead, one code path, and costs that match real trades?

**Definition of done for every item:** code, tests and docs; `make check` green locally and in CI; on `main` (through a pull request up to v0.4, and committed directly to `main` from v0.5, at the owner's request). An item is checked only when all of that is true.

Legend: `[x]` done · `[ ]` to do · `[~]` done in the repo, but finishing it needs an owner action (an account or credentials the code cannot have).

---

## Phase 0 — Foundations (v0.1–v0.2) ✅

- [x] **0.1** Installable, typed package (`src/sarb`) with a `sarb` command-line tool; MIT licence.
- [x] **0.2** CI on Python 3.10–3.13 (ruff, ruff format, mypy, pytest with an 85% coverage gate), pre-commit, Makefile.
- [x] **0.3** Yahoo Finance and CSV loaders with an on-disk cache; offline replay with `--prices-csv`.
- [x] **0.4** One asset-level weight engine: drift-adjusted turnover, netting across positions, short-borrow carry.
- [x] **0.5** Statistics: Engle-Granger with MacKinnon critical values, Benjamini-Hochberg, stationary block bootstrap, probabilistic and deflated Sharpe ratios, exact Ledoit-Wolf.
- [x] **0.6** Rigor tests: lookahead invariance (corrupting future prices leaves the past bit-identical) and backtest/live parity.

## Phase 1 — Pairs trading study (v0.2) ✅

- [x] **1.1** Walk-forward pair backtest with OLS or Kalman hedges, stop-loss and time stop.
- [x] **1.2** FDR-controlled pair selection; deflated Sharpe on selection and parameter sweeps.
- [x] **1.3** Quarterly walk-forward portfolio: volatility targeting, Ledoit-Wolf minimum variance, caps, re-arming drawdown breaker.
- [x] **1.4** Methodology audit: 14 corrections, each guarded by a named test (CHANGELOG 0.2.0).
- [x] **1.5** Result: no out-of-sample edge on 16 tickers (flat in 26 of 28 quarters; KO/PEP OOS Sharpe −0.49).

## Phase 2 — PCA statistical arbitrage replication (v0.3)

- [x] **2.1** Point-in-time S&P 500 membership rebuilt from the index change log, with per-date coverage.
- [x] **2.2** Chunked multi-ticker price panel (adjusted open and close, dollar volume) and a point-in-time liquidity screen.
- [x] **2.3** Avellaneda & Lee (2010) with the paper's parameters, checked against a slow reference implementation of its appendix.
- [x] **2.4** Execution modes (same close, next open, next close) and break-even cost.
- [x] **2.5** Study runner, `sarb pca`, figures and [research note](docs/research_note.md).
- [x] **2.6** Merged to `main` (PR #2).
- [x] **2.7** Submission page updated with the PCA study.

## Phase 3 — Can the signal survive costs? (v0.4) ✅

The v0.3 result is "signal yes, profit no: it breaks even at 1–3 bps". Phase 3 tests the three things that could change that, under a protocol fixed before any new result is seen.

- [x] **3.1 Research protocol.** `docs/research_protocol.md`, committed before any Phase 3 result is run: a design period (2010–2017) and a holdout (2018–2025); a fixed list of candidates; one selection rule (design-period net Sharpe, next-open fills, 5 bps); the holdout run once; a deflated Sharpe that counts every trial, including v0.3's four.
- [x] **3.2 Trial registry.** Every study run appends its variants to `docs/trials.csv` (variant, config hash, period, metrics), so the trial count behind each deflated Sharpe can be audited.
- [x] **3.3 Realistic cost model.** Cost per trade = fixed bps + square-root market impact (`coef · σ · √(trade / ADV)`) at a stated capital level, with σ and ADV known before the trade, plus an annual borrow fee on shorts. The linear model stays a special case. Tests: zero impact reproduces the linear engine exactly; doubling the trade size scales impact per dollar by √2.
- [x] **3.4 Volume-adjusted signal.** The paper's §6 "trading time" s-scores (returns scaled by trailing volume over today's volume), tested against a direct computation.
- [x] **3.5 Turnover control.** A no-trade band in the execution layer: positions are traded to target only when they are further than the band from it; exits are always executed. The hold decision uses only information available at decision time. Tests: a zero band reproduces the plain backtest exactly, and the decision is lookahead-free.
- [~] **3.6 Survivorship-free data adapter.** Load a WRDS CRSP daily export (including delisting returns) and CRSP S&P 500 membership into the same panel and membership objects the study uses; the engine can liquidate a holding whose prices stop. Tested on synthetic CRSP-format files.
  `[~]` Running the study on CRSP needs WRDS access.
- [x] **3.7 Run the protocol and report.** Design-period ranking, one holdout run, capacity curve (net Sharpe against capital under the impact model), a new section in the research note, CHANGELOG 0.4.0.
  Result: **not rescued.** The selected candidate (55% of variance, fixed hedge, volume-adjusted, band 0.5) has a holdout net Sharpe of +0.34 (95% CI −0.51 to 1.03) and a deflated Sharpe of 0.12. Its break-even rose from 1.3 to 8.2 bps. See the [research note](docs/research_note.md#can-it-be-rescued-a-pre-registered-test-v04).

## Phase 4 — From research to paper execution (v0.5) ✅

- [x] **4.1 One PCA signal path.** The daily loop becomes a step function over an explicit, serialisable state, used by both the backtest and live trading. Parity test: replaying history day by day through the live path, with the state saved to disk and reloaded every day, reproduces the backtest's weights exactly.
- [x] **4.2 Persistent state.** JSON state with a schema version, written atomically; idempotent per trading date (a second run for the same date does nothing).
- [x] **4.3 Order planning and pre-trade risk.** Target weights × equity → whole-share orders netted against broker positions, with a minimum order size; position flips split into close and open orders. Checks before anything is sent: gross exposure, per-name weight, order notional and turnover caps, and a kill switch. Any failure blocks every order and is recorded.
- [x] **4.4 Alpaca broker adapter.** Account, positions, market-on-open orders, order status and the trading calendar over Alpaca's REST API. The paper endpoint is the default; the live endpoint is refused unless explicitly enabled. Client order ids make resubmission safe. Tests use a fake transport, so there is no network.
- [x] **4.5 `sarb live` command.** `dry-run` (default: plan and record, send nothing), `sim` (the paper broker) and `alpaca`. Each run writes a record: signals, risk checks, orders and broker responses.
- [~] **4.6 Scheduling.** A GitHub Actions workflow, off until a repository variable enables it, that runs after 7 pm ET on trading days (the window in which Alpaca accepts market-on-open orders) and carries state between runs; a local cron example.
  `[~]` Needs Alpaca paper keys stored as repository secrets.
- [x] **4.7 Monitoring.** `sarb live report`: realised paper P&L against what the backtest engine predicts for the same targets on the same days, and the tracking error between them.
- [x] **4.8 Container.** A Dockerfile for research runs and the live job, built in CI.

Runbook: [docs/live_trading.md](docs/live_trading.md). On synthetic data the sim broker tracks the backtest with a correlation of 0.99998; the tracking report found and fixed one live/backtest difference (the no-trade band for new positions).

## Phase 5 — Presentation and release (v1.0) ✅

- [x] **5.1 README.** Findings first, an architecture diagram, how to reproduce, how live trading works.
- [x] **5.2 Docs.** `docs/architecture.md` (module map, data flow, timing conventions) and `docs/live_trading.md` (runbook: setup, keys, kill switch, failure modes, recovery).
- [x] **5.3 Submission page.** Refreshed with the Phase 3 and Phase 4 results.
- [x] **5.4 Release v1.0.0.** CHANGELOG, a tag, and a GitHub release with the wheel and sdist built in CI.
- [x] **5.5 Owner actions.** Things only the repository owner can do, listed with instructions: the CRSP run (3.6), Alpaca keys and enabling the schedule (4.6), optional PyPI publishing and GitHub Pages. See [docs/owner_actions.md](docs/owner_actions.md).

## Phase 6 — A forward track record (v1.1)

v1.0 shows the live path works on synthetic data. Phase 6 runs it forward in time, on market data nobody has seen, and fixes the one inconsistency left in the presentation.

- [x] **6.1 Start the paper track record.** Turn on the scheduled workflow with the `sim` broker (no keys needed) and start it with one manual run, so a forward record builds up on the `paper-trading-state` branch every trading day. Switching to Alpaca later (4.6) changes only the broker.
  Started 2026-12-04 ([run 47469744155](https://github.com/Space-Paragon1/Statistical-Arbitrage-pipeline/actions/runs/47469744155)): 491 eligible names, 55 long and 55 short, 111 orders on a $1M simulated account, filling at the next open.
- [x] **6.2 One set of pairs numbers.** The submission page quotes KO/PEP from an older setup (2018–2025, out of sample from November 2022) while the README uses 2015–2024 with 2022–2024 out of sample. Regenerate the page's pairs table and charts with the README's setup and the same command (`sarb backtest`), so every number has one source.
  KO/PEP is now −0.49 [−1.61, 0.75] everywhere; on the README's setup it is the only one of the three pairs that passes the cointegration test, and the only one that loses money. Regenerating the charts found percent axes that rounded −2.5% to "−2%"; fixed, with a test.
  - [x] Follow-up: the README and the submission page quote the simulated account's 0.99998 correlation without saying it comes from tests on synthetic data, which reads like a live result now that a real simulated account is running. Say so, and list the live universe's fixed index membership (after 2026-08-10) among the README's limitations, as the runbook does.
- [ ] **6.3 First month of paper trading.** After about 20 runs: the paper account's return against the backtest's prediction for the same targets, the tracking error, and anything that went wrong (blocked runs, failed downloads, late schedules). A section in the research note and the README, and release v1.1.0. This needs calendar time, not code.
  On the way: a read-only health check of the first five scheduled runs is set for 2026-12-12 (schedule kept, fills settled, positions match targets, no new tickers missing). Anything it finds is fixed before the review.
- [x] **6.4 Live dashboard.** A small Streamlit app (`app/`) that anyone can open in a browser, for demonstrating the project without a local setup. Three tabs: the pairs backtest run live on simulated prices with adjustable parameters; the PCA study's saved results with a cost slider; and the paper account, read from the `paper-trading-state` branch. No market prices are redistributed, and no tab depends on Yahoo. Tested in CI from the same requirements file the host installs.
  Live since 2026-12-21 on Streamlit Community Cloud: [open the dashboard](https://statistical-arbitrage-pipeline-k6cxnquzk7zsbztl7dd8cy.streamlit.app/). All three tabs checked on the hosted app.

---

## Backlog: deliberately out of scope for v1.0

| Item | Why not now |
|---|---|
| Johansen baskets, a CUSUM structural-break filter, a sector-matched pairs scan on the point-in-time S&P 500 | The pairs study is concluded; these are the next research questions, not gaps in the current ones. |
| Moving the pairs live runner onto the Phase 4 order planner and risk checks | The pairs runner already has backtest/live parity; Phase 4 targets the PCA strategy, which is the headline study. |
| Intraday data and closing-auction modelling | Needs paid data. |
| Machine-learning residual models | Only worth testing once a linear baseline survives costs, which it doesn't yet. |
