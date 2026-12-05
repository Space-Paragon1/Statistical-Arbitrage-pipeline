# Architecture

How the pipeline is put together: the modules, how data flows through them, and the timing conventions every result depends on.

## Design principles

1. **One code path per decision.** A strategy's daily rule is a pure step from yesterday's state and today's data to today's targets. The backtest calls it for every day; the live job calls it for one day. There is no second implementation to drift out of sync, and parity tests check that the two callers agree bit for bit.
2. **Weights, then execution.** Strategies output *target weights decided at a close*. When and at what price they trade (same close, next open, next close), what it costs, and whether a small trade is skipped, are all decided by one engine. Every strategy and every live broker uses the same conventions.
3. **Point in time.** Every input on date *t* is something that was known at *t*: index membership on that date, a liquidity screen on trailing volume, model parameters fit on data before *t*, impact estimates from the day before the trade. Tests corrupt all data after a date and require bit-identical output before it.
4. **Results are logged with their provenance.** Every protocol trial records a hash of its configuration and of the data; every live run records its inputs, checks and orders.

## Module map

```
src/sarb/
├── data/          where numbers come from
│   ├── ingest.py      Yahoo Finance and CSV loaders; PricePanel (adjusted close, open on the same basis, dollar volume)
│   ├── universe.py    S&P 500 membership on every date, rebuilt from a pinned Wikipedia revision's change log
│   └── crsp.py        WRDS CRSP daily file and S&P 500 spells → the same PricePanel and membership objects
├── features/      pair spreads (rolling OLS, Kalman) and O(n) rolling z-scores
├── strategy/      the decision rules
│   ├── pairs.py       entry / exit / stop / time-stop state machine
│   └── pca_residual.py  Avellaneda-Lee: PCAConfig, fit_day, pca_step over PCAState, pca_live_decision
├── backtest/      execution and costs
│   ├── engine.py      backtest_weights / backtest_targets: fills, drift-adjusted turnover, borrow, band, delistings
│   ├── costs.py       square-root market impact
│   └── walkforward.py single-pair daily-refit walk-forward
├── stats/         cointegration (Engle-Granger, MacKinnon), Benjamini-Hochberg, block bootstrap, PSR and deflated Sharpe
├── metrics/       performance summaries
├── portfolio/, risk/, split/   volatility targeting, Ledoit-Wolf, exposure caps, drawdown breaker, time splits
├── research/      studies that combine the above
│   ├── select_pairs.py, walkforward_portfolio.py, sweep.py, ml_select.py   the pairs study
│   ├── pca_study.py   the PCA study: variants × executions × costs, data assembly
│   ├── pca_protocol.py  the pre-registered design / holdout test
│   └── registry.py    append-only trial log with configuration hashes and data fingerprints
├── live/          paper execution
│   ├── pca_live.py    the daily job (run_live) and the tracking report (live_report)
│   ├── orders.py      weights → whole-share orders; pre-trade risk checks and kill switch
│   ├── state.py       atomic JSON state store and run records
│   ├── alpaca.py      Alpaca paper API over the standard library
│   ├── broker.py, paper_broker.py   broker interface and a simulated broker
│   └── runner.py, signal.py         the pairs live runner (same signal path as its backtest)
├── viz/           matplotlib figures (object-oriented API, no global state)
└── cli.py         `sarb` commands
```

Dependencies point one way: `data`, `stats`, `features`, `strategy` and `backtest` know nothing about research or live trading, and the engine (`backtest/engine.py`) knows only weights and prices. `research` and `live` sit on top. Nothing in `src/` touches the network except the loaders in `data/` and the Alpaca transport.

## Data flow: the PCA study

```mermaid
flowchart TD
    wiki["Wikipedia revision<br/>(constituents + change log)"] --> membership["membership[date, ticker]"]
    yahoo["Yahoo daily bars"] --> panel["PricePanel<br/>close, open, dollar volume"]
    crsp["CRSP export (optional)"] --> panel
    crsp --> membership
    panel --> liquidity["liquidity screen<br/>60-day median $ volume ≥ $5M"]
    membership --> eligible["eligible[date, ticker]"]
    liquidity --> eligible
    panel --> returns["returns"]
    returns --> step["pca_step, every day<br/>(PCAState carried forward)"]
    eligible --> step
    step --> weights["target weights[date, ticker]"]
    weights --> engine["backtest_targets<br/>execution, costs, impact, band"]
    panel --> engine
    engine --> bt["daily gross / net returns,<br/>turnover, exposure"]
    bt --> inference["bootstrap CI, PSR,<br/>deflated Sharpe"]
    bt --> registry["trials.csv"]
```

## Data flow: one live run

```mermaid
sequenceDiagram
    participant Job as sarb live run
    participant Store as state/ (JSON)
    participant Data as Yahoo + membership
    participant Strategy as pca_step
    participant Broker as dry-run / sim / Alpaca
    Job->>Store: load state (refuse a different config hash)
    alt today already decided
        Job-->>Job: stop (idempotent)
    end
    Job->>Data: prices up to the last close
    Job->>Strategy: step through missed days, then today
    Strategy-->>Job: target weights, new state
    Job->>Broker: equity and positions
    Job->>Job: whole shares, no-trade band, risk checks
    alt a check fails or the kill switch is on
        Job->>Store: record "blocked" (state not advanced)
    else
        Job->>Broker: market-on-open orders with client order ids
        Job->>Store: run record, then state (atomic writes)
    end
```

## Timing conventions

Everything in row *t* of a signal table uses data up to and including the close of day *t*. Weights in row *t* are **targets decided at close t**. The engine then executes them under one of three assumptions:

| Execution | Trades at | Return on day *t+1* | Used for |
|---|---|---|---|
| `close` | the close of *t* (the signal's own close) | the new book from close *t* to close *t+1* | the paper's assumption; pairs |
| `next_open` | the open of *t+1* | overnight on the old book, then open to close on the new book | the PCA headline; the live job (opening-auction orders) |
| `next_close` | the close of *t+1* | the old book for the whole day | a conservative bound |

```
close t-1            close t                 open t+1                 close t+1
    │                   │  decide w_t            │  next_open fills       │  next_close fills
    │                   │  (data ≤ close t)      │                        │
```

* **Turnover** is measured against yesterday's weights *after drifting with yesterday's returns*, so holding shares costs nothing and only real trades are charged.
* **The no-trade band** is decided against the book at the decision close, never the fill price; closing trades are always executed.
* **Impact** uses volatility and ADV from the 20 days *before* the trade day.
* **Pair hedge parameters** at *t* are fit on `[t−T, t)`; PCA factors and OU fits on the window ending at *t*, which is known at the close of *t*.
* **The live job** decides after the close (7 pm ET or later) and sends `opg` orders that fill in the next opening auction, which is the `next_open` assumption.

## State

`PCAState` is everything the PCA rule carries between days: the sign of each position, and in `hedge_mode="entry"` each position's frozen stock leg and factor hedge. It serialises sparsely to JSON and round-trips exactly. The live job stores it in `state.json` with a schema version and the configuration's hash. The backtest can also take a state, so a run can be split at any date and resumed with the same result.

## Testing strategy

* **Reference implementations.** The vectorised PCA fit is checked against a slow stock-by-stock implementation of the paper's appendix; Ledoit-Wolf and Benjamini-Hochberg against sklearn and statsmodels.
* **Invariants.** Hedged books have zero factor exposure; engine P&L equals spread P&L; a zero band or zero impact reproduces the plain engine exactly; execution modes agree where they must.
* **Lookahead.** Corrupt everything after a date and require identical output before it, for pairs, PCA, the band and impact.
* **Parity.** The live path reproduces the backtest's weights bit for bit, through daily JSON round trips of the state.
* **Failure modes.** Idempotent reruns, the kill switch, refused orders, broker outages, duplicate orders, missed days.

All tests use synthetic data and no network; Alpaca is replaced by a fake transport.
