# Live trading runbook

The live job runs the PCA strategy once a day, after the close, and sends market-on-open orders. It runs against a **paper** account. The strategy did not pass its pre-registered test ([research note](research_note.md#can-it-be-rescued-a-pre-registered-test-v04)), so this is not a way to make money. It answers an engineering question: does the research code run unchanged in production, and how far does a real account drift from what the backtest predicts?

## What one run does

| Time (US Eastern) | Step |
|---|---|
| 4:00 pm | The session closes. |
| 7:00 pm or later | `sarb live run` downloads prices up to today's close and loads the saved state. If today is already decided, it stops. If days were missed, it steps the strategy through them without trading, so the state stays exactly what the backtest would hold. |
| | It decides today's target weights with the backtest's own step function ([`pca_step`](../src/sarb/strategy/pca_residual.py)). |
| | It turns weights into whole-share orders against the account's positions and applies the variant's no-trade band, exactly as the backtest engine does. |
| | It runs the pre-trade checks. If any fails, nothing is sent and the state is not advanced. |
| | It sends market-on-open orders, writes a run record, and saves the state. |
| 9:30 am next day | The orders fill in the opening auction: the fill the backtest's `next_open` execution assumes. |
| Next evening | The next run records the account's equity, which `sarb live report` compares with the backtest's prediction. |

The default variant is the one the v0.4 protocol selected: `var55_entry_volume_band05`. Any variant from the study can be chosen with `--variant`.

## Brokers

| `--broker` | Sends orders to | Positions and equity come from | Use it for |
|---|---|---|---|
| `dry-run` (default) | nowhere | a virtual book (the previous run's target shares) at a fixed `--capital` | checking plans |
| `sim` | the local paper broker, saved in the state directory | the simulated account; orders fill at the next session's open and pay `--cost-bps` per side | a free paper track record without an account |
| `alpaca` | Alpaca's paper API | the Alpaca account | a real broker, with real fills and real rejections |

## Quick start

```bash
pip install -e ".[viz]"
sarb live run                       # dry run; state in state/var55_entry_volume_band05/
sarb live run --broker sim          # the local paper account
sarb live report --out reports/live # paper P&L vs the backtest, tracking error, chart
```

`--as-of YYYY-MM-DD` replays a past date. `--panel-dir` uses a frozen dataset instead of a download. `sarb live run --help` lists every option.

## Alpaca paper account

1. Create an account at alpaca.markets and generate **paper** API keys.
2. Export them:
   ```bash
   export ALPACA_API_KEY_ID=...
   export ALPACA_API_SECRET_KEY=...
   ```
3. If your paper account lets you choose the starting balance, use $1M. Orders are whole shares, and each stock leg is `capital / ~490` dollars. At $100k that is about $200, so expensive stocks round to zero shares: on 2026-12-04 the target gross exposure was 0.30 but whole shares at $100k held only 0.21.
4. Run between **7:00 pm and 9:28 am Eastern**, the window in which Alpaca accepts market-on-open orders. The command refuses to send outside it unless you pass `--ignore-window`.
   ```bash
   sarb live run --broker alpaca
   ```

The paper endpoint is the default. The live endpoint (real money) is refused unless `--live` is passed, and in code unless `AlpacaBroker(..., allow_live=True)`.

## Scheduling

### GitHub Actions

[`.github/workflows/paper-trading.yml`](../.github/workflows/paper-trading.yml) runs at 00:30 UTC Tuesday to Saturday, which is 7:30 pm (EST) or 8:30 pm (EDT) Monday to Friday. Holidays need no special case: the latest session is already decided, so the run does nothing.

It is off until you enable it. (In this repository it has been on, with the `sim` broker, since 4 December 2026.) In the repository's **Settings → Secrets and variables → Actions**:

| Kind | Name | Value |
|---|---|---|
| Variable | `PAPER_TRADING_ENABLED` | `true` to turn on the schedule |
| Variable | `PAPER_TRADING_BROKER` | `sim` (default) or `alpaca` |
| Variable | `PAPER_TRADING_VARIANT` | optional; default `var55_entry_volume_band05` |
| Variable | `SARB_KILL_SWITCH` | `1` to block every run |
| Secret | `ALPACA_API_KEY_ID` | paper key id (for `alpaca`) |
| Secret | `ALPACA_API_SECRET_KEY` | paper secret (for `alpaca`) |

A manual run (**Actions → Paper trading → Run workflow**) works even while the schedule is off.

State and run records are committed to the **`paper-trading-state` branch**, under `<broker>/<variant>/`, one commit per run. The track record is therefore versioned and auditable, and `main` stays clean. If the repository is public, so is that branch, including the paper account's equity and positions. Each run's report is also in the job summary.

GitHub may start scheduled runs late under load; the order window runs until 9:28 am, so there is a lot of slack. GitHub disables schedules in public repositories with no activity for 60 days.

### Local cron

On a machine whose clock is set to US Eastern:

```cron
# m  h  dom mon dow   command
30 19  *   *  1-5    cd /path/to/repo && .venv/bin/sarb live run --broker alpaca >> logs/live.log 2>&1
```

On a UTC machine use `30 0 * * 2-6`. Export the Alpaca keys in the crontab's environment, or use a wrapper script that reads them from a file only you can read.

## Safety controls

* **Kill switch.** `SARB_KILL_SWITCH=1` (an environment variable, or the repository variable above) blocks every run. Nothing is sent, the run is recorded as `blocked`, and the command exits with code 2.
* **Pre-trade checks.** Each is recorded with its value and limit in every run record:

  | Check | Default limit | Flag |
  |---|---|---|
  | Gross exposure (Σ \|weight\|) | 1.0 | `--max-gross` |
  | Largest single-name weight | 0.05 | `--max-name-weight` |
  | Largest order / equity | 0.05 | `--max-order` |
  | Turnover / equity, per run | 1.0 | `--max-turnover` |
  | Account equity | > 0 | |

* **Small orders.** Resizes below $50 (`--min-order`) are skipped. Closing a position never is.
* **Idempotent.** A second run for the same date does nothing. Every Alpaca order has a client order id fixed by date, ticker and purpose (`sarb-20261204-AAPL-open`), so a resent order is rejected as a duplicate instead of trading twice.
* **Positions the job doesn't know.** A position in a ticker the data can't price (for example, one opened by hand) is left alone and listed under `unmanaged_positions`.

## State and records

```
state/<variant>/
  state.json             schema version, configuration hash, last decision date, strategy state
  runs/YYYY-MM-DD.json   one record per decision date
  sim_account.json       the sim broker's account (sim only)
```

A run record holds the decision (eligible names, factors, longs, shorts), the target weights and shares, the positions before the run, every risk check, the orders with their client ids, the broker's responses, fills settled since the last run (sim), rejected orders, and the names the band kept unchanged.

`state.json` records a hash of the strategy's configuration. A state written by a different configuration is refused, because its positions are not ones this configuration would hold. Use a new `--state-dir` for a new variant or new parameters.

## Failure modes and recovery

| What happens | What the job does | What to do |
|---|---|---|
| The price download fails | Stops before deciding; nothing sent, nothing saved. | Rerun before 9:28 am. |
| A run is missed (machine off, outage) | The next run steps through the missed days, then trades once. | Nothing. |
| The job runs twice for one day | The second run does nothing. | Nothing. |
| A crash after sending orders, before saving | The rerun recomputes the same decision and resends the same orders; Alpaca rejects them as duplicates. | Rerun. |
| A risk check fails or the kill switch is on | Nothing sent, state not advanced, exit code 2, run recorded as `blocked`. | Fix the cause and rerun the same evening. |
| Alpaca refuses one order (not shortable, buying power) | Records it under `rejected`, sends the rest, saves the state; status `partial`, exit code 1. | Nothing; the next run nets against what filled. |
| Alpaca returns a server error (5xx) | Stops; orders already accepted stand; nothing saved. | Rerun: accepted orders are duplicates, the rest are sent. |
| An opening-auction order doesn't fill | The next run nets against the actual position. | Nothing. |
| `state.json` is corrupt or from another configuration | Refuses to start (`StateError`). | Start a new state directory. Orders are netted against the account, so the book converges in one run. |

## Monitoring

`sarb live report` runs the recorded targets through the backtest engine (next-open fills, the variant's band, `--cost-bps`) and compares the result with the account's equity from run to run:

* realised and predicted return over the period;
* the annualised **tracking error** (standard deviation of the daily difference × √252) and the correlation;
* runs completed and blocked.

With `--markdown FILE` it appends a table to `FILE` (the workflow uses the job summary), and with `--out DIR` it writes a chart and the daily series. On synthetic data the sim broker tracks the backtest with a correlation of 0.99998. A first version showed 0.92 because the live band let small new hedge legs open where the engine's doesn't; the report is what found it.

## Known limitations

* **Index membership is fixed after 2026-08-10.** The universe comes from a pinned Wikipedia revision, the last one with the change-log table, so index changes after that date are not tracked.
* **Yahoo data.** Free daily data, occasionally late or missing for a ticker; a ticker without a full year of history is not eligible.
* **Whole shares at small capital** (see above).
