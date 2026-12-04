# Research protocol: can PCA statistical arbitrage survive costs?

*Written and committed before any result in this document's scope was run (roadmap item 3.1). Changes after that point are listed under "Amendments" with the reason, and nothing above that heading is edited once results exist.*

## Question

The v0.3 study ([research note](research_note.md)) found that Avellaneda & Lee's PCA residual reversion still has a signal after 2010, but trades about 38 times its capital a year and breaks even at 1–3 bps per side. At the paper's 5 bps, no variant makes money.

This protocol asks whether any of three changes that were *not* tried in v0.3 rescues it:

1. **Turnover control.** Skip small rebalancing trades (a no-trade band).
2. **The paper's own volume-adjusted ("trading time") signal**, §6 of the paper, which it reports helped after 2003.
3. **Both together.**

It also asks a secondary question that does not affect selection: under a cost model where costs grow with trade size, how much capital could the strategy run before costs exceed the signal?

## Data

* The v0.3 dataset, unchanged: Yahoo Finance daily prices for every ticker that was an S&P 500 member at any time from 1999 to 2025, membership rebuilt for every date from a pinned Wikipedia revision, and the $5M trailing median dollar-volume screen.
* Data starts in 1999 for warm-up. Positions start flat on the first day of each evaluation period.
* Results record a SHA-256 fingerprint of the price panel, so a rerun can show it used the same data.

## Periods

| Period | Dates | Use |
|---|---|---|
| Design | 2010-01-01 to 2017-12-31 | Every candidate is run; the selection rule picks one. |
| Holdout | 2018-01-01 to 2025-12-31 | The selected candidate is run **once**. |

**The holdout is not untouched.** v0.3 reported 2010–2025 results, including by year, for its four variants. What is new is that none of the six new candidates below has been run on any period, and the selection uses only the design period.

## Candidates

All candidates keep the paper's parameters except where listed. The first four are v0.3's variants; they are rerun on the design period and count as trials.

| # | Name | Factors | Hedge | Volume-adjusted | No-trade band |
|---|---|---|---|---|---|
| 1 | `paper_k15` | 15 | daily | no | 0 |
| 2 | `paper_var55` | 55% of variance | daily | no | 0 |
| 3 | `k15_entry_hedge` | 15 | fixed at entry | no | 0 |
| 4 | `var55_entry_hedge` | 55% of variance | fixed at entry | no | 0 |
| 5 | `var55_volume` | 55% of variance | daily | yes | 0 |
| 6 | `var55_entry_volume` | 55% of variance | fixed at entry | yes | 0 |
| 7 | `var55_entry_band05` | 55% of variance | fixed at entry | no | 0.5 |
| 8 | `var55_entry_band10` | 55% of variance | fixed at entry | no | 1.0 |
| 9 | `var55_entry_volume_band05` | 55% of variance | fixed at entry | yes | 0.5 |
| 10 | `k15_entry_band05` | 15 | fixed at entry | no | 0.5 |

Ten trials in total. No candidate is added after a result is seen; if one were, it would be added under "Amendments" and the trial count would rise.

### Definitions

* **Volume adjustment** (paper §6). Each stock's daily return is multiplied by `m = (average volume over the last 10 days, including today) / (today's volume)`, so returns on heavy-volume days count for less. Share volume is approximated by dollar volume divided by the adjusted close; the approximation cancels in the ratio, apart from dividend adjustments inside a 10-day window. As a data-hygiene rule, `m` is clipped to [0.1, 10], and missing or zero volume gives `m = 1`. The adjustment applies to the stock returns in the 60-day residual regression. The eigenportfolios and factor returns use unadjusted returns.
* **No-trade band.** At each decision, the band is `c × leverage / (number of eligible stocks)`, which is `c` times the size of one stock leg. A stock whose target weight is non-zero and within the band of its current weight (yesterday's book, drifted to the decision time) is not traded, and its shares are held. A zero target, meaning the position closes, is always executed. The decision uses only information available at the decision time.

## Primary metric and selection rule

* **Metric.** Annualised net Sharpe ratio, next-open fills, 5 bps per side on every share traded (the paper's cost and v0.3's full accounting), no borrow fee.
* **Selection.** The candidate with the highest metric on the design period. Ties are broken by the lower number in the table.
* **Holdout.** The selected candidate only, once.

## Success criterion

The strategy counts as rescued only if, on the holdout:

1. the lower end of the 95% stationary-bootstrap confidence interval for the net Sharpe is above 0, **and**
2. the deflated Sharpe ratio is above 0.95, with `n_trials = 10` and the variance of the per-period Sharpe ratios taken from the ten design-period trials.

Anything else is reported as "not rescued", whatever the point estimate.

## Secondary analyses (reported, never used for selection)

1. **Realistic costs and capacity.** For the selected candidate, on the design period, holdout and full period, cost per trade is:
   * a fixed 1 bp per side for commissions and fees, plus
   * square-root market impact `1.0 × σ × √(traded dollars / ADV)` per dollar traded, where σ is the 20-day trailing volatility of daily returns and ADV the 20-day trailing median dollar volume, both as of the close before the trade, plus
   * a short-borrow fee of 50 bps a year on short notional.

   This is reported at a capital of $1M, $10M, $100M and $1B. The impact prefactor of 1.0 follows the empirical finding that it is of order one (Tóth et al., 2011). Equity is held at the stated capital, which is accurate to within the strategy's small cumulative return.
2. **Every candidate on the holdout**, labelled as post-hoc and run after the selected candidate's holdout result is recorded.
3. **Turnover and break-even cost** for every candidate.

## Trial registry

Every candidate run, on any period, is appended to [`trials.csv`](trials.csv): run time, study, variant, a hash of its full configuration, period, primary metric, gross Sharpe, turnover and break-even cost. The trial count behind every deflated Sharpe can be checked against it.

## Amendments

None. The protocol was run as written; the results are in the [research note](research_note.md#can-it-be-rescued-a-pre-registered-test-v04) and every trial is in [`trials.csv`](trials.csv).
