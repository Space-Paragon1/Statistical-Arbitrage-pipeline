# Does PCA statistical arbitrage survive publication?

*An out-of-sample test of Avellaneda & Lee (2010) on a point-in-time S&P 500, 2010–2025.*

## Summary

* **The signal is still there before costs.** With the paper's parameters, unchanged, the strategy's gross Sharpe ratio over 2010–2025 is 0.80 with the paper's same-close fills and 0.51 when trades fill at the next open.
* **Costs remove it.** The strategy trades about 38 times its capital a year, so it breaks even at 2.0 bps per side (same close) or 1.3 bps (next open). At the paper's own 5 bps, the net Sharpe is **−1.54** with next-open fills (95% CI −2.09 to −1.00).
* **No variant rescues it.** Of four variants (two from the paper, two that trade less), the best breaks even at 2.7 bps per side. Its deflated Sharpe, which accounts for having tried four, is 0.00.
* **The implementation reproduces the paper's own period.** Over 2000–2007 the same code gives a gross Sharpe of 1.31, strongest before 2003, which is the pattern the paper reports. The edge has roughly halved since, while costs have not.
* **A pre-registered rescue attempt fails its test, narrowly (v0.4).** Trading less (a no-trade band) plus the paper's own volume-adjusted signal lifts the break-even cost from 1.3 bps to 8.2 bps. The candidate a fixed rule picked on 2010–2017 earns a net Sharpe of **+0.34** on the 2018–2025 holdout, but the 95% CI (−0.51 to 1.03) includes zero and the deflated Sharpe over ten trials is 0.12, against the 0.95 the protocol requires. Under a size-dependent impact model it stops working somewhere between $10M and $100M of capital.

## The question

Avellaneda & Lee (2010) trade every stock against the market's main statistical factors and report "an average annual Sharpe ratio of 1.44 over the period 1997 to 2007" for the PCA version, with performance much stronger before 2003. It is the standard reference for equity statistical arbitrage. Published anomalies usually weaken after publication, so the question is simple: **with the paper's parameters and no retuning, did the strategy work after 2007, under realistic execution and costs?**

## Data and universe

* **Prices.** Yahoo Finance daily data, adjusted for splits and dividends. The open is put on the same adjustment basis as the close, so overnight and intraday returns are exact.
* **Universe: S&P 500 members on each date.** Membership is rebuilt from a pinned Wikipedia revision (current constituents plus the log of index changes, walked backwards). The reconstruction has 495–504 members a year from 2010, against the true 500–505.
* **What free data can't cover.** Yahoo drops companies once they delist, even when they traded throughout the sample. On an average day in 2010, **33% of index members** have no price history, falling to 3% by 2025. Those names can't be traded here. This is the study's main limitation (see *Threats to validity*).
* **Liquidity screen.** A stock is eligible only while its trailing 60-day median dollar volume is at least $5M. Every genuine member clears this easily; it exists because some delisted tickers were later reused by unrelated, tiny securities, whose Yahoo history would otherwise be attached to the old index member.
* **After the screens:** about 411 tradable stocks a day over 2010–2025 (between 322 and 490).

![Universe coverage](figures/pca_2010_2025_coverage.png)

## Method: the paper's strategy, unchanged

| Step | Setting | Source |
|---|---|---|
| Factors | Top eigenvectors of the 252-day correlation matrix, divided by each stock's volatility | §2 |
| Number of factors | 15 (headline); variant: as many as explain 55% of variance | §5.3, §5.4 |
| Residual model | Regress the last 60 daily returns on the factor returns; AR(1) on the cumulative residual gives an Ornstein-Uhlenbeck fit | §3, appendix |
| Tradable stocks | Mean reversion faster than half the window, κ > 252/30 ≈ 8.4; a trade whose stock fails this later is closed | §4, §5 |
| Signal | s-score `−(m − ⟨m⟩)/σ_eq`, with equilibrium levels centred across stocks | appendix |
| Rules | Open at \|s\| > 1.25; close longs at s > −0.50, shorts at s < 0.75 | §4 |
| Position | $1 of the stock against −β dollars of each eigenportfolio; hedges netted across stocks | §4 |
| Cost | 5 bps per side | §1 |

The paper chose its thresholds by simulating 2000–2004, so the 2010–2025 test involves no fitting at all.

Three things differ from the paper, on purpose:

1. **Execution.** The paper assumes trades happen at the same close the signal is computed from. That's achievable only if you can compute the signal just before the closing auction. This study reports it, plus fills at the next open and the next close.
2. **Cost accounting.** The paper's P&L equation charges 5 bps on the stock positions when they open and close. Re-estimating the factor model every day also moves the hedges, and resizing moves every position slightly; those trades cost money too. This study charges every share traded, after netting across positions, and reports the paper's accounting alongside.
3. **Universe.** The paper uses every US stock above $1B of market cap (1,417 names in May 2007); this study uses surviving S&P 500 members (about 400). Fewer, more liquid stocks mean fewer independent bets but cheaper trading.

## Results, 2010–2025

| 15 factors (paper's spec) | Same-close fills | Next-open fills | Next-close fills |
|---|---:|---:|---:|
| Sharpe before costs | 0.80 | 0.51 | 0.51 |
| Sharpe after 5 bps, every trade charged | −1.23 | **−1.54** | −1.59 |
| Break-even cost per side | 2.0 bps | 1.3 bps | 1.2 bps |
| Turnover | 38× / yr | 38× / yr | 38× / yr |

With next-open fills: 95% stationary-bootstrap CI for the net Sharpe [−2.09, −1.00]; probabilistic Sharpe ratio 0.00. On average 142 positions are open, out of about 411 eligible stocks.

The whole result fits on one chart: every variant starts positive at zero cost and crosses zero between 1 and 3 bps.

![Net Sharpe vs cost](figures/pca_2010_2025_cost_curve.png)

![Costs vs gross signal](figures/pca_2010_2025_cumulative.png)

The gross signal is positive in 10 of 16 years. After costs, no year is positive.

![Sharpe by year](figures/pca_2010_2025_yearly.png)

### Is the cost model too harsh?

No. With same-close fills, charging costs exactly as the paper's P&L equation does (stock legs only, at entry and exit) still gives a net Sharpe of **−0.24**, against −1.23 when every trade is charged. Roughly half of the real cost comes from trades the paper's equation doesn't charge, but even without them the strategy loses money.

### Variants

| Variant (next-open fills) | Sharpe before costs | Sharpe after 5 bps | Break-even |
|---|---:|---:|---:|
| 15 factors (paper, §5.3) | 0.51 | −1.54 | 1.3 bps |
| 55% of variance, about 9 factors (paper, §5.4) | 0.51 | −0.53 | 2.5 bps |
| 15 factors, hedge fixed at entry | 0.47 | −1.35 | 1.3 bps |
| 55% of variance, hedge fixed at entry | 0.52 | −0.43 | 2.7 bps |

Fewer factors trade less because the hedges are more stable, and fixing each hedge at entry trims turnover further. The last two variants were added after seeing the turnover, so they count as extra trials: the best of the four has a **deflated Sharpe of 0.00**.

## Sanity check: the paper's own period, 2000–2007

If the code were wrong, it would fail here too. It doesn't. The same code and parameters (same universe method, but only about 58% of members have price history) give:

| 15 factors | Same-close fills | Next-open fills |
|---|---:|---:|
| Sharpe before costs | **1.31** | 1.15 |
| Sharpe after 5 bps, paper's cost accounting | 0.54 | — |
| Sharpe after 5 bps, every trade charged | −0.32 | −0.47 |
| Break-even cost per side | 4.0 bps | 3.6 bps |

By year (next-open fills, every trade charged), net Sharpe is 0.90 in 2000, 1.32 in 2001 and 0.04 in 2002, then negative every year from 2003, which matches the paper's remark that performance was much stronger before 2003. With the paper's cost accounting the net Sharpe is 0.54, below the paper's 1.44 for 1997–2007. A universe a fifth the size, more liquid and missing 40% of its members is a plausible reason, but this study can't separate the causes.

![2000-2007 Sharpe by year](figures/pca_2000_2007_yearly.png)

**So the signal decayed rather than disappeared:** gross Sharpe with same-close fills fell from 1.31 to 0.80, and the break-even cost with next-open fills from 3.6 bps to 1.3 bps.

## Can it be rescued? A pre-registered test (v0.4)

The results above leave one obvious question: the signal is there, so does a version that trades less keep it? Trying variants until one works would answer nothing, so the test was fixed in advance in [`research_protocol.md`](research_protocol.md), committed before any of it was run:

* **Ten candidates.** v0.3's four variants plus six new ones built from two ideas not tried before: a **no-trade band** (a position is resized only if it is more than half or one stock leg away from its target; closing trades always go through) and the paper's own **volume-adjusted signal** (§6: returns on heavy-volume days count for less).
* **One rule.** Rank every candidate by net Sharpe over a **design period, 2010–2017** (next-open fills, 5 bps per side), and run only the winner, once, on a **holdout, 2018–2025**.
* **One pass mark, set in advance.** The strategy counts as rescued only if the holdout's 95% bootstrap CI for the net Sharpe is above zero **and** its deflated Sharpe, counting all ten trials, is above 0.95.

Every run is logged with a hash of its configuration and of the price data in [`trials.csv`](trials.csv), so the trial count can be checked.

### Design period, 2010–2017

| Candidate | Gross Sharpe | Net Sharpe | Turnover | Break-even |
|---|---:|---:|---:|---:|
| 15 factors (paper) | 0.48 | −1.96 | 39× | 1.0 bps |
| 55% of variance (paper) | 0.26 | −1.62 | 34× | 0.7 bps |
| 15 factors, hedge fixed at entry | 0.45 | −1.74 | 36× | 1.0 bps |
| 55%, hedge fixed at entry | 0.27 | −1.45 | 31× | 0.8 bps |
| 55%, volume-adjusted | 0.47 | −1.41 | 31× | 1.3 bps |
| 55%, fixed hedge, volume-adjusted | 0.46 | −1.33 | 29× | 1.3 bps |
| 55%, fixed hedge, band 0.5 | 0.20 | −0.86 | 20× | 0.9 bps |
| 55%, fixed hedge, band 1.0 | −0.22 | −0.77 | 13× | — |
| **55%, fixed hedge, volume-adjusted, band 0.5** | **0.56** | **−0.48** | **19×** | **2.7 bps** |
| 15 factors, fixed hedge, band 0.5 | 0.13 | −1.13 | 21× | 0.5 bps |

All ten lose money over 2010–2017. The two ideas work as intended: the band cuts turnover by about a third, the volume adjustment strengthens the gross signal, and together they give the highest break-even. The rule selects that candidate.

![Design-period ranking](figures/pca_protocol_design_ranking.png)

![Design-period net Sharpe against cost](figures/pca_protocol_design_cost_curve.png)

### Holdout, 2018–2025: not rescued

| Selected candidate, run once | |
|---|---:|
| Net Sharpe at 5 bps, next-open fills | **+0.34** |
| 95% stationary-bootstrap CI | −0.51 to 1.03 |
| Probabilistic Sharpe ratio (vs 0) | 0.84 |
| Deflated Sharpe ratio (10 trials) | **0.12** |
| Gross Sharpe | 0.86 |
| Turnover | 19× / yr |
| Break-even cost per side | 8.2 bps |

The point estimate is positive and the break-even is now above the 5 bps cost, but the CI includes zero and the deflated Sharpe is far below 0.95. **By the rule set in advance, the strategy is not rescued.** Three of eight years are positive after costs, and two of those (2020 and 2023) carry most of the return.

![Holdout Sharpe by year](figures/pca_protocol_holdout_yearly.png)

### After the verdict: every candidate on the holdout (post hoc)

Run after the result above was recorded, so it cannot have influenced it:

| Candidate | Design net Sharpe | Holdout net Sharpe | Holdout break-even |
|---|---:|---:|---:|
| 15 factors (paper) | −1.96 | −1.23 | 1.5 bps |
| 55% of variance (paper) | −1.62 | −0.11 | 4.3 bps |
| 15 factors, fixed hedge | −1.74 | −1.09 | 1.6 bps |
| 55%, fixed hedge | −1.45 | −0.03 | 4.8 bps |
| 55%, volume-adjusted | −1.41 | −0.00 | 5.0 bps |
| 55%, fixed hedge, volume-adjusted | −1.33 | +0.03 | 5.2 bps |
| 55%, fixed hedge, band 0.5 | −0.86 | +0.11 | 6.2 bps |
| 55%, fixed hedge, band 1.0 | −0.77 | +0.25 | 8.4 bps |
| **55%, fixed hedge, volume-adjusted, band 0.5** | **−0.48** | **+0.34** | **8.2 bps** |
| 15 factors, fixed hedge, band 0.5 | −1.13 | −0.27 | 3.5 bps |

Two things stand out. **The ranking held up:** the rank correlation between design and holdout is 0.88, and the selected candidate is also best on the holdout, so the selection picked up something real about which designs trade efficiently. **But the holdout was kinder to everything:** every candidate improved, by between 0.65 and 1.52 (mean 1.08). Most of the selected candidate's move from −0.48 to +0.34 is the period, not the design.

### Capacity under realistic costs

The 5 bps above is a flat rate. Real costs grow with trade size, so the selected candidate was also run with 1 bp of fees, square-root market impact (`σ · √(trade / ADV)`, using 20-day volatility and dollar volume known before the trade) and a 50 bps/yr fee on short positions:

| Capital | 2010–2017 | 2018–2025 | 2010–2025 |
|---|---:|---:|---:|
| $1M | 0.10 | 0.63 | 0.44 |
| $10M | −0.22 | 0.49 | 0.25 |
| $100M | −1.23 | 0.04 | −0.35 |
| $1B | −4.41 | −1.42 | −2.29 |

At a small size, costs are below 5 bps and the full-period net Sharpe is 0.44. By $100M the strategy loses money over the full period, and at $1B it loses heavily in every period. Even if the edge were real, it would be a strategy for a few million dollars, not an institutional one.

![Capacity](figures/pca_protocol_capacity.png)

### What v0.4 adds to the conclusion

The v0.3 conclusion stands, with one refinement. Trading less and using the paper's volume adjustment raise the break-even cost from 1–3 bps to about 8 bps, which is a real improvement in how efficiently the signal is traded. But the remaining edge is too small and too uneven to separate from luck after ten trials, and it would not survive the market impact of meaningful capital.

## Threats to validity

* **Survivorship (the big one).** Members that later delisted are missing: 33% of member-days in 2010, 3% by 2025. Delistings are mostly acquisitions (prices jump) and failures (prices collapse), both of which hurt a mean-reversion strategy that bets on moves reversing. Leaving them out most likely flatters the results, so the negative conclusion is, if anything, conservative. Point-in-time data with delisted securities (CRSP) would settle it. The pipeline can now load a WRDS CRSP export, including delisting returns (`--crsp-daily`, `--crsp-sp500`), but the run needs a WRDS licence this project does not have.
* **Universe size.** Around 400 large caps, against about 1,400 stocks in the paper. A broader universe gives more independent bets and possibly stronger reversion in less efficient names, but at higher cost per trade. Whether that trade-off helps is open.
* **Reconstruction gaps.** Membership is about 99% complete in 2010 and essentially complete from 2018. Ticker changes can hide a member for a while (for example, Google before 2014).
* **Cost realism.** The headline results charge a flat 5 bps per side. Large institutions often trade S&P 500 names for under 5 bps, but the paper's strategy breaks even at 1–2 bps. v0.4 adds square-root impact and a borrow fee as a secondary analysis; its coefficient (1.0) is a literature value, not one calibrated to real fills.
* **Fill prices.** Next-open fills assume the official open price, with no spread paid beyond the cost assumption.
* **The holdout is not untouched.** v0.3 had already reported 2010–2025 results by year for its four variants. The six new candidates had never been run on any period, and selection used only 2010–2017, but the protocol's author knew roughly how 2018–2025 had gone.

## What would change the conclusion

* A survivorship-free dataset showing a materially higher gross Sharpe.
* Execution below about 1.5 bps per side all-in, including impact, at this turnover.
* A version that keeps the gross signal but trades far less, tested on data it wasn't designed on and deflated for the attempt. v0.4 tried this: break-even rose to about 8 bps, but the holdout result was not significant. Several more years of live or paper results at 8 bps or better would be the next evidence.

## Reproduce

```bash
pip install -e ".[all]"
sarb pca                                        # 2010–2025, about 5 minutes after the first download
sarb pca --start 2000-01-01 --end 2007-12-31    # the paper's period
sarb pca --save-panel data/frozen               # freeze the exact dataset; replay with --panel-dir
sarb pca-protocol --out docs/figures            # v0.4: the pre-registered design/holdout test (about 15 minutes)
```

Core code: [`strategy/pca_residual.py`](../src/sarb/strategy/pca_residual.py), [`data/universe.py`](../src/sarb/data/universe.py), [`research/pca_study.py`](../src/sarb/research/pca_study.py), [`backtest/engine.py`](../src/sarb/backtest/engine.py). Tests check the vectorised maths against a slow stock-by-stock re-implementation of the paper's appendix, that the hedged book has zero in-sample factor exposure, that corrupting future prices changes nothing before the cutoff, and that the execution modes agree in the cases where they must.

**Reference.** M. Avellaneda and J.-H. Lee, "Statistical arbitrage in the US equities market", *Quantitative Finance* 10(7), 761–782, 2010.
