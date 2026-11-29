# Does PCA statistical arbitrage survive publication?

*An out-of-sample test of Avellaneda & Lee (2010) on a point-in-time S&P 500, 2010–2025.*

## Summary

* **The signal is still there before costs.** With the paper's parameters, unchanged, the strategy's gross Sharpe ratio over 2010–2025 is 0.80 with the paper's same-close fills and 0.51 when trades fill at the next open.
* **Costs remove it.** The strategy trades about 38 times its capital a year, so it breaks even at 2.0 bps per side (same close) or 1.3 bps (next open). At the paper's own 5 bps, the net Sharpe is **−1.54** with next-open fills (95% CI −2.09 to −1.00).
* **No variant rescues it.** Of four variants (two from the paper, two that trade less), the best breaks even at 2.7 bps per side. Its deflated Sharpe, which accounts for having tried four, is 0.00.
* **The implementation reproduces the paper's own period.** Over 2000–2007 the same code gives a gross Sharpe of 1.31, strongest before 2003, which is the pattern the paper reports. The edge has roughly halved since, while costs have not.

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

## Threats to validity

* **Survivorship (the big one).** Members that later delisted are missing: 33% of member-days in 2010, 3% by 2025. Delistings are mostly acquisitions (prices jump) and failures (prices collapse), both of which hurt a mean-reversion strategy that bets on moves reversing. Leaving them out most likely flatters the results, so the negative conclusion is, if anything, conservative. Point-in-time data with delisted securities (CRSP) would settle it.
* **Universe size.** Around 400 large caps, against about 1,400 stocks in the paper. A broader universe gives more independent bets and possibly stronger reversion in less efficient names, but at higher cost per trade. Whether that trade-off helps is open.
* **Reconstruction gaps.** Membership is about 99% complete in 2010 and essentially complete from 2018. Ticker changes can hide a member for a while (for example, Google before 2014).
* **Cost realism.** Costs are linear in turnover. There is no market-impact model and no short-borrow fee, and both would make results worse. Large institutions often trade S&P 500 names for under 5 bps, but the break-even here is 1–2 bps.
* **Fill prices.** Next-open fills assume the official open price, with no spread paid beyond the cost assumption.

## What would change the conclusion

* A survivorship-free dataset showing a materially higher gross Sharpe.
* Execution below about 1.5 bps per side all-in, including impact, at this turnover.
* A version that keeps the gross signal but trades far less, tested on data it wasn't designed on and deflated for the attempt.

## Reproduce

```bash
pip install -e ".[all]"
sarb pca                                        # 2010–2025, about 5 minutes after the first download
sarb pca --start 2000-01-01 --end 2007-12-31    # the paper's period
sarb pca --save-panel data/frozen               # freeze the exact dataset; replay with --panel-dir
```

Core code: [`strategy/pca_residual.py`](../src/sarb/strategy/pca_residual.py), [`data/universe.py`](../src/sarb/data/universe.py), [`research/pca_study.py`](../src/sarb/research/pca_study.py), [`backtest/engine.py`](../src/sarb/backtest/engine.py). Tests check the vectorised maths against a slow stock-by-stock re-implementation of the paper's appendix, that the hedged book has zero in-sample factor exposure, that corrupting future prices changes nothing before the cutoff, and that the execution modes agree in the cases where they must.

**Reference.** M. Avellaneda and J.-H. Lee, "Statistical arbitrage in the US equities market", *Quantitative Finance* 10(7), 761–782, 2010.
