# Final project results

The frozen-data backtest covers **2021-01-04 through 2026-10-01** (1,436 trading observations). Training ended on **2020-12-31**. The training fit chose `k = 2`, with PCA on above 0.7321 and off at or below 0.6757, and clustering on below 0.1141 and off at or above 0.1398. The [strategy specification](strategy_spec.md) defines the primary tests. The [decision log](decisions.md) distinguishes the rules agreed before test results from later additions.

## Pre-specified portfolio comparison

The primary scenario uses TRY cash at zero nominal return as a defensive sleeve and charges 10 bp commission plus 10 bp slippage per side on traded notional. Returns are net of costs, including the first allocation. Annual return is geometric, volatility uses 252 trading days per year, and return/volatility divides those two quantities. Max drawdown is signed and includes initial capital in the peak calculation. USD returns convert the same net TRY return series using aligned USD/TRY changes.

### TRY

| Portfolio | Annual return | Annual volatility | Return / vol | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| XU100 buy-and-hold | 44.59% | 28.03% | 1.591 | -22.86% |
| Equal weight | 59.85% | 29.45% | 2.032 | -21.35% |
| Cluster-balanced, no alarm | 65.28% | 31.32% | 2.084 | -25.51% |
| Cluster + PCA alarm | 37.71% | 22.17% | 1.701 | -23.52% |
| Cluster + clustering alarm | 60.28% | 28.86% | 2.088 | -21.41% |
| Cluster + combined alarm | 34.11% | 20.22% | 1.687 | -19.61% |

[TRY metrics](../results/final_try.csv) · [Daily TRY returns](../results/final_daily_returns_try.csv)

### USD

| Portfolio | Annual return | Annual volatility | Return / vol | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| XU100 buy-and-hold | 3.84% | 32.58% | 0.118 | -44.12% |
| Equal weight | 14.80% | 33.97% | 0.436 | -33.46% |
| Cluster-balanced, no alarm | 18.70% | 34.97% | 0.535 | -34.51% |
| Cluster + PCA alarm | -1.10% | 27.10% | -0.041 | -39.68% |
| Cluster + clustering alarm | 15.11% | 32.98% | 0.458 | -41.39% |
| Cluster + combined alarm | -3.69% | 25.82% | -0.143 | -46.21% |

[USD metrics](../results/final_usd.csv)

Cluster-balanced equities without an alarm had the highest annual return in both currencies. In TRY, the clustering alarm reduced volatility from 31.32% to 28.86% and the maximum drawdown from 25.51% to 21.41% in magnitude, with a nearly unchanged return/volatility ratio (2.088 versus 2.084). The combined alarm had the smallest TRY drawdown. In USD, the clustering alarm had lower return and a deeper drawdown than the no-alarm cluster portfolio. The PCA and combined portfolios had negative USD annual returns. These are sample-specific trade-offs.

### Alarm activity and trading

| Alarm | Active share of test dates | Starts |
| --- | ---: | ---: |
| PCA | 69.85% | 4 |
| Clustering | 13.51% | 8 |
| Combined | 78.06% | 5 |

| Portfolio | Annual turnover | Annual trading costs | Days with trades | Average equity share |
| --- | ---: | ---: | ---: | ---: |
| XU100 buy-and-hold | 0.00% | 0.03% | 1 | 100.00% |
| Equal weight | 76.85% | 0.19% | 70 | 100.00% |
| Cluster-balanced, no alarm | 233.96% | 0.50% | 70 | 100.00% |
| Cluster + PCA alarm | 205.46% | 0.45% | 77 | 65.56% |
| Cluster + clustering alarm | 360.87% | 0.76% | 86 | 93.27% |
| Cluster + combined alarm | 213.24% | 0.46% | 79 | 61.45% |

Turnover sums purchases and sales and excludes the initial purchase. Annual trading costs and days with trades include that purchase. The reported equity share includes the index holding for XU100 buy-and-hold. [Alarm activity CSV](../results/final_alarm_activity.csv) · [Trading CSV](../results/final_trading.csv)

### Concentration

| Equity target | Largest stock, mean / peak | Largest sector, mean / peak | HHI, mean / peak | Effective holdings, mean / max |
| --- | ---: | ---: | ---: | ---: |
| Equal weight | 5.00% / 5.00% | 20.00% / 20.00% | 0.050 / 0.050 | 20.00 / 20.00 |
| Cluster-balanced (monthly targets) | 37.12% / 50.00% | 46.11% / 50.00% | 0.197 / 0.264 | 6.49 / 16.68 |

These are monthly stock targets normalized to 100% equity. HHI is the sum of squared stock weights, and effective holdings are calculated as 1/HHI at each target. Equal cluster capital can concentrate individual stocks and sectors. [Concentration CSV](../results/final_concentration.csv)

## Original early-warning test in TRY

A stress day requires XU100 in TRY to close **more than 15%** below its close 20 trading days earlier. All three signals missed the one qualifying training crisis, in 2020. **No crisis qualified during the 2021–2026 test period under this original TRY definition.** The PCA, clustering, and combined signals recorded 4, 8, and 5 starts respectively. The protocol classified all of those starts as false alarms. With zero qualifying test crises, the test cannot establish which alarm warns earlier. [Early-warning race](race_results.md)

## Pre-specified robustness checks in TRY

The slippage sensitivity keeps commission at 10 bp per side. Each cell shows annual return / return-to-volatility.

| Portfolio | 5 bp slippage | 10 bp baseline | 20 bp slippage |
| --- | ---: | ---: | ---: |
| XU100 buy-and-hold | 44.60% / 1.591 | 44.59% / 1.591 | 44.56% / 1.590 |
| Equal weight | 59.93% / 2.035 | 59.85% / 2.032 | 59.70% / 2.027 |
| Cluster-balanced, no alarm | 65.49% / 2.091 | 65.28% / 2.084 | 64.87% / 2.071 |
| Cluster + PCA alarm | 37.87% / 1.707 | 37.71% / 1.701 | 37.40% / 1.687 |
| Cluster + clustering alarm | 60.58% / 2.099 | 60.28% / 2.088 | 59.67% / 2.068 |
| Cluster + combined alarm | 34.26% / 1.694 | 34.11% / 1.687 | 33.80% / 1.672 |

Gold in place of cash was specified as a robustness check subject to quote timing. The unaffected benchmark and two equity portfolios without alarms retain their baseline results.

| Gold scenario | Portfolio | Annual return | Annual volatility | Return / vol | Max drawdown |
| --- | --- | ---: | ---: | ---: | ---: |
| gold instead of cash | Cluster + PCA alarm | 61.51% | 24.10% | 2.552 | -24.66% |
| gold instead of cash | Cluster + clustering alarm | 67.38% | 29.67% | 2.271 | -26.98% |
| gold instead of cash | Cluster + combined alarm | 63.85% | 23.34% | 2.736 | -26.41% |

The BIST close, US gold futures close, and USD/TRY snapshot are asynchronous. These gold results cannot establish executable performance at the assumed timestamps. [Robustness CSV](../results/final_robustness.csv)

## Post-hoc analyses

### USD stress definition

After the TRY test produced no qualifying crisis, the team reran the same stress rules on XU100 measured in USD. The original specification had called for USD **portfolio performance**. A USD **crisis definition** was added after seeing the TRY result.

| Alarm | USD test crises | Early by race rule | Late | Missed | False starts |
| --- | ---: | ---: | ---: | ---: | ---: |
| PCA | 4 | 0 | 1 | 3 | 2 |
| Clustering | 4 | 1 | 0 | 3 | 7 |
| Combined | 4 | 1 | 1 | 2 | 2 |

The clustering and combined alarms' one “early” event had **zero trading days of lead time**. The clustering signal started on **2021-11-15**, the same date the race classifies as the start of the fall. The rule includes that date in its early window. The first qualifying stress day was **2021-11-30**. The signal did not precede the fall and could only be acted on after its observation close. [Exploratory USD race](race_results.md#post-hoc-stress-in-us-dollars-test-20212026)

### Gold timing sensitivity

The CSV labels this variant “gold, traded one day later (post hoc).” It tests sensitivity to the asynchronous closes and does not verify executable fills or which FX quote traders could have used.

| Portfolio | Annual return | Annual volatility | Return / vol | Max drawdown |
| --- | ---: | ---: | ---: | ---: |
| Cluster + PCA alarm | 62.27% | 24.05% | 2.590 | -24.92% |
| Cluster + clustering alarm | 65.73% | 29.99% | 2.192 | -32.37% |
| Cluster + combined alarm | 62.50% | 23.58% | 2.650 | -32.08% |

[Robustness CSV](../results/final_robustness.csv)

### Position caps

Position caps were contemplated in the robustness plan, but neither tested cap level was fixed before the main test results were seen. The 20% cap was run first. The 10% level was agreed before its own capped results were examined. The cap applies to the base stock targets, with excess weight redistributed proportionally. The benchmark and equal-weight portfolio are unaffected.

| Scenario | Portfolio | Annual return | Annual volatility | Return / vol | Max drawdown |
| --- | --- | ---: | ---: | ---: | ---: |
| position cap 10% (post hoc) | Cluster-balanced, no alarm | 62.28% | 29.31% | 2.125 | -21.92% |
| position cap 10% (post hoc) | Cluster + PCA alarm | 37.98% | 20.99% | 1.810 | -22.00% |
| position cap 10% (post hoc) | Cluster + clustering alarm | 58.76% | 26.87% | 2.187 | -17.88% |
| position cap 10% (post hoc) | Cluster + combined alarm | 35.12% | 19.21% | 1.828 | -17.89% |
| position cap 20% (post hoc, first run) | Cluster-balanced, no alarm | 63.99% | 29.53% | 2.167 | -22.88% |
| position cap 20% (post hoc, first run) | Cluster + PCA alarm | 38.13% | 21.19% | 1.799 | -22.79% |
| position cap 20% (post hoc, first run) | Cluster + clustering alarm | 59.73% | 27.08% | 2.206 | -19.04% |
| position cap 20% (post hoc, first run) | Cluster + combined alarm | 34.75% | 19.35% | 1.795 | -18.83% |

Both caps reduced the no-alarm portfolio's TRY drawdown and annual return relative to the uncapped results. Treat the cap comparisons as exploratory. [Robustness CSV](../results/final_robustness.csv) · [Post-hoc decisions](decisions.md#post-hoc-additions)

## Interpretation and archive

The fixed equity universe, previously examined 2024–2026 dates, zero-yield TRY cash assumption, and asynchronous gold and FX valuation constrain what can be inferred. Silhouette measures relative cluster separation, and neither the original stress test nor the exploratory USD race establishes predictive ability.

The original shorter-sample presentation results remain available at [`v1-results:docs/results.md`](https://github.com/elif-cengiz/AD49F-Group6/blob/v1-results/docs/results.md) or via `git show v1-results:docs/results.md`.
