# Honesty contract — fixed decisions

This file is filled in and committed BEFORE looking at any results. Every later change is added as a
separate row with its reason and date (old rows are never deleted).

| Decision | Value | Reason | Date | Decided by |
| --- | --- | --- | --- | --- |
| Data period | 2024-01-01 – 2026-10-01 | Project scope | | |
| Train/test split | 2025-06-30 | Roughly 55% / 45% | | |
| Return type | Daily log returns, auto_adjust=True | Adjusts for bonus issues and dividends | | |
| Missing data rule | Stocks with more than 5% missing data are dropped | | | |
| PCA input | Correlation matrix (standardized returns) | Removes scale differences | | |
| Number of factors | Components above the Marchenko–Pastur threshold | Separates signal from noise | | |
| Clustering | Average linkage, distance sqrt(0.5(1-ρ)) | Mantegna (1999) | | |
| Choice of k | Silhouette, k = 2..8, training data only | | | |
| Backtest | Monthly rebalancing, 250-day look-back, 10 bp one-way cost | | | |

## Later changes

| Date | Change | Reason | Had results been seen? |
| --- | --- | --- | --- |
| 2026-12-16 | Data period: 2024-01-01 – 2026-10-01 becomes 2015-01-01 – 2026-10-01 | The final project needs several stress periods (2018, Covid, December 2021, March 2025) | Partly: the presentation results (tag v1-results) cover 2024–2026. No alarm or final-project result had been seen |
| 2026-12-16 | Train/test split: 2025-06-30 becomes 2020-12-31 | Stress periods on both sides of the split | Partly, same as above: 2024–2026 is now in the test period and is not fully unseen. To be stated in the limitations |
| 2026-12-16 | Gold added (GC=F in USD, converted with USD/TRY) | Possible safe asset when the alarm is on | No |
| 2026-12-16 | Price-limit check uses ±20% before 2020-03-13 and ±10% from that day on | Borsa Istanbul changed the limit on that day | No |
| 2026-12-16 | Session of 2023-02-08 removed | The exchange cancelled every trade of that day after the earthquake | No |
| 2026-12-16 | XU100 put on a single scale in code | Two zeros were removed from the index on 2020-07-27 | No |
| 2026-12-16 | USD/TRY moved back one day in code | Yahoo stamps the rate one day late (the crash of 2021-11-23 is in the row of 2021-11-24). Uncorrected, gold would look better after an alarm than it was. Weekend moves are booked on Friday | Data checks only, no alarm or portfolio result |
| 2026-12-16 | A day is dropped when at least 75% of the stocks returned exactly 0 (before: all stocks) | Stale Yahoo quotes on 2015-03-31 and 2020-03-11; the next return covers both days | Data checks only |
