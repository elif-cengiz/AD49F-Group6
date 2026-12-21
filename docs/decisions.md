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

## Final project rules

Fixed on 2026-12-18 and agreed by the whole team in the group chat, before any test-period (2021–2026) strategy or alarm result was computed. Only training-period (2015–2020) alarm diagnostics had been seen. These rules were written into this file only on 2026-12-20, after the test-period backtest and race had been run; the rules themselves are the ones agreed in the chat on 2026-12-18 and were not changed.

| Decision | Value | Reason | Date | Decided by |
| --- | --- | --- | --- | --- |
| Portfolios compared | BIST 100 buy-and-hold · equal weight (1/N) · cluster-balanced without alarm · with PCA alarm · with clustering alarm · with combined alarm | The effect of an alarm is measured against cluster-balanced without alarm | 2026-12-18 | Team |
| Number of clusters | k = 2, chosen by silhouette on training data; not changed | Rule fixed in advance. Concentration (BIMAS + MGROS ≈ 50%) is reported, and a position cap is tried only as a robustness scenario | 2026-12-18 | Team |
| Alarm window | 120 trading days for both alarms, each window including the current close | Same window so the race is fair | 2026-12-18 | Team |
| PCA alarm | Absorption ratio of the first 4 components of the covariance matrix. On when strictly above the training 90th percentile, off when at or below the training median | Hysteresis avoids switching back and forth around one threshold | 2026-12-18 | Team |
| Clustering alarm | Rolling silhouette with the training k. On when strictly below the training 10th percentile, off when at or above the training median | Mirrors the PCA alarm | 2026-12-18 | Team |
| Combined alarm | OR: True OR NA = True, False OR NA = NA; NA keeps the last valid state | Either eye can reduce risk | 2026-12-18 | Team |
| Alarm state at the start of the test | Continues from the training period (both alarms were off on 2020-12-31) | Causal; equivalent to starting both off | 2026-12-18 | Team |
| Exposure | 100% stocks when no alarm, 50% stocks + 50% cash when the alarm is on | | 2026-12-18 | Team |
| Cash | TRY cash with 0% nominal return | No interest-rate data in the frozen set. Conservative for the alarm portfolios; stated as a limitation. Gold only as a robustness scenario | 2026-12-18 | Team |
| Timing | Signal known at the close of day t; trade at the close of t+1; new weights earn returns from t+2 on | Only closing prices are available; no trading at the close that produced the signal | 2026-12-18 | Team |
| Alarm checks | Every trading day. Stock weights follow the monthly cluster-balanced target; when the alarm switches off, full exposure returns at the next close with that month's target | Alarm reacts daily, portfolio structure stays monthly | 2026-12-18 | Team |
| Start of the test | All portfolios start in cash and buy at the close of the first test day; the first purchase pays costs like any other trade | Same starting cost for every portfolio | 2026-12-18 | Team |
| Costs | 10 bp commission per side on traded value; slippage 10 bp per side in the main scenario, 5 and 20 bp as robustness | | 2026-12-18 | Team |
| Early-warning race | As in strategy_spec.md, section 10, implemented in src/race.py (PR #24): each alarm start gets one label (warned, false or undetermined), crises and alarm starts are scored only inside their own period | Ahmet's review: no start may count as both early and false, and periods must not leak into each other | 2026-12-18 | Team |
| Robustness only (results in the main text use the rules above) | Alarm thresholds and window lengths; slippage 5 / 20 bp; gold instead of cash; position cap (level not fixed in advance) | | 2026-12-18 | Team |

## Backtest implementation details

Fixed in code (src/backtest.py, src/risk.py) before the first run on real data, 2026-12-20.

| Decision | Value | Reason | Date | Decided by |
| --- | --- | --- | --- | --- |
| Alarm switches on in mid-month | Stocks go to 50% x this month's cluster target (not 50% of the drifted holdings) | Same rule as when the alarm switches off; one target per month | 2026-12-20 | Berke |
| Monthly trade day | First trading day of each month; weights from the 250 returns before that day | Decision at the previous close, trade at the close of the first day | 2026-12-20 | Berke |
| Costs | (commission + slippage) x traded value, solved so that the cost is paid out of the portfolio | Buys and sells both pay; cash pays nothing | 2026-12-20 | Berke |
| XU100 benchmark | Bought at the close of the first test day with the same costs, never traded again | Same start as the other portfolios | 2026-12-20 | Berke |
| Return/vol | Annual geometric return / annual volatility (252 days a year) | The ratio can be checked from the two numbers next to it; the presentation used the arithmetic mean | 2026-12-20 | Berke |
| Turnover | Traded value (buys + sells) per year as a share of the portfolio, first purchase excluded | | 2026-12-20 | Berke |
| Gold scenario | Gold bought and sold with the same costs as stocks | No separate cost data | 2026-12-20 | Berke |

## Post-hoc additions

Added after the test-period results had been seen. They are reported as exploratory and do not replace the results above.

| Date | Addition | Reason | Had results been seen? |
| --- | --- | --- | --- |
| 2026-12-21 | Race with stress defined on XU100 in US dollars (Elif, PR #27) | No TRY crisis in 2021–2026. The spec uses US dollars only for portfolio performance; this stress definition was not agreed before the test results | Yes |
| 2026-12-21 | Position cap of 10% per stock (twice the equal weight) in the cluster-balanced targets, excess spread over the other stocks in proportion to their weights. Level proposed by Elif and agreed before the capped results were looked at | Concentration of k = 2 (up to 50% in one stock) | Yes, the main results |
| 2026-12-21 | Position cap of 20%, same method. Run first by Berke, before the team agreed on a level; kept so that nothing is hidden | | Yes |
| 2026-12-21 | Gold traded one day later than the stocks | Gold closes in New York a few hours after Borsa Istanbul; checks that the gold result is not a timing effect | Yes |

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
