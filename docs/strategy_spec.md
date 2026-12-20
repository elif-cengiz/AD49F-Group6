# Strategy specification

**Status:** approved by the team on 2026-12-18, before any test-period (2021–2026) alarm or portfolio result was seen.
**Owner:** Elif. Every rule below is fixed. A later change is recorded as a new row in [decisions.md](decisions.md) with its reason and whether results had been seen.

## 1. Question

Twenty BIST stocks behave like far fewer independent bets, and diversification is weakest in stress. We build a cluster-balanced portfolio and add an alarm that cuts equity exposure when diversification collapses. Two unsupervised "eyes" compete as the alarm:

- **PCA eye:** the absorption ratio rises (a few common factors explain most of the movement).
- **Clustering eye:** the rolling silhouette score falls (clusters dissolve into one block).

Research question: in BIST stress periods, which eye warned earlier, and does either alarm improve the portfolio after costs?

## 2. Data

| Item | Rule |
| --- | --- |
| Universe | The 20 stocks of the presentation (fixed list in `src/config.py`) |
| Period | 2015-01-01 to 2026-10-01, frozen on 2026-12-16 (checksums in [manifest.json](../data/manifest.json)) |
| Loading | `load_data()` only, never the raw CSV. It aligns XU100 and USD/TRY to BIST trading days and corrects the one-day USD/TRY stamp |
| Returns | Daily log returns of adjusted closes |
| Cleaning | As recorded in decisions.md (date-dependent price limits, removed 2023-02-08 session, XU100 redenomination, stale days) |

## 3. Training and test periods

- **Training:** through 2020-12-31. All thresholds, `k` and quantiles are fitted here only.
- **Test:** from 2021-01-04 to 2026-10-01. The models never see it while fitting.

## 4. Base portfolio (clustering)

- Distance `sqrt((1 − ρ) / 2)`, average linkage.
- `k` is chosen **once** on training data by the highest silhouette over 2–8 and then fixed. Result: **k = 2**.
- Every month, clusters are refitted on the trailing **250** observations before the rebalance.
- Equal capital per cluster, inverse volatility within each cluster.

## 5. PCA eye (`src/alarm_pca.py`)

- Absorption ratio = share of total variance in the first **4** eigenvalues of the **covariance** matrix (consistent with the presentation).
- Rolling window: **120** observations, including the current close.
- **On:** ratio strictly above the training **90th percentile** (0.7321).
- **Off:** ratio at or below the training **median** (0.6757).

## 6. Clustering eye (`src/alarm_cluster.py`)

- Mean silhouette of the fixed-`k` partition on each trailing **120**-observation window.
- **On:** score strictly below the training **10th percentile**.
- **Off:** score at or above the training **median**.

Both eyes use the same rule (switch on in the 10% tail of the training distribution, switch off at the training median), so the comparison is fair.

## 7. Combined alarm and missing signals

- Combined alarm = PCA **OR** clustering. `True OR NA = True`, `False OR NA = NA`.
- A missing signal keeps the last valid state.
- Before the first valid signal, equity exposure is 100%. On 2020-12-31 (end of training) both alarms are off, so starting the test "off" and continuing from the training state give the same result.

## 8. Exposure, timing and costs

| Item | Rule |
| --- | --- |
| Check frequency | Alarms are checked **daily**; clustering weights are refitted **monthly** |
| Exposure | No alarm: 100% equity. Alarm on: **50%** equity, 50% defensive sleeve |
| Defensive sleeve | TRY cash at **0%** nominal return (main scenario). This penalises the alarm portfolios and is reported as a limitation. A TLREF scenario is added if a reliable historical series is found |
| Timing | Decision at the close of day t, trade at the close of t+1, new weights earn returns from t+2 |
| Restore | When the alarm switches off, full exposure is restored at the next close with the current month's cluster weights |
| Start | Every portfolio starts in cash and pays the cost of its first allocation |
| Commission | 10 bp one-way on traded notional |
| Slippage | 10 bp main scenario; 5 bp and 20 bp as robustness |
| Same-day trades | A monthly rebalance and an alarm change on the same day are netted into one trade and charged once |

## 9. Portfolios compared

1. XU100 buy-and-hold
2. Equal weight
3. Cluster-balanced, no alarm
4. Cluster-balanced + PCA alarm
5. Cluster-balanced + clustering alarm
6. Cluster-balanced + combined alarm

**Metrics:** annual return, volatility, return/volatility, maximum drawdown, turnover, results in TRY and USD. **Concentration:** maximum stock weight, maximum sector weight, HHI and 1/HHI.

## 10. Early-warning race (`src/race.py`)

- **Stress day:** XU100 closes more than **15%** below its close 20 trading days earlier.
- **Crisis:** consecutive stress days form one crisis; crises less than 20 trading days apart are merged, because their 20-day windows overlap.
- **Start of the fall:** the highest XU100 close in the 20 trading days before the crisis's first stress day.
- **Alarm start:** the first day of each run of alarm days (`alarm_onsets`). Each start is counted separately.
- **Early warning:** an alarm starts in the **60** trading days up to and including the start of the fall. **Lead time** = trading days from the earliest such start to the start of the fall.
- **Late warning:** reported separately when the first alarm start falls after the start of the fall but no later than the first stress day.
- **Warned start:** an alarm start between 60 trading days before a crisis's start of the fall and that crisis's last stress day. Every early or late warning is therefore a warned start, so no start can be both an early warning and a false alarm.
- **False alarm:** an alarm start that is not a warned start and has at least 80 trading days of data after it in the same period (60 days plus the 20-day stress window, because a fall that starts within 60 days is only recognised up to 20 days later).
- **Undetermined:** an alarm start that is not a warned start and has fewer than 80 trading days of data after it in the same period. It is listed separately.
- **Periods:** training and test are scored separately. Only crises whose first stress day lies in the period and alarm starts inside the period count, and the period end acts as the end of the data. Stress days still use the full history for their 20-day look-back.
- All day counts are trading days. The test period is the answer to the research question.

## 11. Robustness scenarios

Slippage 5 and 20 bp; gold as the defensive sleeve (after checking quote timing); a position cap (level fixed before it is run); TLREF cash if available.

## 12. Known limitations, stated in advance

- 2024–2026 was analysed in the presentation, so part of the test period is not fully unseen.
- The fixed universe of today's large stocks creates survivorship bias.
- With k = 2, the training portfolio put about 50% into BIMAS and MGROS; concentration is reported, not corrected.
- Cash at 0% understates the alarm portfolios in a high-interest economy.
- One market, a handful of crises: results are illustrative, not statistical proof.
