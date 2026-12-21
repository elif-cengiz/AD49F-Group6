# Backtest integration contract

The clustering and both hysteresis alarm interfaces are implemented. The execution, exposure, and accounting rules are a handoff for the backtest owner. The [parameter proposal](proposed_final_parameters.md) records the earlier proposal. The approved hysteresis rules and the remaining initialization decision are recorded here.

## Implemented interfaces

Use real daily stock returns from `load_data()`. The first result is a date-by-ticker DataFrame of log returns. The other results are aligned XU100 and USD/TRY log return Series. `load_gold()` separately returns an aligned TRY gold log return Series.

| Function signature | Input and result |
| --- | --- |
| `corr_distance(r: pd.DataFrame) -> np.ndarray` | Stock return observations. Returns a square Pearson distance matrix in ticker order, using `sqrt((1 - correlation) / 2)`. |
| `hier_labels(r: pd.DataFrame, k: int, method: str = "average")` | Returns a tuple of cluster labels in ticker order, a SciPy linkage matrix, and the square distance matrix. Ties can yield fewer realized clusters than requested. |
| `silhouette_scores(train: pd.DataFrame, method: str = "average") -> dict` | Returns scores by requested `k` for valid training partitions. |
| `choose_k(train: pd.DataFrame) -> int` | Takes an already sliced training DataFrame. Selects by silhouette from the configured candidates 2 through 8 when no predeclared override is set. |
| `cluster_weights_from_labels(window: pd.DataFrame, labels) -> pd.Series` | Accepts a ticker-indexed label Series or a positional sequence in column order. Returns finite, nonnegative weights indexed by ticker and summing to one. |
| `cluster_risk_weights(window: pd.DataFrame, k: int, method: str = "average") -> pd.Series` | Fits clusters and applies equal capital across realized clusters and inverse sample volatility within them. Returns a ticker-indexed Series. |
| `rolling_silhouette(returns: pd.DataFrame, *, window: int, k: int, method: str = "average", return_diagnostics: bool = False) -> pd.Series \| tuple[pd.Series, pd.DataFrame]` | Returns float scores on the original dates, optionally with realized group count, status, and reason for undefined windows. |
| `fit_cluster_thresholds(scores: pd.Series, *, train_end, on_quantile: float = 0.10, off_quantile: float = 0.50) -> tuple[float, float]` | Returns `(on, off)` using linear quantiles of at least five finite scores through the inclusive training calendar date. The single-quantile fitter remains available. |
| `cluster_alarm(scores: pd.Series, *, on: float, off: float) -> pd.Series` | Final strategy call. Starts inactive, activates strictly below `on`, clears at or above `off`, and preserves state between thresholds. Unavailable scores yield `pd.NA` without changing state. The legacy `threshold=` form sets both thresholds equal. |
| `alarm_onsets(alarm: pd.Series) -> pd.Series` | Returns inactive-to-active transition dates as a Series named `onset`. Missing days are ignored. The result matches the PCA onset interface. |
| `silhouette_change(scores: pd.Series, *, periods: int) -> pd.Series` | Returns the current score minus the score at the observation lag. Missing endpoints give `NaN`. |

Rolling silhouette refits the average-linkage partition with a fixed requested `k` on exactly the trailing `window` observations, including the current close. It scores the partition using that window's precomputed distance matrix. Warm-up dates, undefined correlations, and cuts with fewer than two or as many groups as assets produce `NaN`. Calibrate `k` and both thresholds only on training observations, then freeze them before evaluation.

### Example calls for Berke

Replace the two duplicated backtest weighting definitions with imports under their existing names. The following example assumes `rets` is the loaded stock return DataFrame and `rebalance_close` is a trading date at whose close the base equity allocation is filled.

```python
from src.clustering import choose_k, cluster_risk_weights, cluster_weights_from_labels
from src.config import LOOKBACK, TRAIN_END

train = rets.loc[:TRAIN_END]
k = choose_k(train)
history = rets.loc[rets.index < rebalance_close].tail(LOOKBACK)
equity_target = cluster_risk_weights(history, k)
# For a caller with an explicit ticker-indexed partition:
# equity_target = cluster_weights_from_labels(history, labels_by_ticker)
```

This example uses the approved 120-observation window and replays prior scores through `observation_close`. Replaying scores is one option for carrying state across the test boundary. The team must settle the boundary convention for both alarms before backtesting. During training, using the final training parameters gives retrospective diagnostics.

```python
from src.alarm_cluster import cluster_alarm, fit_cluster_thresholds, rolling_silhouette

alarm_window = 120
training_scores = rolling_silhouette(train, window=alarm_window, k=k)
on, off = fit_cluster_thresholds(training_scores, train_end=TRAIN_END)
observed = rets.loc[:observation_close]
scores = rolling_silhouette(observed, window=alarm_window, k=k)
alarm_at_close = cluster_alarm(scores, on=on, off=off).iloc[-1]
```

## Proposed backtest handoff

- **Signal alignment.** PCA and clustering alarms both return close-dated pandas nullable Boolean Series. PCA activates strictly above the training 90th percentile and clears at or below the median. Clustering activates strictly below the training 10th percentile and clears at or above the median. Align both to the BIST trading calendar, preserving `pd.NA` for unavailable observations. Under the approved OR rule, an available `True` triggers the combined signal. An unresolved combined signal retains the previous exposure state.
- **Test-boundary initialization.** Both alarm functions start inactive at the first supplied observation. Use the same convention for both at the test boundary. Explicitly agree whether to replay training scores with frozen thresholds and carry forward both states, or start both states inactive from the first test score. Rolling windows may contain historical training observations under either convention. Specify opening portfolio exposure and whether the final training observation can initiate a first test-period fill.
- **Observation, execution, and returns.** A signal dated at close t is known after that close. Under the proposed close-only convention, it can fill at the next available close. The old holdings earn the close-to-close return ending at the fill. The new holdings earn the return interval beginning at the fill. Keep the observation date, fill date, and realized return interval distinct in the backtest output.
- **Calendar and drift.** Compute the base equity targets on the monthly schedule from the trailing estimation window before the fill. Layer daily alarm-driven exposure changes on top of the equity allocation. Track shares and cash between fills so weights drift with prices. Define how to restore the equity sleeve after an alarm, including which equity weights to restore between monthly rebalances.
- **Net turnover and costs.** If a monthly rebalance and an alarm transition share a fill date, combine them into one final target. Compute each trade from drifted pre-fill holdings to that target and charge costs once on the resulting net traded notional. Apply commission and any approved slippage to the buy and sell notional of traded instruments. The cash balancing leg has no separate equity commission. Agree on the cost of any initial allocation, the turnover reporting denominator, and the cost model for defensive instruments.
- **USD conversion.** If USD/TRY is TRY per USD and its aligned log return is `fx_log`, convert the net TRY portfolio simple return as `usd_return = (1 + try_return) / exp(fx_log) - 1`. Equivalently, divide TRY wealth by the USD/TRY level at each matched valuation timestamp. An unavailable FX observation requires an explicit policy. Verify the quote timestamp before using the frozen FX series for execution-sensitive comparisons.
- **Drawdown.** Prepend initial wealth `V_0 = 1` to the net return wealth path. At each date divide wealth by the running peak, including initial wealth, and subtract one. The minimum is maximum drawdown under the signed convention. This includes any loss in the first realized interval.

## Frozen dataset

Use the two extended CSVs in [the checksum manifest](../data/manifest.json) from Berke's freeze commit `ffc33ba443f9faf5e4b0c674c2dc21b53b773a7e`. Verify both SHA-256 values under the pipeline's line-ending normalization before running an evaluation. Require the files and manifest to be present before calling the loader so a missing cache cannot trigger a download. The verified pipeline yields 20 stocks and 2,941 aligned observations. The recorded training cutoff is 2020-12-31 and the first test observation is 2021-01-04.

## Approved primary comparison set

1. BIST 100 buy-and-hold benchmark.
2. Equal-weight equity portfolio.
3. Cluster-balanced equity portfolio without alarms.
4. Cluster-balanced portfolio with PCA alarm.
5. Cluster-balanced portfolio with clustering alarm.
6. Cluster-balanced portfolio with combined alarms.

Use a common comparison window, valuation convention, and performance metric definitions. For the benchmark, use Berke's aligned XU100 series and label the return coverage according to the source series. Gold may be assessed as a separate robustness scenario after the team verifies its executable quote and matching USD/TRY timing. Berke's FX alignment can place weekend moves on Friday, and a daily gold quote may follow the BIST close.

## Concentration diagnostics

In the final 250-observation training portfolio, BIMAS and MGROS received approximately 27.72% and 22.28% respectively. Together they formed a retail cluster receiving 50% of capital. Equal capital across clusters does not equalize risk contributions. Volatility, covariance, and the number of stocks in each cluster still affect portfolio risk and concentration.

Report the maximum stock weight, maximum sector weight from the configured sector map, the stock-level Herfindahl-Hirschman index `HHI = sum(w_i ** 2)`, and the effective number of holdings `1 / HHI`. Use equity-sleeve weights normalized to sum to one for concentration comparisons, and report total-portfolio maximum weights and equity exposure alongside them. A position cap is a separate possible robustness scenario. Its level and redistribution method remain open.
