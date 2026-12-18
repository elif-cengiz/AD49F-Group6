# Clustering methodology

## Cluster-balanced portfolio

For assets i and j, compute Pearson correlation ρᵢⱼ from their stock log returns and convert it to correlation distance:

`d(i, j) = √((1 − ρᵢⱼ) / 2)`

The distance matrix is symmetric with a zero diagonal. Missing or nonfinite returns, constant series, and undefined correlations are rejected. Average-linkage hierarchical clustering joins the two groups with the smallest mean pairwise distance between their members. Tied merge distances can produce fewer clusters than requested.

Choose `k` by comparing silhouettes for the configured candidates 2 through 8 on the training return matrix. A valid partition has at least two realized clusters and fewer clusters than assets. Keep the chosen request fixed for subsequent evaluation. At each rebalance, estimate portfolio weights with only the historical window available before the rebalance.

If the cut realizes G groups, each receives 1/G of capital. For asset i in group g, let s(i) be its sample standard deviation of returns with divisor T − 1. Then:

`w(i) = (1 / G) × (1 / s(i)) / Σ[j in g] (1 / s(j))`

Weights must be finite, nonnegative, and sum to one. A singleton receives its full group allocation. `cluster_weights_from_labels(window, labels)` accepts ticker-indexed labels or positional labels in column order. `cluster_risk_weights(window, k, method="average")` fits a partition and applies the same weighting rule. Both return a ticker-indexed Series and reject zero or nonfinite volatility.

## Rolling silhouette and alarm

For date t, use exactly W trading observations through that close. Recompute distances and the partition in each window using the fixed `k`. For each asset, let a be the mean distance to the other members of its group, and b its smallest mean distance to another group. Its silhouette is `(b − a) / max(a, b)` when defined, with a score of zero for a singleton. The window statistic is the mean asset silhouette from the same precomputed distance matrix. A lower value indicates weaker relative separation. Its value as a stress indicator is an empirical hypothesis.

Fit both thresholds on finite scores through the inclusive training date. For n sorted scores and quantile q, use linear interpolation at zero-based rank `(n − 1) × q`. The implementation requires at least five finite training scores. The approved rolling window uses 120 observations. The clustering alarm starts inactive, activates strictly below the training 10th percentile, and clears at or above the training median. Between thresholds the state persists. Missing scores produce an unknown output and preserve the internal state. The lagged change helper remains available for research.

| Function | Contract |
| --- | --- |
| `rolling_silhouette(returns, *, window, k, method="average", return_diagnostics=False)` | Returns a float Series on the input date index. Warm-up and undefined windows have `NaN`. Optional diagnostics report the realized cluster count, status, and reason. |
| `fit_cluster_thresholds(scores, *, train_end, on_quantile=0.10, off_quantile=0.50)` | Returns the two training quantiles as `(on, off)`. |
| `cluster_alarm(scores, *, on, off)` | Final strategy interface. Returns a nullable Boolean Series on the same dates with no execution lag. The legacy `threshold=` call sets both thresholds to the same value. |
| `alarm_onsets(alarm)` | Returns a Series of onset dates named `onset`, like the PCA helper. Only inactive-to-active transitions count. Missing dates give no extra onsets. |
| `silhouette_change(scores, *, periods)` | Returns the current score minus the score at the specified observation lag, on the same dates. A missing endpoint yields `NaN`. |

The signal is available after its indexed observation close. The backtest must map it to a later executable price and apply the exposure change from the fill onward. With close-only prices, execution at the next observed close makes the new weights effective for the subsequent return interval. The backtest owns the missing-signal policy, exposure changes, cash or gold allocations, turnover, and costs. Verify FX and gold quote availability at the intended fill. The frozen pipeline shifts USD/TRY labels and documents that the Friday row can include weekend moves.

## Verification

- Both integrated test runners passed **80 of 80 tests**, including all six frozen-data tests with the required CSVs present. Checks cover distances, weights and label alignment, tied merges, trailing windows, threshold calibration, future-data perturbations, and matching PCA and clustering onset behavior.
- The hand-worked portfolio fixture used two clusters with volatilities (0.10, 0.20) and (0.15, 0.15). The code produced weights (1/3, 1/6, 1/4, 1/4).
- The threshold fixture used scores (0.10, 0.20, 0.30, 0.40, 0.50) and produced a linear 10th percentile of 0.14. Applying it to (0.10, 0.14, 0.20, NaN) produced `True`, `False`, `False`, and `pd.NA`.
- With `on=0.10` and `off=0.20`, the hand-worked scores `[0.25, 0.10, 0.09, 0.15, NaN, 0.12, 0.20, 0.15, 0.08]` produced `[False, False, True, True, pd.NA, True, False, False, True]` and onsets at zero-based positions 2 and 8.
- The read-only real-data smoke test used Berke's frozen commit `ffc33ba443f9faf5e4b0c674c2dc21b53b773a7e`. Both frozen CSV hashes matched the manifest. The cleaning code received price rows only through 2020-12-31 and returned 1,505 training observations for 20 stocks from 2015-01-05 through 2020-12-31.

| Provisional training check | Result |
| --- | --- |
| Training-only search from `k=2` through `k=8` | `k=2`, full-training silhouette 0.127412 |
| Rolling silhouette with 120 observations | 1,386 valid scores, 119 warm-up dates, zero invalid full windows. All scored windows realized two groups. |
| Rolling score distribution | Mean 0.149762, standard deviation 0.036806, min 0.088776, Q1 0.125281, median 0.139848, Q3 0.166652, max 0.280657 |
| Fitted hysteresis thresholds | Activate below 0.114099 and clear at or above 0.139848 |
| Hysteresis diagnostics | 11 episodes and 413 active observations out of 1,386 valid scores (29.80%). The 119 warm-up observations remain unknown. |
| Final 250-observation training portfolio | 20 finite, nonnegative weights summing to 1. BIMAS and MGROS received 27.72% and 22.28%. |

### Training alarm episodes

Duration counts trading observations from onset through the last active date, inclusive. All episodes closed during training and none contained an unavailable observation.

| Onset | Last active date | Duration |
| --- | --- | ---: |
| 2015-06-29 | 2015-07-31 | 24 |
| 2015-09-07 | 2015-10-30 | 37 |
| 2015-11-27 | 2016-01-04 | 26 |
| 2016-07-13 | 2016-10-31 | 74 |
| 2016-12-09 | 2017-02-03 | 41 |
| 2017-07-05 | 2017-08-18 | 33 |
| 2017-09-08 | 2017-11-03 | 41 |
| 2018-02-05 | 2018-08-09 | 131 |
| 2018-08-17 | 2018-08-27 | 3 |
| 2018-08-29 | 2018-08-29 | 1 |
| 2018-11-29 | 2018-11-30 | 2 |

## Limitations and pending decisions

- The extended-sample training fit selected `k=2`. The earlier presentation selected `k=8` on its shorter training sample.
- The earlier single-threshold result of 139 days (10.03%) reflects the training quantile. Hysteresis adds persistence, leading to 413 active days. Both are retrospective diagnostics, since `k` and the thresholds were fitted on the full training sample. They provide no evidence of predictive ability.
- BIMAS and MGROS jointly received 50% of capital in the final training portfolio. Equal group capital can concentrate exposure in individual stocks and sectors.
- Silhouette measures relative cluster separability. Absolute market correlation and the number of independent risk factors require separate measures.
- The fixed stock universe and prior examination of parts of the historical sample limit the interpretation of out-of-sample results. This work leaves the 2021–2026 strategy test period unevaluated and establishes no final strategy performance conclusions.
- Before backtesting, use the same boundary convention for both alarms. Either replay pre-boundary observations with the frozen training thresholds and carry the resulting states forward, or start both internal states inactive at the boundary. Keep rolling-score warm-up and portfolio initialization separate from that choice.
