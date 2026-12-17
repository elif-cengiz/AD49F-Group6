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

Fit the threshold on finite scores through the inclusive training date. For n sorted scores and quantile q, use linear interpolation at zero-based rank `(n − 1) × q`. The implementation requires at least five finite training scores. A score strictly below the threshold triggers the alarm. The lagged change helper supports assessing a separate decline rule.

| Function | Contract |
| --- | --- |
| `rolling_silhouette(returns, *, window, k, method="average", return_diagnostics=False)` | Returns a float Series on the input date index. Warm-up and undefined windows have `NaN`. Optional diagnostics report the realized cluster count, status, and reason. |
| `fit_cluster_threshold(scores, *, train_end, quantile=0.10)` | Returns a finite scalar fitted on dates through `train_end`. |
| `cluster_alarm(scores, *, threshold)` | Returns a nullable Boolean Series on the same dates. Below the threshold is `True`, equality or above is `False`, and an unavailable score is `pd.NA`. |
| `silhouette_change(scores, *, periods)` | Returns the current score minus the score at the specified observation lag, on the same dates. A missing endpoint yields `NaN`. |

The signal is available after its indexed observation close. The backtest must map it to a later executable price and apply the exposure change from the fill onward. With close-only prices, execution at the next observed close makes the new weights effective for the subsequent return interval. The backtest owns the missing-signal policy, exposure changes, cash or gold allocations, turnover, and costs. Verify FX and gold quote availability at the intended fill. The frozen pipeline shifts USD/TRY labels and documents that the Friday row can include weekend moves.

## Verification

- The complete synthetic suite passed **54 of 54 tests** in the project virtual environment, including 17 clustering tests and 17 alarm tests. Checks cover distances, weights and label alignment, tied merges, exact trailing windows, undefined inputs, threshold calibration, and future-data perturbations.
- The hand-worked portfolio fixture used two clusters with volatilities (0.10, 0.20) and (0.15, 0.15). The code produced weights (1/3, 1/6, 1/4, 1/4).
- The threshold fixture used scores (0.10, 0.20, 0.30, 0.40, 0.50) and produced a linear 10th percentile of 0.14. Applying it to (0.10, 0.14, 0.20, NaN) produced `True`, `False`, `False`, and `pd.NA`.
- The read-only real-data smoke test used Berke's frozen commit `ffc33ba443f9faf5e4b0c674c2dc21b53b773a7e`. Both frozen CSV hashes matched the manifest. The cleaning code received price rows only through 2020-12-31 and returned 1,505 training observations for 20 stocks from 2015-01-05 through 2020-12-31.

| Provisional training check | Result |
| --- | --- |
| Training-only search from `k=2` through `k=8` | `k=2`, full-training silhouette 0.127412 |
| Rolling silhouette with 120 observations | 1,386 valid scores, 119 warm-up dates, zero invalid full windows. All scored windows realized two groups. |
| Rolling score distribution | Mean 0.149762, standard deviation 0.036806, min 0.088776, Q1 0.125281, median 0.139848, Q3 0.166652, max 0.280657 |
| Fitted threshold and frequency | 0.114099, with 139 of 1,386 valid scores below it (10.03%) |
| Final 250-observation training portfolio | 20 finite, nonnegative weights summing to 1. BIMAS and MGROS received 27.72% and 22.28%. |

## Limitations and pending decisions

- The extended-sample training result `k=2` is provisional. The earlier presentation selected `k=8` on its shorter training sample. The 120-observation window and 10th-percentile threshold have yet to receive final team approval.
- The training alarm frequency near 10% follows mechanically from quantile calibration and provides no evidence of predictive ability. Early training scores are retrospective because the provisional `k` and threshold were fitted using the full training period. Freeze choices before evaluation.
- BIMAS and MGROS jointly received 50% of capital in the final training portfolio. Equal group capital can concentrate exposure in individual stocks and sectors.
- Silhouette measures relative cluster separability. Absolute market correlation and the number of independent risk factors require separate measures.
- The fixed stock universe and prior examination of parts of the historical sample limit the interpretation of out-of-sample results. This work leaves the 2021–2026 strategy test period unevaluated and establishes no final strategy performance conclusions.
- The team still needs to agree on the common PCA/clustering signal interface, alarm combination and missing-signal handling, defensive allocations, and executable timing. The low-score versus sudden-decline rule remains open.
