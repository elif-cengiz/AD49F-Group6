"""Deterministic checks for the close-dated clustering alarm."""

from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_raises_regex
from sklearn.metrics import silhouette_score

from src.alarm_cluster import (
    alarm_onsets,
    cluster_alarm,
    fit_cluster_threshold,
    fit_cluster_thresholds,
    rolling_silhouette,
    silhouette_change,
)
from src.alarm_pca import alarm_onsets as pca_alarm_onsets, pca_alarm
from src.clustering import choose_k, cluster_risk_weights, hier_labels


def _returns():
    t = np.arange(15)
    x, y = np.sin(t), np.cos(t * 0.7)
    return pd.DataFrame(
        {"A": x, "B": x + 0.1 * y, "C": y, "D": y - 0.1 * x},
        index=pd.bdate_range("2020-12-01", periods=len(t), name="Date"),
    ) / 100


def _scores(values):
    return pd.Series(values, index=pd.bdate_range("2020-12-21", periods=len(values), name="Date"))


def test_rolling_preserves_index_and_has_exact_warmup():
    returns = _returns()
    scores, diagnostics = rolling_silhouette(returns, window=5, k=2, return_diagnostics=True)
    pd.testing.assert_index_equal(scores.index, returns.index)
    pd.testing.assert_index_equal(diagnostics.index, returns.index)
    assert scores.iloc[:4].isna().all()
    assert scores.iloc[4:].notna().all()
    assert diagnostics.status.iloc[:4].eq("warmup").all()
    assert diagnostics.realized_clusters.iloc[:4].isna().all()
    assert diagnostics.reason.iloc[:4].notna().all()
    assert diagnostics.status.iloc[4:].eq("valid").all()
    assert diagnostics.realized_clusters.iloc[4:].eq(2).all()
    assert diagnostics.reason.iloc[4:].isna().all()


def test_rolling_matches_direct_current_inclusive_precomputed_silhouette():
    returns = _returns()
    for method in ("average", "complete"):
        scores = rolling_silhouette(returns, window=5, k=2, method=method)
        for pos in range(4, len(returns)):
            labels, _, distances = hier_labels(returns.iloc[pos - 4:pos + 1], 2, method=method)
            expected = silhouette_score(distances, labels, metric="precomputed")
            assert_allclose(scores.iloc[pos], expected, atol=1e-12)
        assert scores.dropna().between(-1, 1).all()


def test_rolling_future_changes_do_not_affect_historical_scores():
    original = _returns()
    changed = original.copy()
    changed.iloc[9:] = np.nan
    baseline = rolling_silhouette(original, window=5, k=2)
    actual = rolling_silhouette(changed, window=5, k=2)
    pd.testing.assert_series_equal(actual.iloc[:9], baseline.iloc[:9])
    assert actual.iloc[9:].isna().all()


def test_tied_merges_with_one_realized_cluster_are_undefined():
    returns = _returns().iloc[:5]
    identical = pd.concat([returns.A] * 4, axis=1)
    identical.columns = returns.columns
    scores, diagnostics = rolling_silhouette(identical, window=5, k=2, return_diagnostics=True)
    assert np.isnan(scores.iloc[-1])
    assert diagnostics.realized_clusters.iloc[-1] == 1
    assert diagnostics.status.iloc[-1] == "invalid_cluster_count"
    assert "at least two groups" in diagnostics.reason.iloc[-1]


def test_all_singleton_realized_clusters_are_undefined():
    returns = _returns().iloc[:5]
    # Exercise the all-singleton cut independently of SciPy's near-leaf behavior.
    with patch("src.alarm_cluster.hier_labels", return_value=(np.arange(4), None, np.zeros((4, 4)))):
        scores, diagnostics = rolling_silhouette(returns, window=5, k=4, return_diagnostics=True)
    assert np.isnan(scores.iloc[-1])
    assert diagnostics.status.iloc[-1] == "invalid_cluster_count"
    assert diagnostics.realized_clusters.iloc[-1] == 4


def test_constant_asset_has_an_explicit_invalid_window_reason():
    returns = _returns().assign(D=0.0)
    scores, diagnostics = rolling_silhouette(returns, window=5, k=2, return_diagnostics=True)
    assert scores.isna().all()
    assert diagnostics.status.iloc[4:].eq("invalid_returns").all()
    assert diagnostics.reason.iloc[4:].str.contains("constant-return").all()
    assert diagnostics.realized_clusters.isna().all()


def test_missing_and_nonfinite_returns_only_invalidate_containing_windows():
    for bad in (np.nan, np.inf, -np.inf):
        returns = _returns()
        returns.iloc[6, 0] = bad
        scores, diagnostics = rolling_silhouette(returns, window=5, k=2, return_diagnostics=True)
        invalid = returns.index[6:11]
        assert scores.loc[invalid].isna().all()
        assert scores.iloc[4:6].notna().all() and scores.iloc[11:].notna().all()
        assert diagnostics.status.loc[invalid].eq("invalid_returns").all()
        assert diagnostics.reason.loc[invalid].str.contains("missing or nonfinite").all()
        assert diagnostics.realized_clusters.loc[invalid].isna().all()


def test_unexpected_hierarchy_errors_propagate():
    with patch("src.alarm_cluster.hier_labels", side_effect=ValueError("unexpected linkage problem")):
        with assert_raises_regex(ValueError, "unexpected linkage problem"):
            rolling_silhouette(_returns(), window=5, k=2)


def test_threshold_linear_interpolation_matches_hand_calculation():
    values = _scores([0.10, 0.20, 0.30, 0.40, 0.50])
    train_end = values.index[-1]
    assert_allclose(fit_cluster_threshold(values, train_end=train_end), 0.14, atol=1e-15)
    assert_allclose(fit_cluster_threshold(values, train_end=train_end, quantile=0.75), 0.40)
    values.index = (values.index + pd.Timedelta(hours=18)).tz_localize("Europe/Istanbul")
    assert_allclose(fit_cluster_threshold(values, train_end=train_end.date()), 0.14, atol=1e-15)


def test_threshold_is_training_only_and_excludes_nonfinite_training_scores():
    scores = _scores([0.10, np.nan, 0.20, np.inf, 0.30, -np.inf, 0.40, 0.50, -1.0, -1.0])
    cutoff = scores.index[7]
    changed = scores.copy()
    changed.iloc[8:] = 2.0  # Future scores are irrelevant even if invalid.
    actual = fit_cluster_threshold(scores, train_end=cutoff)
    assert_allclose(actual, 0.14)
    assert actual == fit_cluster_threshold(changed, train_end=cutoff)
    with assert_raises_regex(ValueError, "At least 5"):
        fit_cluster_threshold(scores, train_end=scores.index[6])


def test_alarm_is_strict_nullable_and_index_aligned():
    scores = _scores([0.10, 0.14, 0.20, np.nan])
    training = _scores([0.10, 0.20, 0.30, 0.40, 0.50])
    threshold = fit_cluster_threshold(training, train_end=training.index[-1])
    expected = pd.Series([True, False, False, pd.NA], index=scores.index,
                         dtype="boolean", name="cluster_alarm")
    pd.testing.assert_series_equal(cluster_alarm(scores, threshold=threshold), expected)


def test_nonfinite_scores_remain_unknown_in_alarm_and_change():
    scores = _scores([0.1, pd.NA, np.inf, -np.inf, 0.4])
    assert cluster_alarm(scores, threshold=0.2).iloc[1:4].isna().all()
    assert silhouette_change(scores, periods=1).isna().all()


def test_rolling_rejects_invalid_index_shape_and_arguments():
    returns = _returns()
    duplicate_day = pd.concat([returns.iloc[:1], returns.iloc[:1].shift(1, freq="h"), returns.iloc[1:]])
    for invalid in (returns.reset_index(drop=True), returns.iloc[::-1],
                    pd.concat([returns.iloc[:1], returns]), duplicate_day,
                    returns.rename(index={returns.index[0]: pd.NaT})):
        with assert_raises_regex(ValueError, "DatetimeIndex"):
            rolling_silhouette(invalid, window=5, k=2)
    for invalid in (returns.iloc[:, :2], returns.rename(columns={"A": "B"})):
        with assert_raises_regex(ValueError, "three uniquely named assets"):
            rolling_silhouette(invalid, window=5, k=2)
    for invalid in (True, 1, 2.5, len(returns) + 1):
        with assert_raises_regex(ValueError, "window"):
            rolling_silhouette(returns, window=invalid, k=2)
    for invalid in (True, 1, 2.5, 5):
        with assert_raises_regex(ValueError, "k must"):
            rolling_silhouette(returns, window=5, k=invalid)
    with assert_raises_regex(ValueError, "method"):
        rolling_silhouette(returns, window=5, k=2, method="invalid")


def test_score_functions_validate_parameters_and_score_bounds():
    scores = _scores([0.1, 0.2, 0.3, 0.4, 0.5])
    end = scores.index[-1]
    for invalid in (-0.1, 1.1, np.nan, True):
        with assert_raises_regex(ValueError, "quantile"):
            fit_cluster_threshold(scores, train_end=end, quantile=invalid)
    for invalid in (-1.1, 1.1, np.inf, np.nan, True):
        with assert_raises_regex(ValueError, "threshold"):
            cluster_alarm(scores, threshold=invalid)
    for invalid in (0, True, 1.5, -1):
        with assert_raises_regex(ValueError, "periods"):
            silhouette_change(scores, periods=invalid)
    bad = scores.copy()
    bad.iloc[-1] = -1.1
    with assert_raises_regex(ValueError, "scores must lie"):
        cluster_alarm(bad, threshold=0.1)
    with assert_raises_regex(ValueError, "scores must lie"):
        fit_cluster_threshold(bad, train_end=end)
    with assert_raises_regex(ValueError, "scores must lie"):
        silhouette_change(bad, periods=1)
    with assert_raises_regex(ValueError, "train_end"):
        fit_cluster_threshold(scores, train_end=pd.NaT)
    with assert_raises_regex(ValueError, "DatetimeIndex"):
        silhouette_change(scores.iloc[::-1], periods=1)


def test_silhouette_change_uses_observation_lags_and_preserves_missing_endpoints():
    scores = _scores([0.10, np.nan, 0.40, 0.20, 0.30, 0.10])
    actual = silhouette_change(scores, periods=2)
    pd.testing.assert_index_equal(actual.index, scores.index)
    assert_allclose(actual, [np.nan, np.nan, 0.30, np.nan, -0.10, -0.10], atol=1e-12)


def test_silhouette_change_is_causal():
    scores = _scores([0.10, 0.20, 0.30, 0.40, 0.50])
    changed = scores.copy()
    changed.iloc[3:] = -0.9
    before = silhouette_change(scores, periods=2).iloc[:3]
    after = silhouette_change(changed, periods=2).iloc[:3]
    pd.testing.assert_series_equal(before, after)


def test_alarm_works_with_training_cluster_selection_and_portfolio_weights():
    returns = _returns()
    k = choose_k(returns.iloc[:10])
    scores = rolling_silhouette(returns, window=5, k=k)
    threshold = fit_cluster_threshold(scores, train_end=returns.index[9])
    signal = cluster_alarm(scores, threshold=threshold)
    pd.testing.assert_index_equal(signal.index, returns.index)
    weights = cluster_risk_weights(returns.iloc[5:10], k)
    pd.testing.assert_index_equal(weights.index, returns.columns)
    assert_allclose(weights.sum(), 1.0)


def test_hysteresis_thresholds_use_only_finite_training_scores():
    scores = _scores([0.10, np.nan, 0.20, np.inf, 0.30, 0.40, -np.inf, 0.50, -1.0])
    cutoff = scores.index[7]
    thresholds = fit_cluster_thresholds(scores, train_end=cutoff)
    assert_allclose(thresholds, [0.14, 0.30])
    changed = scores.copy()
    changed.iloc[-1] = 2.0
    assert fit_cluster_thresholds(changed, train_end=cutoff) == thresholds
    assert_allclose(
        fit_cluster_thresholds(scores, train_end=cutoff, on_quantile=0.25, off_quantile=0.75),
        [0.20, 0.40],
    )


def test_hysteresis_calibration_rejects_invalid_quantiles():
    scores = _scores([0.10] * 5)
    cutoff = scores.index[-1]
    with assert_raises_regex(ValueError, "on_quantile"):
        fit_cluster_thresholds(scores, train_end=cutoff, on_quantile=0.80, off_quantile=0.50)
    with assert_raises_regex(ValueError, "quantile"):
        fit_cluster_thresholds(scores, train_end=cutoff, off_quantile=np.inf)


def test_hysteresis_hand_calculation_and_onsets():
    scores = _scores([0.25, 0.10, 0.09, 0.15, np.nan, 0.12, 0.20, 0.15, 0.08])
    actual = cluster_alarm(scores, on=0.10, off=0.20)
    expected = pd.Series([False, False, True, True, pd.NA, True, False, False, True],
                         index=scores.index, dtype="boolean", name="cluster_alarm")
    pd.testing.assert_series_equal(actual, expected)
    assert alarm_onsets(actual).tolist() == scores.index[[2, 8]].tolist()


def test_missing_and_nonfinite_scores_preserve_both_states():
    scores = _scores([np.nan, 0.15, 0.0, np.inf, 0.15, -np.inf, 0.21, np.nan, 0.15])
    actual = cluster_alarm(scores, on=0.10, off=0.20)
    expected = pd.Series([pd.NA, False, True, pd.NA, True, pd.NA, False, pd.NA, False],
                         index=scores.index, dtype="boolean", name="cluster_alarm")
    pd.testing.assert_series_equal(actual, expected)
    assert alarm_onsets(actual).tolist() == [scores.index[2]]
    assert alarm_onsets(actual.iloc[:1]).empty


def test_equal_thresholds_match_legacy_calls():
    scores = _scores([0.10, 0.14, np.nan, 0.13, 0.14, 0.20])
    actual = cluster_alarm(scores, on=0.14, off=0.14)
    pd.testing.assert_series_equal(actual, cluster_alarm(scores, threshold=0.14))
    assert actual.dropna().tolist() == [True, False, True, False, False]


def test_hysteresis_rejects_invalid_threshold_pairs_and_mixed_calls():
    scores = _scores([0.0])
    for on, off in ((0.3, 0.2), (-1.1, 0.2), (0.1, 1.1), (np.nan, 0.2),
                    (0.1, np.inf), (True, 1.0), (0.1, None)):
        with assert_raises_regex(ValueError, "thresholds"):
            cluster_alarm(scores, on=on, off=off)
    with assert_raises_regex(ValueError, "either threshold"):
        cluster_alarm(scores, on=0.1, off=0.2, threshold=0.2)


def test_future_score_perturbations_leave_historical_hysteresis_unchanged():
    scores = _scores([0.30, 0.08, np.nan, 0.15, 0.21, 0.05, 0.30])
    changed = scores.copy()
    changed.iloc[4:] = 0.15
    original = cluster_alarm(scores, on=0.10, off=0.20)
    actual = cluster_alarm(changed, on=0.10, off=0.20)
    pd.testing.assert_series_equal(actual.iloc[:4], original.iloc[:4])
    pd.testing.assert_series_equal(alarm_onsets(actual.iloc[:4]), alarm_onsets(original.iloc[:4]))


def test_reflected_pca_signal_matches_clustering_interface_and_onsets():
    scores = _scores([0.08, 0.15, np.nan, 0.10, 0.20, 0.11, 0.03, 0.25])
    on, off = 0.10, 0.20
    cluster = cluster_alarm(scores, on=on, off=off)
    pca = pca_alarm(1 - scores, on=1 - on, off=1 - off)
    pd.testing.assert_series_equal(cluster, pca.rename("cluster_alarm"))
    pd.testing.assert_series_equal(alarm_onsets(cluster), pca_alarm_onsets(pca))
