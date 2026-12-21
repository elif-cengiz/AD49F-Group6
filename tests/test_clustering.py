"""Clustering tests (Member B)."""
from unittest.mock import patch

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_raises_regex

from helpers import data, train_test
from src.clustering import (
    choose_k,
    cluster_risk_weights,
    cluster_weights_from_labels,
    corr_distance,
    hier_labels,
    silhouette_scores,
)
from src.config import TRAIN_END


def test_distance_matrix_is_valid():
    train, _ = train_test()
    d = corr_distance(train)
    assert np.allclose(d, d.T) and np.allclose(np.diag(d), 0)
    assert (d >= 0).all() and (d <= 1).all()


def test_k_selection_uses_only_training_data():
    rets, _, _ = data()
    corrupted = rets.copy()
    corrupted.loc[corrupted.index > pd.Timestamp(TRAIN_END)] = 0.0
    assert choose_k(rets.loc[:TRAIN_END]) == choose_k(corrupted.loc[:TRAIN_END])


def test_labels_cover_all_stocks_with_k_clusters():
    train, _ = train_test()
    k = choose_k(train)
    labels, _, _ = hier_labels(train, k)
    assert len(labels) == train.shape[1] and len(set(labels)) == k


def test_identical_stocks_cluster_together():
    """Two stocks with the same return series must always land in the same cluster."""
    train, _ = train_test()
    t = train.copy()
    t["COPY"] = t.iloc[:, 0] + 1e-9
    labels, _, _ = hier_labels(t, 3)
    assert labels[0] == labels[-1]


def _return_patterns():
    return np.array([1., 1., -1., -1.]), np.array([1., -1., 1., -1.])


def _hand_calculated_window():
    x, y = _return_patterns()
    unit_sample_vol = np.sqrt(3 / 4)
    return pd.DataFrame({
        "A": 0.10 * unit_sample_vol * x,
        "B": 0.20 * unit_sample_vol * x,
        "C": 0.15 * unit_sample_vol * y,
        "D": 0.15 * unit_sample_vol * y,
    })


def test_known_pearson_distances():
    x, y = _return_patterns()
    window = pd.DataFrame({"A": x, "B": 2 * x, "C": -x, "D": y})
    orthogonal = np.sqrt(0.5)
    expected = [
        [0, 0, 1, orthogonal],
        [0, 0, 1, orthogonal],
        [1, 1, 0, orthogonal],
        [orthogonal, orthogonal, orthogonal, 0],
    ]
    distances = corr_distance(window)
    assert_allclose(distances, expected, atol=1e-8)
    assert np.array_equal(distances, distances.T)
    assert np.array_equal(distances.diagonal(), np.zeros(4))


def test_rejects_invalid_return_windows():
    window = _hand_calculated_window()
    for insufficient in (window.iloc[:0], window.iloc[:1], window.iloc[:, :0], window[["A"]]):
        with assert_raises_regex(ValueError, "at least two observations"):
            corr_distance(insufficient)
    with assert_raises_regex(ValueError, "pandas DataFrame"):
        corr_distance(window.to_numpy())
    with assert_raises_regex(ValueError, "tickers must be unique"):
        corr_distance(window.rename(columns={"B": "A"}))
    with assert_raises_regex(ValueError, "real numeric"):
        corr_distance(window.assign(A="bad"))
    for bad_value in (np.nan, np.inf, -np.inf):
        invalid = window.copy()
        invalid.loc[0, "A"] = bad_value
        with assert_raises_regex(ValueError, "missing or nonfinite"):
            corr_distance(invalid)
        with assert_raises_regex(ValueError, "missing or nonfinite"):
            cluster_weights_from_labels(invalid, [1, 1, 2, 2])


def test_rejects_constant_assets_and_undefined_correlations():
    window = _hand_calculated_window()
    with assert_raises_regex(ValueError, "constant-return"):
        corr_distance(window.assign(A=0.1))
    undefined = window.corr()
    undefined.iloc[0, 1] = np.nan
    with patch.object(pd.DataFrame, "corr", return_value=undefined):
        with assert_raises_regex(ValueError, "undefined values"):
            corr_distance(window)


def test_linkage_rejects_invalid_distance_matrices():
    window = _hand_calculated_window()
    for distances, message in (
        (np.array([[0., 0.5], [0.6, 0.]]), "symmetric"),
        (np.array([[1., 0.5], [0.5, 0.]]), "diagonal"),
    ):
        with patch("src.clustering.corr_distance", return_value=distances):
            with assert_raises_regex(ValueError, message):
                hier_labels(window[["A", "C"]], 2)


def test_hierarchy_rejects_invalid_k():
    window = _hand_calculated_window()
    for k in (0, -1, 5, 2.5, True, "2"):
        with assert_raises_regex(ValueError, "k must be an integer"):
            hier_labels(window, k)


def test_silhouette_scores_exclude_one_group_and_all_singletons():
    x, y = _return_patterns()
    window = pd.DataFrame({"A": x, "B": x + 0.25 * y, "C": y, "D": -x - y})
    # Exercise all three outcomes even on SciPy versions with different near-leaf cuts.
    cuts = [np.array(labels) for labels in ([1, 1, 2, 2], [1, 1, 1, 1], [1, 2, 3, 4])]
    with patch("src.clustering.fcluster", side_effect=cuts):
        scores = silhouette_scores(window)
    assert set(scores) == {2}
    assert all(np.isfinite(score) and -1 <= score <= 1 for score in scores.values())
    scores = silhouette_scores(window)
    assert 2 in scores
    assert choose_k(window) == max(scores, key=scores.get)

    identical = pd.DataFrame({"A": x, "B": x, "C": x, "D": x})
    assert len(set(hier_labels(identical, 3)[0])) == 1
    assert silhouette_scores(identical) == {}
    with assert_raises_regex(ValueError, "No valid training silhouette"):
        choose_k(identical)


def test_tied_merges_are_scored_and_weighted_by_realized_groups():
    x, y = _return_patterns()
    window = pd.DataFrame({"A": x, "B": x, "C": y, "D": y})
    labels, _, _ = hier_labels(window, 3)
    assert len(set(labels)) == 2
    scores = silhouette_scores(window)
    assert_allclose([scores[2], scores[3]], [1., 1.])
    weights = cluster_risk_weights(window, 3)
    assert_allclose([weights.iloc[:2].sum(), weights.iloc[2:].sum()], [0.5, 0.5])


def test_hand_calculated_inverse_volatility_weights():
    window = _hand_calculated_window()
    assert_allclose(window.std(ddof=1), [0.10, 0.20, 0.15, 0.15])
    labels = pd.Series({"D": "second", "B": "first", "C": "second", "A": "first"})
    weights = cluster_weights_from_labels(window, labels)
    assert weights.index.equals(window.columns)
    assert_allclose(weights, [1 / 3, 1 / 6, 1 / 4, 1 / 4])
    assert_allclose(weights["A"] / weights["B"], 2)
    assert_allclose(weights.sum(), 1)
    assert np.isfinite(weights).all() and (weights >= 0).all()
    assert_allclose(cluster_risk_weights(window, 2), weights)


def test_unequal_cluster_sizes_and_singleton_clusters():
    window = _hand_calculated_window()
    weights = cluster_weights_from_labels(window, [1, 1, 1, 2])
    assert_allclose(weights[["A", "B", "C"]].sum(), 0.5)
    assert_allclose(weights["D"], 0.5)
    assert_allclose(cluster_weights_from_labels(window[["D"]], [1]), [1.0])


def test_rejects_invalid_cluster_labels():
    window = _hand_calculated_window()
    for labels in (
        pd.Series([1, 1, 2, 2], index=["A", "B", "B", "D"]),
        pd.Series([1, 1, 2, 2], index=["A", "B", "C", "X"]),
    ):
        with assert_raises_regex(ValueError, "Label tickers"):
            cluster_weights_from_labels(window, labels)
    for labels in ([1, 1, 2], [[1], [1], [2], [2]]):
        with assert_raises_regex(ValueError, "one cluster label per ticker"):
            cluster_weights_from_labels(window, labels)
    for invalid in (None, np.nan, np.inf, ""):
        with assert_raises_regex(ValueError, "Cluster labels"):
            cluster_weights_from_labels(window, [1, 1, 2, invalid])


def test_rejects_invalid_volatility():
    window = _hand_calculated_window()
    with assert_raises_regex(ValueError, "Sample volatility"):
        cluster_weights_from_labels(window.iloc[:3].assign(A=0.1), [1, 1, 2, 2])
    with assert_raises_regex(ValueError, "Sample volatility"):
        cluster_weights_from_labels(window.assign(A=[1e200, -1e200, 1e200, -1e200]), [1, 1, 2, 2])


def test_historical_weight_estimation_is_independent_of_future_returns():
    history = _hand_calculated_window()
    future = pd.DataFrame(10.0, index=[4, 5], columns=history.columns)
    combined = pd.concat([history, future])
    changed = combined.copy()
    changed.loc[4:, ["A", "B"]] = np.nan
    cutoff = 4
    before = combined.loc[combined.index < cutoff]
    after = changed.loc[changed.index < cutoff]
    assert choose_k(before) == choose_k(after)
    pd.testing.assert_series_equal(cluster_risk_weights(before, 2), cluster_risk_weights(after, 2))


def test_risk_weights_follow_the_existing_hierarchy_interface():
    window = _hand_calculated_window()
    labels, linkage, distances = hier_labels(window, np.int64(2), method="complete")
    assert labels.shape == (4,) and linkage.shape == (3, 4)
    assert_allclose(distances, corr_distance(window))
    pd.testing.assert_series_equal(
        cluster_risk_weights(window, 2, method="complete"),
        cluster_weights_from_labels(window, labels),
    )
