"""Deterministic checks for the close-dated PCA (absorption ratio) alarm."""

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_raises_regex

from src.alarm_pca import alarm_onsets, fit_pca_thresholds, pca_alarm, rolling_absorption_ratio


def _returns(n=60, assets=6, seed=0):
    rng = np.random.default_rng(seed)
    return pd.DataFrame(
        rng.normal(0, 0.01, size=(n, assets)),
        columns=[f"S{i}" for i in range(assets)],
        index=pd.bdate_range("2020-10-01", periods=n, name="Date"),
    )


def _scores(values, start="2020-12-21"):
    return pd.Series(values, index=pd.bdate_range(start, periods=len(values), name="Date"), dtype=float)


def test_ratio_matches_hand_computation_and_warmup():
    r = _returns()
    ar = rolling_absorption_ratio(r, window=20, n_components=2)
    pd.testing.assert_index_equal(ar.index, r.index)
    assert ar.iloc[:19].isna().all() and ar.iloc[19:].notna().all()
    eig = np.sort(np.linalg.eigvalsh(np.cov(r.iloc[30:50].to_numpy(), rowvar=False)))[::-1]
    assert_allclose(ar.iloc[49], eig[:2].sum() / eig.sum())


def test_one_factor_market_absorbs_more_than_noise():
    r = _returns(n=200, assets=10, seed=1)
    common = np.random.default_rng(2).normal(0, 0.03, size=(200, 1))
    herd = r + common
    noise_ar = rolling_absorption_ratio(r, window=120, n_components=2).dropna()
    herd_ar = rolling_absorption_ratio(herd, window=120, n_components=2).dropna()
    assert herd_ar.min() > 0.8
    assert noise_ar.max() < 0.5
    assert ((noise_ar >= 0.2) & (noise_ar <= 1)).all()     # never below k/N


def test_ratio_is_causal():
    r = _returns()
    before = rolling_absorption_ratio(r, window=20, n_components=2)
    changed = r.copy()
    changed.iloc[40:] *= 5
    after = rolling_absorption_ratio(changed, window=20, n_components=2)
    pd.testing.assert_series_equal(before.iloc[:40], after.iloc[:40])


def test_missing_return_gives_nan_only_where_it_is_in_the_window():
    r = _returns()
    r.iloc[30, 2] = np.nan
    ar = rolling_absorption_ratio(r, window=10, n_components=2)
    assert ar.iloc[30:40].isna().all()
    assert ar.iloc[29] == ar.iloc[29] and ar.iloc[40] == ar.iloc[40]


def test_thresholds_use_training_dates_only():
    train_values = list(np.linspace(0.5, 0.9, 11))
    scores = _scores(train_values + [0.99, 0.99, 0.99], start="2020-12-15")
    train_end = scores.index[10]
    on, off = fit_pca_thresholds(scores, train_end=train_end)
    assert_allclose([on, off], [0.86, 0.70])
    shifted = scores.copy()
    shifted.iloc[11:] = 0.1
    assert fit_pca_thresholds(shifted, train_end=train_end) == (on, off)


def test_hysteresis_switches_on_above_and_off_at_or_below():
    scores = _scores([0.60, 0.81, 0.75, 0.72, 0.70, 0.75, 0.80, 0.80001])
    alarm = pca_alarm(scores, on=0.80, off=0.70)
    assert alarm.dtype == "boolean"
    assert alarm.tolist() == [False, True, True, True, False, False, False, True]


def test_missing_score_gives_na_and_keeps_state():
    scores = _scores([0.9, np.nan, 0.75, np.nan, 0.6])
    alarm = pca_alarm(scores, on=0.8, off=0.7)
    assert alarm.iloc[0] is True or alarm.iloc[0] == True  # noqa: E712
    assert pd.isna(alarm.iloc[1]) and pd.isna(alarm.iloc[3])
    assert bool(alarm.iloc[2]) is True and bool(alarm.iloc[4]) is False


def test_onsets_count_each_start_once():
    scores = _scores([0.6, 0.9, 0.9, 0.6, 0.9, np.nan, 0.9, 0.6])
    alarm = pca_alarm(scores, on=0.8, off=0.7)
    onsets = alarm_onsets(alarm)
    assert list(onsets) == [scores.index[1], scores.index[4]]


def test_invalid_inputs_are_rejected():
    r = _returns()
    assert_raises_regex(ValueError, "window", rolling_absorption_ratio, r, window=1)
    assert_raises_regex(ValueError, "n_components", rolling_absorption_ratio, r, window=10, n_components=6)
    assert_raises_regex(ValueError, "off_quantile", fit_pca_thresholds, _scores([0.5] * 6),
                        train_end="2021-12-31", on_quantile=0.4, off_quantile=0.5)
    assert_raises_regex(ValueError, "Thresholds", pca_alarm, _scores([0.5]), on=0.6, off=0.7)
    assert_raises_regex(ValueError, r"\[0, 1\]", pca_alarm, _scores([1.5]), on=0.8, off=0.7)
