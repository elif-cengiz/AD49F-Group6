"""Deterministic checks for the early-warning race (strategy_spec.md, section 10)."""

import numpy as np
import pandas as pd
from numpy.testing import assert_allclose, assert_raises_regex

from src.race import find_crises, price_level, race, score_crises, score_onsets, stress_days

DATES = pd.bdate_range("2021-01-04", periods=300, name="Date")


def _level(falls):
    """Flat level at 100 with straight 20-day falls of 20% ending at the given positions;
    the level recovers to 100 the next day."""
    values = np.full(len(DATES), 100.0)
    for end in falls:
        values[end - 20:end + 1] = np.linspace(100, 80, 21)
    return pd.Series(values, index=DATES)


def test_price_level_rebuilds_the_index_and_rejects_gaps():
    r = pd.Series([0.1, -0.2, 0.05], index=DATES[:3])
    assert_allclose(price_level(r), np.exp(np.cumsum([0.1, -0.2, 0.05])))
    r.iloc[1] = np.nan
    assert_raises_regex(ValueError, "missing", price_level, r)


def test_stress_needs_more_than_fifteen_percent_in_twenty_days():
    values = np.full(30, 100.0)
    values[20] = 85.0           # exactly -15%: not stress
    values[25] = 84.9           # more than -15%: stress
    stress = stress_days(pd.Series(values, index=DATES[:30]))
    assert not stress.iloc[20] and stress.iloc[25]
    assert stress.sum() == 1 and stress.dtype == bool


def test_crisis_fall_start_is_the_highest_close_of_the_previous_twenty_days():
    level = _level([100])
    crises = find_crises(level, stress_days(level))
    assert len(crises) == 1
    c = crises.iloc[0]
    assert c.fall_pos == 80                 # the last close at 100 before the fall
    assert c.first_pos == 96                # first day more than 15% down (84 vs 100)
    assert c.stress_days == c.last_pos - c.first_pos + 1


def test_close_runs_merge_and_distant_runs_stay_apart():
    stress = pd.Series(False, index=DATES)
    stress.iloc[[100, 101, 110, 111, 160]] = True     # gap of 9 days, then 49 days
    crises = find_crises(_level([]), stress)
    assert list(crises["first_pos"]) == [100, 160]
    assert list(crises["last_pos"]) == [111, 160]


def test_early_late_and_missed_with_the_sixty_day_edge():
    crises = pd.DataFrame({"fall_pos": [100, 200, 280], "first_pos": [119, 219, 299]})
    onsets = [DATES[40], DATES[205]]                  # exactly 60 days early; 5 days after the fall start
    scored = score_crises(onsets, crises, DATES)
    assert list(scored["result"]) == ["early", "late", "missed"]
    assert scored["lead_days"].iloc[0] == 60
    assert scored["lead_days"].iloc[1] == -5
    assert score_crises([DATES[39]], crises.iloc[:1], DATES)["result"].iloc[0] == "missed"


def test_onsets_are_followed_false_or_undetermined():
    stress = pd.Series(False, index=DATES)
    stress.iloc[100] = True
    onsets = [DATES[40], DATES[39], DATES[100], DATES[250]]
    labels = score_onsets(onsets, stress)["result"].tolist()
    assert labels == ["false", "followed", "followed", "undetermined"]


def test_race_filters_by_period_and_counts():
    level = _level([100, 200])
    log_returns = np.log(level).diff().fillna(0.0)
    alarms = {
        "pca": [DATES[70], DATES[230]],          # 10 days before fall 1; false alarm
        "cluster": [DATES[165], DATES[290]],     # 15 days before fall 2; undetermined
    }
    table, summary = race(alarms, log_returns, start=DATES[0], end=DATES[-1])
    assert len(table) == 2
    assert table["pca"].tolist() == ["early, 10 d", "missed"]
    assert table["cluster"].tolist() == ["missed", "early, 15 d"]
    assert summary.loc["pca", "early"] == 1 and summary.loc["pca", "missed"] == 1
    assert summary.loc["pca", "false_alarms"] == 1
    assert summary.loc["cluster", "undetermined"] == 1
    only_second, _ = race(alarms, log_returns, start=DATES[150], end=DATES[-1])
    assert len(only_second) == 1


def test_inputs_are_validated():
    assert_raises_regex(ValueError, "same index", find_crises, _level([]), pd.Series(False, index=DATES[:10]))
    assert_raises_regex(ValueError, "XU100 index", score_onsets, [pd.Timestamp("1999-01-01")],
                        pd.Series(False, index=DATES))
    assert_raises_regex(ValueError, "drop", stress_days, _level([]), drop=1.5)
