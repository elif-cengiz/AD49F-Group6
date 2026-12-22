"""Final six-portfolio backtest tests (Member C). Synthetic data, see helpers.py."""
import numpy as np
import pandas as pd

from helpers import data, train_test
from src.backtest import (CB_OR, CB_PCA, CBN, EW, PORTFOLIOS, XU, alarm_state, alarm_targets,
                          first_days_of_months, monthly_cluster_targets, run_final, simulate)
from src.clustering import choose_k, cluster_risk_weights
from src.config import LOOKBACK, TRAIN_END
from src.risk import ALARM_EXPOSURE

DAYS = pd.bdate_range("2021-01-04", periods=6)


def _k():
    return choose_k(train_test()[0])


def _alarms(rets, on_days=()):
    """Hand-made alarms: on exactly on the given days (all three alarms the same)."""
    a = pd.Series(False, index=rets.index, dtype="boolean")
    a.loc[list(on_days)] = True
    return {"pca": a, "cluster": a, "combined": a}


def test_first_purchase_pays_the_cost_once():
    simple = pd.DataFrame({"A": [0.5, 0.0, 0.0, 0.0, 0.0, 0.0]}, index=DAYS)
    r, turn, cost, _ = simulate(simple, {DAYS[0]: pd.Series({"A": 1.0})}, 0.002)
    assert abs(r.iloc[0] - (1 / 1.002 - 1)) < 1e-12         # the day-0 return of A is not earned: bought at its close
    assert (r.iloc[1:] == 0).all() and turn.iloc[1:].eq(0).all()


def test_cash_earns_nothing_and_holdings_drift():
    simple = pd.DataFrame({"A": [0.0, 0.10, 0.10, 0.0, 0.0, 0.0]}, index=DAYS)
    r, _, _, w = simulate(simple, {DAYS[0]: pd.Series({"A": 0.5})}, 0.0)
    assert abs(r.iloc[1] - 0.05) < 1e-12
    assert abs(w["A"].iloc[2] - 0.605 / 1.105) < 1e-12        # no trade: the stock weight drifts up


def test_buy_and_hold_without_costs_follows_the_index():
    simple = pd.DataFrame({"A": [0.01, 0.02, -0.03, 0.04, 0.0, 0.01]}, index=DAYS)
    r, _, _, _ = simulate(simple, {DAYS[0]: pd.Series({"A": 1.0})}, 0.0)
    assert r.iloc[0] == 0 and np.allclose(r.iloc[1:], simple["A"].iloc[1:])


def test_alarm_state_keeps_last_value_and_starts_off():
    a = pd.Series([pd.NA, True, pd.NA, False, pd.NA, pd.NA], index=DAYS, dtype="boolean")
    assert alarm_state(a).tolist() == [False, True, True, False, False, False]
    combined = a | pd.Series([pd.NA, pd.NA, False, pd.NA, True, pd.NA], index=DAYS, dtype="boolean")
    # day 3: False OR NA = NA, so the combined alarm keeps its last valid state (on)
    assert alarm_state(combined).tolist() == [False, True, True, True, True, True]


def test_alarm_trades_one_day_after_the_signal_and_counts_two_days_later():
    """Alarm on at the close of t: trade at the close of t+1, 50% stocks from the return of t+2 on."""
    state = pd.Series(False, index=DAYS)
    state.iloc[2:] = True
    month = {DAYS[0]: pd.Series({"A": 1.0})}
    targets = alarm_targets(month, state, DAYS[1:])
    assert list(targets) == [DAYS[1], DAYS[3]]                 # start, then the day after the signal day
    assert targets[DAYS[3]]["A"] == ALARM_EXPOSURE
    simple = pd.DataFrame({"A": [0.0, 0.0, 0.0, 0.10, 0.10, 0.0]}, index=DAYS).iloc[1:]
    r, _, _, _ = simulate(simple, targets, 0.0)
    assert abs(r.loc[DAYS[3]] - 0.10) < 1e-12                  # day t+1 still fully invested
    assert abs(r.loc[DAYS[4]] - 0.05) < 1e-12                  # day t+2 at 50%


def test_alarm_off_restores_this_months_cluster_weights():
    state = pd.Series([False, True, True, False, False, False], index=DAYS)
    month = {DAYS[0]: pd.Series({"A": 0.3, "B": 0.7})}
    targets = alarm_targets(month, state, DAYS[1:], sleeve="GOLD")
    assert np.allclose(targets[DAYS[2]][["A", "B", "GOLD"]], [0.15, 0.35, 0.5])
    assert np.allclose(targets[DAYS[4]][["A", "B", "GOLD"]], [0.3, 0.7, 0.0])


def test_monthly_targets_use_only_the_past():
    rets, _, _ = data()
    days = rets.index[rets.index > pd.Timestamp(TRAIN_END)]
    f = first_days_of_months(days)[3]
    got = monthly_cluster_targets(rets, pd.DatetimeIndex([f]), _k())[f]
    expected = cluster_risk_weights(rets.loc[rets.index < f].tail(LOOKBACK), _k())
    assert np.allclose(got, expected)


def test_six_portfolios_cover_the_test_period():
    rets, bench, _ = data()
    res = run_final(rets, bench, _k(), _alarms(rets))
    r = res["returns"]
    assert list(r.columns) == PORTFOLIOS and not r.isna().any().any()
    assert r.index[0] > pd.Timestamp(TRAIN_END) and r.index[-1] == rets.index[-1]
    assert res["costs"].iloc[0].gt(0).all()                    # every portfolio pays its first purchase
    assert np.allclose(res["stock_share"][CBN].iloc[1:], 1.0) and np.allclose(res["stock_share"][XU].iloc[0:], 1.0)
    assert np.allclose(r[CB_PCA], r[CBN])                      # an alarm that never fires changes nothing


def test_alarm_portfolio_halves_stocks_while_the_alarm_is_on():
    rets, bench, _ = data()
    days = rets.index[rets.index > pd.Timestamp(TRAIN_END)]
    on = days[100:150]
    res = run_final(rets, bench, _k(), _alarms(rets, on))
    share = res["stock_share"][CB_OR]
    assert np.allclose(share.loc[days[101]:days[150]], ALARM_EXPOSURE, atol=0.03)   # drift moves it a little
    assert np.isclose(share.loc[days[101]], ALARM_EXPOSURE, atol=1e-12, rtol=0)
    assert np.isclose(share.loc[days[151]], 1.0, atol=1e-12, rtol=0)
    assert abs(share.loc[days[99]] - 1.0) < 1e-12


def test_no_lookahead_in_the_final_backtest():
    """Changing returns after a date must not change any portfolio before that date."""
    rets, bench, _ = data()
    k = _k()
    alarms = _alarms(rets, rets.index[rets.index > pd.Timestamp(TRAIN_END)][200:260])
    base = run_final(rets, bench, k, alarms)["returns"]
    cut = base.index[len(base) // 2]
    future, fb = rets.copy(), bench.copy()
    rng = np.random.default_rng(3)
    future.loc[future.index >= cut] = rng.normal(0, 0.03, future.loc[future.index >= cut].shape)
    fb.loc[fb.index >= cut] = rng.normal(0, 0.03, (fb.index >= cut).sum())
    alt = run_final(future, fb, k, alarms)["returns"]
    before = base.index < cut
    assert np.allclose(base.loc[before].values, alt.loc[before].values)


def test_equal_weight_is_reset_monthly():
    rets, bench, _ = data()
    res = run_final(rets, bench, _k(), _alarms(rets))
    w = res["weights"][EW]
    months = first_days_of_months(res["returns"].index)
    assert np.allclose(w.loc[months, rets.columns].values, 1 / rets.shape[1])


def test_capped_targets_respect_the_cap_and_late_gold_shifts_by_one_day():
    rets, bench, _ = data()
    days = rets.index[rets.index > pd.Timestamp(TRAIN_END)]
    res = run_final(rets, bench, _k(), _alarms(rets), cap=0.2)
    assert res["month_targets"].max().max() <= 0.2 + 1e-12
    gold = pd.Series(np.log1p(np.linspace(-0.01, 0.01, len(rets))), index=rets.index)
    on = days[10:30]
    late = run_final(rets, bench, _k(), _alarms(rets, on), gold=gold, gold_one_day_late=True)
    normal = run_final(rets, bench, _k(), _alarms(rets, on), gold=gold)
    assert not np.allclose(late["returns"][CB_OR], normal["returns"][CB_OR])
    assert np.allclose(late["returns"][CBN], normal["returns"][CBN])        # no alarm, no gold
