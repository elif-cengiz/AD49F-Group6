"""Early-warning race: which alarm saw BIST stress first? (strategy_spec.md, section 10)

All day counts are trading days, counted as positions in the XU100 index.
This module only evaluates alarms after the fact; it is not used for trading.
"""

import numpy as np
import pandas as pd

STRESS_DROP = 0.15   # XU100 more than 15% below its close 20 trading days earlier
STRESS_WINDOW = 20
MERGE_GAP = 20       # crises closer than this are one crisis (their windows overlap)
LEAD_WINDOW = 60     # an alarm must start at most 60 days before the fall starts


def _check_series(series: pd.Series, name: str) -> None:
    if not isinstance(series, pd.Series):
        raise ValueError(f"{name} must be a pandas Series")
    index = series.index
    if (not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.is_unique or not index.is_monotonic_increasing):
        raise ValueError(f"{name} needs a DatetimeIndex with unique, chronological dates")


def price_level(log_returns: pd.Series) -> pd.Series:
    """XU100 level (start = 1) from daily log returns; one return per index date."""
    _check_series(log_returns, "log_returns")
    if log_returns.isna().any():
        raise ValueError("log_returns must not contain missing values")
    return np.exp(log_returns.cumsum()).rename("level")


def stress_days(level: pd.Series, *, drop: float = STRESS_DROP, window: int = STRESS_WINDOW) -> pd.Series:
    """True where the level is more than `drop` below its value `window` days earlier."""
    _check_series(level, "level")
    if not 0 < drop < 1 or window < 1:
        raise ValueError("Use 0 < drop < 1 and window >= 1")
    change = level / level.shift(window) - 1
    # A tiny tolerance keeps a fall of exactly `drop` (e.g. 85/100 - 1) from counting through rounding.
    return (change < -drop - 1e-12).fillna(False).astype(bool).rename("stress")


def find_crises(level: pd.Series, stress: pd.Series, *, merge_gap: int = MERGE_GAP,
                window: int = STRESS_WINDOW) -> pd.DataFrame:
    """One row per crisis with its first and last stress day and the start of the fall.

    Runs of stress days are merged when the next run starts fewer than `merge_gap`
    days after the previous run ends. The start of the fall is the date of the
    highest level in the `window` days before the first stress day (the latest such
    date if the highest level is reached more than once).
    """
    _check_series(level, "level")
    _check_series(stress, "stress")
    if not level.index.equals(stress.index):
        raise ValueError("level and stress must share the same index")
    positions = np.flatnonzero(stress.to_numpy(dtype=bool))
    runs = []
    for pos in positions:
        if runs and pos - runs[-1][1] < merge_gap:
            runs[-1][1] = pos
        else:
            runs.append([pos, pos])
    dates = level.index
    rows = []
    for first, last in runs:
        lo = max(first - window, 0)
        before = level.to_numpy()[lo:first]
        fall = lo + int(np.flatnonzero(before == before.max())[-1])
        rows.append({
            "fall_start": dates[fall], "first_stress": dates[first], "last_stress": dates[last],
            "fall_pos": fall, "first_pos": first, "last_pos": last,
            "stress_days": int(stress.iloc[first:last + 1].sum()),
        })
    columns = ["fall_start", "first_stress", "last_stress", "fall_pos", "first_pos", "last_pos", "stress_days"]
    return pd.DataFrame(rows, columns=columns)


def _onset_positions(onsets, index: pd.DatetimeIndex) -> np.ndarray:
    pos = index.get_indexer(pd.DatetimeIndex(onsets))
    if (pos < 0).any():
        raise ValueError("Every alarm start must be a date of the XU100 index")
    return np.sort(pos)


def score_crises(onsets, crises: pd.DataFrame, index: pd.DatetimeIndex,
                 *, lead_window: int = LEAD_WINDOW) -> pd.DataFrame:
    """For each crisis: 'early' (with lead days), 'late' (with days after the fall) or 'missed'."""
    pos = _onset_positions(onsets, index)
    out = []
    for crisis in crises.itertuples():
        early = pos[(pos >= crisis.fall_pos - lead_window) & (pos <= crisis.fall_pos)]
        late = pos[(pos > crisis.fall_pos) & (pos <= crisis.first_pos)]
        if len(early):
            out.append(("early", int(crisis.fall_pos - early[0]), index[early[0]]))
        elif len(late):
            out.append(("late", -int(late[0] - crisis.fall_pos), index[late[0]]))
        else:
            out.append(("missed", np.nan, pd.NaT))
    return pd.DataFrame(out, columns=["result", "lead_days", "alarm_start"], index=crises.index)


def score_onsets(onsets, stress: pd.Series, *, lead_window: int = LEAD_WINDOW) -> pd.DataFrame:
    """For each alarm start: 'followed' by a stress day within lead_window days
    (the start day included), 'false' if not, or 'undetermined' if the data end first."""
    _check_series(stress, "stress")
    pos = _onset_positions(onsets, stress.index)
    flags = stress.to_numpy(dtype=bool)
    last = len(flags) - 1
    labels = []
    for p in pos:
        if flags[p:p + lead_window + 1].any():
            labels.append("followed")
        elif p + lead_window > last:
            labels.append("undetermined")
        else:
            labels.append("false")
    return pd.DataFrame({"onset": stress.index[pos], "result": labels})


def race(alarms: dict, bench_log_returns: pd.Series, *, start, end) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Compare alarms on crises whose first stress day lies in [start, end].

    `alarms` maps a name to an alarm-onset list (e.g. from alarm_onsets). Returns
    (crisis table, summary table). Onsets are scored if they start in [start, end].
    """
    level = price_level(bench_log_returns)
    stress = stress_days(level)
    crises = find_crises(level, stress)
    lo, hi = pd.Timestamp(start), pd.Timestamp(end)
    in_period = (crises["first_stress"] >= lo) & (crises["first_stress"] <= hi)
    crises = crises.loc[in_period].reset_index(drop=True)
    table = crises[["fall_start", "first_stress", "last_stress", "stress_days"]].copy()
    summary = {}
    for name, onsets in alarms.items():
        scored = score_crises(onsets, crises, level.index)
        table[name] = [
            "missed" if r.result == "missed"
            else f"early, {int(r.lead_days)} d" if r.result == "early"
            else f"late, {int(-r.lead_days)} d after fall start"
            for r in scored.itertuples()
        ]
        onset_dates = pd.DatetimeIndex(onsets)
        own = [d for d in onset_dates if lo <= d <= hi]
        labels = score_onsets(own, stress)["result"] if own else pd.Series(dtype=object)
        early = scored.loc[scored["result"] == "early", "lead_days"]
        summary[name] = {
            "crises": len(crises),
            "early": int((scored["result"] == "early").sum()),
            "late": int((scored["result"] == "late").sum()),
            "missed": int((scored["result"] == "missed").sum()),
            "mean_lead_days": float(early.mean()) if len(early) else np.nan,
            "alarm_starts": len(own),
            "false_alarms": int((labels == "false").sum()),
            "undetermined": int((labels == "undetermined").sum()),
        }
    return table, pd.DataFrame(summary).T
