"""Causal, close-dated clustering signals for research on market stress."""

from datetime import date
from numbers import Integral, Real

import numpy as np
import pandas as pd
from sklearn.metrics import silhouette_score

from src.clustering import UndefinedCorrelationError, hier_labels


_LINKAGE_METHODS = {"single", "complete", "average", "weighted", "centroid", "median", "ward"}
_MIN_TRAINING_SCORES = 5


def _check_dates(index: pd.Index) -> None:
    if (not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.normalize().is_unique or not index.is_monotonic_increasing):
        raise ValueError("Use a DatetimeIndex with unique, chronological dates and no NaT")


def _is_integer(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def rolling_silhouette(
    returns: pd.DataFrame,
    *,
    window: int,
    k: int,
    method: str = "average",
    return_diagnostics: bool = False,
) -> pd.Series | tuple[pd.Series, pd.DataFrame]:
    """Score trailing windows of daily returns, including the observation at each close.

    Supply real numeric returns for at least three distinct tickers, with a
    unique, increasing DatetimeIndex. Window is an integer from 2 through the
    number of observations, and k is fixed from 2 through the number of assets.
    The float Series preserves the index and has NaN during warm-up and when
    a window's observations or realized cluster count make the score undefined.

    With return_diagnostics=True, also return an aligned DataFrame with nullable
    realized_clusters, status, and reason. Status is warmup, valid,
    invalid_returns, invalid_cluster_count, or invalid_score.
    """
    if not isinstance(returns, pd.DataFrame):
        raise ValueError("Returns must be a pandas DataFrame")
    _check_dates(returns.index)
    n_observations, n_assets = returns.shape
    if n_assets < 3 or not returns.columns.is_unique:
        raise ValueError("Rolling silhouette requires at least three uniquely named assets")
    if not _is_integer(window) or not 2 <= window <= n_observations:
        raise ValueError("window must be an integer between 2 and the number of observations")
    if not _is_integer(k) or not 2 <= k <= n_assets:
        raise ValueError("k must be an integer between 2 and the number of assets")
    if not isinstance(method, str) or method not in _LINKAGE_METHODS:
        raise ValueError("method must be a supported hierarchical linkage method")

    scores = np.full(n_observations, np.nan)
    records = [(None, "warmup", "Insufficient trailing observations")] * (window - 1)
    for end in range(window, n_observations + 1):
        sample = returns.iloc[end - window:end]
        try:
            labels, _, distances = hier_labels(sample, k, method=method)
        except UndefinedCorrelationError as exc:
            records.append((None, "invalid_returns", str(exc)))
            continue

        realized = np.unique(labels).size
        if not 2 <= realized < n_assets:
            records.append((realized, "invalid_cluster_count",
                            "Silhouette requires at least two groups and fewer groups than assets"))
            continue
        score = silhouette_score(distances, labels, metric="precomputed")
        if not np.isfinite(score):
            records.append((realized, "invalid_score", "Silhouette was nonfinite"))
            continue
        scores[end - 1] = score
        records.append((realized, "valid", None))

    result = pd.Series(scores, index=returns.index, name="silhouette")
    if not return_diagnostics:
        return result
    diagnostics = pd.DataFrame(
        records, index=returns.index, columns=["realized_clusters", "status", "reason"]
    )
    diagnostics["realized_clusters"] = diagnostics["realized_clusters"].astype("Int64")
    return result, diagnostics


def _check_scores(scores: pd.Series) -> None:
    if not isinstance(scores, pd.Series):
        raise ValueError("Scores must be a pandas Series")
    _check_dates(scores.index)


def _valid_scores(scores: pd.Series) -> pd.Series:
    numeric = pd.to_numeric(scores, errors="raise")
    if pd.api.types.is_complex_dtype(numeric.dtype):
        raise ValueError("Scores must be real numbers")
    values = numeric.to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    if (np.abs(values[finite]) > 1).any():
        raise ValueError("Finite silhouette scores must lie in [-1, 1]")
    return pd.Series(np.where(finite, values, np.nan), index=scores.index, name=scores.name)


def fit_cluster_threshold(scores: pd.Series, *, train_end, quantile: float = 0.10) -> float:
    """Fit an empirical quantile on at least five finite scores through train_end.

    Use linear interpolation between adjacent sorted scores at rank
    (n - 1) * quantile, counted from zero. A timezone-naive cutoff is interpreted
    in the index timezone, if present. The cutoff calendar date is inclusive.
    """
    _check_scores(scores)
    if isinstance(quantile, (bool, np.bool_)) or not isinstance(quantile, Real) or not 0 <= quantile <= 1:
        raise ValueError("quantile must be a real number in [0, 1]")
    if not isinstance(train_end, (str, date, np.datetime64)):
        raise ValueError("train_end must be a date or timestamp")
    cutoff = pd.Timestamp(train_end)
    if pd.isna(cutoff):
        raise ValueError("train_end must be a valid date or timestamp")
    if scores.index.tz is not None and cutoff.tzinfo is None:
        cutoff = cutoff.tz_localize(scores.index.tz)
    elif scores.index.tz is None and cutoff.tzinfo is not None:
        raise ValueError("A timezone-aware train_end requires a timezone-aware score index")
    elif cutoff.tzinfo is not None:
        cutoff = cutoff.tz_convert(scores.index.tz)
    training = _valid_scores(scores.loc[scores.index.normalize() <= cutoff.normalize()]).dropna()
    if len(training) < _MIN_TRAINING_SCORES:
        raise ValueError(f"At least {_MIN_TRAINING_SCORES} finite training scores are required")
    return float(training.quantile(quantile, interpolation="linear"))


def fit_cluster_thresholds(
    scores: pd.Series,
    *,
    train_end,
    on_quantile: float = 0.10,
    off_quantile: float = 0.50,
) -> tuple[float, float]:
    """Return (on, off) linear quantiles of finite scores through the training date."""
    on = fit_cluster_threshold(scores, train_end=train_end, quantile=on_quantile)
    off = fit_cluster_threshold(scores, train_end=train_end, quantile=off_quantile)
    if on_quantile > off_quantile:
        raise ValueError("on_quantile must not exceed off_quantile")
    return on, off


def cluster_alarm(
    scores: pd.Series,
    *,
    on: float | None = None,
    off: float | None = None,
    threshold: float | None = None,
) -> pd.Series:
    """Return nullable Boolean alarms with the same index and no execution lag.

    Starting inactive, turn on strictly below on and turn off at or above off.
    Between thresholds the state persists. A missing or nonfinite score gives
    pd.NA without changing state. Each value is known after its indexed close.
    The final strategy uses on and off; legacy threshold sets both to that value.
    """
    _check_scores(scores)
    if threshold is not None:
        if on is not None or off is not None:
            raise ValueError("Use either threshold or both on and off")
        on = off = threshold
    if (not all(isinstance(value, Real) and not isinstance(value, (bool, np.bool_))
                for value in (on, off))
            or not -1 <= on <= off <= 1):
        raise ValueError("thresholds must satisfy -1 <= on <= off <= 1 and be finite real numbers")
    valid = _valid_scores(scores)
    state = False
    out = []
    for value in valid.to_numpy():
        if np.isnan(value):
            out.append(pd.NA)
            continue
        state = value < (off if state else on)
        out.append(state)
    return pd.Series(out, index=scores.index, dtype="boolean", name="cluster_alarm")


def alarm_onsets(alarm: pd.Series) -> pd.Series:
    """Return onset dates, ignoring unavailable observations, as in the PCA alarm."""
    if not isinstance(alarm, pd.Series):
        raise ValueError("Alarm must be a pandas Series")
    _check_dates(alarm.index)
    known = alarm.dropna().astype(bool)
    started = known & ~known.shift(1, fill_value=False)
    return pd.Series(started[started].index, name="onset")


def silhouette_change(scores: pd.Series, *, periods: int) -> pd.Series:
    """Subtract the score periods observations earlier, preserving missing endpoints."""
    _check_scores(scores)
    if not _is_integer(periods) or periods < 1:
        raise ValueError("periods must be a positive integer")
    valid = _valid_scores(scores)
    return valid.diff(periods).rename("silhouette_change")
