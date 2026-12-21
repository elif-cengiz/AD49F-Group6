"""Causal, close-dated PCA signal for research on market stress (the "PCA eye").

The absorption ratio (Kritzman, Li, Page and Rigobon, 2011) is the share of total
variance explained by the first few principal components of the covariance
matrix of returns. When it is high, a few common factors drive all stocks and
diversification is weak. The alarm switches on when the ratio rises above a
high training quantile and switches off when it falls back to the training
median (hysteresis), mirroring the clustering alarm so the comparison is fair.
"""

from datetime import date
from numbers import Integral, Real

import numpy as np
import pandas as pd

from src.config import AR_WINDOW

AR_COMPONENTS = 4            # first N/5 components for 20 stocks
_MIN_TRAINING_SCORES = 5


def _check_dates(index: pd.Index) -> None:
    if (not isinstance(index, pd.DatetimeIndex) or index.hasnans
            or not index.normalize().is_unique or not index.is_monotonic_increasing):
        raise ValueError("Use a DatetimeIndex with unique, chronological dates and no NaT")


def _is_integer(value) -> bool:
    return isinstance(value, Integral) and not isinstance(value, (bool, np.bool_))


def _is_real(value) -> bool:
    return isinstance(value, Real) and not isinstance(value, (bool, np.bool_)) and np.isfinite(value)


def rolling_absorption_ratio(
    returns: pd.DataFrame,
    *,
    window: int = AR_WINDOW,
    n_components: int = AR_COMPONENTS,
) -> pd.Series:
    """Absorption ratio of each trailing window, including the observation at each close.

    For the window ending at date t, take the covariance matrix of the last
    `window` daily returns and return (sum of the n_components largest
    eigenvalues) / (sum of all eigenvalues). The value is known after the close
    of t. Warm-up dates, windows with missing returns and windows with zero
    total variance give NaN. The result keeps the original index.
    """
    if not isinstance(returns, pd.DataFrame):
        raise ValueError("Returns must be a pandas DataFrame")
    _check_dates(returns.index)
    n_observations, n_assets = returns.shape
    if n_assets < 2 or not returns.columns.is_unique:
        raise ValueError("The absorption ratio requires at least two uniquely named assets")
    if not _is_integer(window) or not 2 <= window <= n_observations:
        raise ValueError("window must be an integer between 2 and the number of observations")
    if not _is_integer(n_components) or not 1 <= n_components < n_assets:
        raise ValueError("n_components must be an integer from 1 to the number of assets minus one")

    values = returns.to_numpy(dtype=float)
    ratios = np.full(n_observations, np.nan)
    for end in range(window, n_observations + 1):
        sample = values[end - window:end]
        if not np.isfinite(sample).all():
            continue
        eig = np.linalg.eigvalsh(np.cov(sample, rowvar=False))[::-1]
        total = eig.sum()
        if total <= 0:
            continue
        ratios[end - 1] = eig[:n_components].sum() / total
    return pd.Series(ratios, index=returns.index, name="absorption_ratio")


def _check_scores(scores: pd.Series) -> pd.Series:
    if not isinstance(scores, pd.Series):
        raise ValueError("Scores must be a pandas Series")
    _check_dates(scores.index)
    values = pd.to_numeric(scores, errors="raise").to_numpy(dtype=float, na_value=np.nan)
    finite = np.isfinite(values)
    if ((values[finite] < 0) | (values[finite] > 1)).any():
        raise ValueError("Finite absorption ratios must lie in [0, 1]")
    return pd.Series(np.where(finite, values, np.nan), index=scores.index, name=scores.name)


def fit_pca_thresholds(
    scores: pd.Series,
    *,
    train_end,
    on_quantile: float = 0.90,
    off_quantile: float = 0.50,
) -> tuple[float, float]:
    """Return (on, off) thresholds from finite training scores through train_end.

    Both are linear empirical quantiles of the training scores only; the
    cutoff calendar date is inclusive. Defaults: switch on above the training
    90th percentile, switch off at or below the training median.
    """
    valid = _check_scores(scores)
    for q in (on_quantile, off_quantile):
        if not _is_real(q) or not 0 <= q <= 1:
            raise ValueError("Quantiles must be real numbers in [0, 1]")
    if off_quantile > on_quantile:
        raise ValueError("off_quantile must not exceed on_quantile")
    if not isinstance(train_end, (str, date, np.datetime64)):
        raise ValueError("train_end must be a date or timestamp")
    cutoff = pd.Timestamp(train_end)
    if pd.isna(cutoff):
        raise ValueError("train_end must be a valid date or timestamp")
    training = valid.loc[valid.index.normalize() <= cutoff.normalize()].dropna()
    if len(training) < _MIN_TRAINING_SCORES:
        raise ValueError(f"At least {_MIN_TRAINING_SCORES} finite training scores are required")
    on = float(training.quantile(on_quantile, interpolation="linear"))
    off = float(training.quantile(off_quantile, interpolation="linear"))
    return on, off


def pca_alarm(scores: pd.Series, *, on: float, off: float) -> pd.Series:
    """Nullable Boolean alarm with hysteresis, same index, no execution lag.

    Starting from "off": the alarm switches on when a finite score is strictly
    above `on`, and switches off when a finite score is at or below `off`.
    Between the two thresholds the previous state is kept. A missing score
    gives pd.NA and leaves the state unchanged. Each value is known after its
    indexed close.
    """
    valid = _check_scores(scores)
    if not (_is_real(on) and _is_real(off)) or not 0 <= off <= on <= 1:
        raise ValueError("Thresholds must satisfy 0 <= off <= on <= 1")
    state = False
    out = []
    for value in valid.to_numpy():
        if np.isnan(value):
            out.append(pd.NA)
            continue
        if not state and value > on:
            state = True
        elif state and value <= off:
            state = False
        out.append(state)
    return pd.Series(out, index=scores.index, dtype="boolean", name="pca_alarm")


def alarm_onsets(alarm: pd.Series) -> pd.Series:
    """Dates on which an alarm switches from off to on (missing days are skipped)."""
    if not isinstance(alarm, pd.Series):
        raise ValueError("Alarm must be a pandas Series")
    _check_dates(alarm.index)
    known = alarm.dropna().astype(bool)
    started = known & ~known.shift(1, fill_value=False)
    return pd.Series(started[started].index, name="onset")
