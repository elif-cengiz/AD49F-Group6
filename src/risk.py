"""Costs, performance metrics and concentration for the final backtest (Member C).

Rules: docs/strategy_spec.md, section 8 and docs/decisions.md, "Final project rules".
"""
import numpy as np
import pandas as pd

from src.config import COST_BPS, TICKERS

SLIPPAGE_BPS = 10                 # main scenario, per side, on top of the commission
SLIPPAGE_ROBUST = (5, 20)         # robustness scenarios
ALARM_EXPOSURE = 0.5              # share in stocks while an alarm is on
DAYS_PER_YEAR = 252


POSITION_CAP = 0.10               # robustness only: largest weight of one stock, 2 x equal weight (agreed 2026-12-21)
POSITION_CAP_FIRST_RUN = 0.20     # run before the level was agreed; reported so that nothing is hidden


def cap_weights(w: pd.Series, cap: float = POSITION_CAP) -> pd.Series:
    """Limit every weight to `cap` and give the excess to the other stocks in proportion to their weights.

    Repeated until no weight is above the cap. The total stays the same. Needs cap x number of stocks >= total.
    """
    total = float(w.sum())
    if cap * len(w) < total - 1e-12:
        raise ValueError("The cap is too low for this number of stocks")
    w = w.astype(float).copy()
    for _ in range(len(w)):
        over = w > cap + 1e-12
        if not over.any():
            break
        excess = float((w[over] - cap).sum())
        w[over] = cap
        free = w[w < cap - 1e-12]
        w[free.index] += excess * free / free.sum()
    return w * (total / w.sum())


def cost_rate(slippage_bps: float = SLIPPAGE_BPS, commission_bps: float = COST_BPS) -> float:
    """Cost per unit of traded value, paid on buys and on sells (commission + slippage)."""
    if slippage_bps < 0 or commission_bps < 0:
        raise ValueError("Costs must not be negative")
    return (commission_bps + slippage_bps) / 1e4


def wealth(r: pd.Series) -> pd.Series:
    """Wealth path starting from 1, with the starting wealth prepended (dated one day before the first return)."""
    path = (1 + r).cumprod()
    start = pd.Series([1.0], index=[r.index[0] - pd.Timedelta(days=1)])
    return pd.concat([start, path])


def max_drawdown(r: pd.Series) -> float:
    """Largest fall from a running peak; the starting wealth of 1 counts as a peak, so a first-day loss counts."""
    w = wealth(r)
    return float((w / w.cummax() - 1).min())


def to_usd(r_try: pd.Series, fx_log: pd.Series) -> pd.Series:
    """TRY simple returns -> USD simple returns. fx_log is the log return of USD/TRY (TRY per USD) on the same days."""
    fx = fx_log.reindex(r_try.index)
    if fx.isna().any():
        raise ValueError("USD/TRY is missing on some days")
    return (1 + r_try) / np.exp(fx) - 1


def performance(r: pd.Series) -> pd.Series:
    """Annual return (geometric), annual volatility, their ratio and maximum drawdown of daily simple returns.

    Return/vol is the annual geometric return divided by the annual volatility, so it can be checked
    directly from the first two numbers of the table.
    """
    if r.isna().any() or len(r) < 2:
        raise ValueError("Need at least two returns and no missing values")
    years = len(r) / DAYS_PER_YEAR
    ann_ret = float((1 + r).prod() ** (1 / years) - 1)
    ann_vol = float(r.std(ddof=1) * np.sqrt(DAYS_PER_YEAR))
    return pd.Series({"Ann. return": ann_ret, "Ann. vol": ann_vol,
                      "Return/vol": ann_ret / ann_vol if ann_vol > 0 else np.nan,
                      "Max drawdown": max_drawdown(r)})


def trading(turnover: pd.Series, costs: pd.Series, equity: pd.Series) -> pd.Series:
    """Trading activity: traded value per year (buys + sells, first purchase excluded), costs per year,
    number of trading days and average share in stocks."""
    years = len(turnover) / DAYS_PER_YEAR
    return pd.Series({"Turnover / year": float(turnover.iloc[1:].sum() / years),
                      "Costs / year": float(costs.sum() / years),
                      "Trading days": int((turnover > 0).sum()),
                      "Avg. stock share": float(equity.mean())})


def concentration(weights: pd.DataFrame, sectors: dict = TICKERS) -> pd.Series:
    """Concentration of stock weights (one row per rebalance). Each row is rescaled to sum to 1 first.

    Returns the average and the largest value over the rows of: largest stock weight, largest sector weight,
    HHI = sum(w^2), and the effective number of stocks 1 / HHI.
    """
    w = weights.div(weights.sum(axis=1), axis=0)
    hhi = (w ** 2).sum(axis=1)
    sector = w.T.groupby(lambda t: sectors.get(t, t)).sum().T
    out = {}
    for name, s in [("Max stock weight", w.max(axis=1)), ("Max sector weight", sector.max(axis=1)),
                    ("HHI", hhi), ("Effective stocks (1/HHI)", 1 / hhi)]:
        out[f"{name}, avg"] = float(s.mean())
        out[f"{name}, max"] = float(s.max())
    return pd.Series(out)
