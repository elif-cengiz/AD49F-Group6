"""Cost and metric tests (Member C)."""
import numpy as np
import pandas as pd

from helpers import data  # noqa: F401  (puts the project root on the path)
from src.risk import concentration, cost_rate, max_drawdown, performance, to_usd

DAYS = pd.bdate_range("2021-01-04", periods=4)


def test_cost_rate_adds_commission_and_slippage():
    assert abs(cost_rate(10) - 0.0020) < 1e-15 and abs(cost_rate(5) - 0.0015) < 1e-15


def test_drawdown_counts_a_loss_on_the_first_day():
    r = pd.Series([-0.10, 0.05, 0.05, 0.01], index=DAYS)
    assert abs(max_drawdown(r) - (-0.10)) < 1e-12


def test_drawdown_from_a_later_peak():
    r = pd.Series([0.10, -0.20, 0.0, 0.30], index=DAYS)
    assert abs(max_drawdown(r) - (-0.20)) < 1e-12


def test_usd_return_removes_the_currency_move():
    r = pd.Series([0.10, 0.0, -0.05, 0.02], index=DAYS)
    fx = pd.Series(np.log([1.10, 1.0, 0.95, 1.02]), index=DAYS)
    assert np.allclose(to_usd(r, fx), 0.0)


def test_annual_return_is_geometric_and_ratio_matches_the_table():
    days = pd.bdate_range("2021-01-04", periods=504)
    r = pd.Series(np.where(np.arange(504) % 2, 0.011, -0.009), index=days)
    p = performance(r)
    assert abs(p["Ann. return"] - ((1 + r).prod() ** 0.5 - 1)) < 1e-12        # 504 days = 2 years
    assert abs(p["Return/vol"] - p["Ann. return"] / p["Ann. vol"]) < 1e-12


def test_concentration_of_equal_and_concentrated_weights():
    eq = pd.DataFrame(1.0, index=DAYS[:1], columns=[f"S{i}" for i in range(20)])
    c = concentration(eq, sectors={})
    assert abs(c["HHI, avg"] - 0.05) < 1e-12 and abs(c["Effective stocks (1/HHI), avg"] - 20) < 1e-9
    two = pd.DataFrame([[0.25, 0.25, 0.5]], index=DAYS[:1], columns=["A", "B", "C"])
    c = concentration(two, sectors={"A": "Retail", "B": "Retail", "C": "Bank"})
    assert c["Max stock weight, max"] == 0.5 and c["Max sector weight, max"] == 0.5


def test_position_cap_moves_the_excess_to_other_stocks():
    from src.risk import cap_weights
    w = pd.Series([0.5, 0.2, 0.1, 0.1, 0.05, 0.05], index=list("ABCDEF"))
    c = cap_weights(w, 0.25)
    assert abs(c.sum() - 1) < 1e-12 and abs(c["A"] - 0.25) < 1e-12 and c.max() <= 0.25 + 1e-12
    assert np.allclose(c[["C", "D"]].values / c[["E", "F"]].values, 2.0)   # ratios below the cap are kept
    assert cap_weights(pd.Series([0.1] * 10), 0.25).eq(0.1).all()            # nothing to do
    try:
        cap_weights(pd.Series([0.25] * 4), 0.2)
        assert False, "a cap below 1/N must fail"
    except ValueError:
        pass
