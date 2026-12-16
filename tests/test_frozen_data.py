"""Tests on the frozen real data (Member C). They pass trivially until the data has been frozen."""
import json
import os

import numpy as np
import pandas as pd

from helpers import data  # noqa: F401  (puts the project root on the path)
from src.config import BENCH, CANCELLED_SESSIONS, FX, GOLD, TICKERS
from src.data import KNOWN_LIMIT_BREACHES, MANIFEST, PRICES_CSV, clean_prices, file_hash, load_data, load_gold, \
    outside_price_limit, split, trading_day_prices

FROZEN = os.path.exists(PRICES_CSV)


def test_files_have_not_changed_since_the_freeze():
    if not FROZEN:
        return
    with open(MANIFEST, encoding="utf-8") as f:
        hashes = json.load(f)["sha256"]
    assert len(hashes) == 2
    for name, expected in hashes.items():
        assert file_hash(os.path.join(os.path.dirname(MANIFEST), name)) == expected, f"{name} was modified"


def test_all_series_are_there():
    if not FROZEN:
        return
    cols = pd.read_csv(PRICES_CSV, index_col=0, nrows=1).columns
    assert set(cols) == set(TICKERS) | {BENCH, FX, GOLD}
    assert load_data()[0].shape[1] == len(TICKERS)


def test_real_returns_are_clean():
    if not FROZEN:
        return
    rets, bench, fx = load_data()
    gold = load_gold()
    assert rets.index.is_monotonic_increasing and rets.index.is_unique
    for s in (rets.stack(), bench, fx, gold):
        assert np.isfinite(s).all()
    assert not rets.index.isin(pd.to_datetime(CANCELLED_SESSIONS)).any()
    assert bench.abs().max() < 0.25                             # no two-zeros break left in XU100
    flags = outside_price_limit(rets).stack()
    assert {(d.date().isoformat(), t) for d, t in flags[flags].index} <= KNOWN_LIMIT_BREACHES


def test_lira_shocks_are_on_the_day_they_happened():
    """Yahoo stamps USD/TRY one day late; the lira fell on 2021-11-23 and on 2025-03-19."""
    if not FROZEN:
        return
    _, _, fx = load_data()
    assert fx["2021-11-23"] > 0.08 and fx["2025-03-19"] > 0.03


def test_no_currency_move_is_lost_on_holidays():
    """Daily USD/TRY returns must add up to the total move between the first and the last day."""
    if not FROZEN:
        return
    rets, _, fx = load_data()
    level = clean_prices()[FX]
    first = trading_day_prices(clean_prices()).index[0]
    assert abs(fx.sum() - np.log(level[rets.index[-1]] / level[first])) < 1e-9


def test_both_periods_contain_years_of_data():
    if not FROZEN:
        return
    train, test = split(load_data()[0])
    assert len(train) > 1200 and len(test) > 1200
