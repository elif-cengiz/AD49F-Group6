"""
Data download, cache and cleaning (Member C).

Flow: yfinance -> data/*.csv (frozen) -> BIST calendar -> log returns -> checks.
Freeze once with `python -m src.data`; afterwards the data is always read from the frozen files.
The CSV files hold what Yahoo returned, untouched. Every correction is made in code, in load_data().
"""
import hashlib
import json
import os

import numpy as np
import pandas as pd

from src.config import (BENCH, CANCELLED_SESSIONS, DATA_DIR, END_DATE, FX, GOLD, MAX_MISSING, PRICE_LIMIT,
                        PRICE_LIMIT_BEFORE, PRICE_LIMIT_SINCE, STALE_SHARE, START_DATE, TICKERS, TRAIN_END)

# New file names on purpose: with the old names the 2024-2026 cache would be read silently instead of 2015-2026.
PRICES_CSV = os.path.join(DATA_DIR, "bist_prices_2015_2026.csv")
RAW_CSV = os.path.join(DATA_DIR, "bist_prices_unadjusted_2015_2026.csv")
MANIFEST = os.path.join(DATA_DIR, "manifest.json")
V1_PRICES_CSV = os.path.join(DATA_DIR, "bist_prices.csv")      # presentation data (tag v1-results), only compared
SYN_RAW_CSV = os.path.join(DATA_DIR, "synthetic_unadjusted.csv")


def extract_close(raw: pd.DataFrame, tickers: list) -> pd.DataFrame:
    """Return a (dates x tickers) table of closes, whatever column layout yfinance returned.

    Depending on the version and `group_by`, columns are (Price, Ticker), (Ticker, Price) or flat for a
    single ticker; handling all three avoids KeyErrors.
    """
    if isinstance(raw.columns, pd.MultiIndex):
        if "Close" in raw.columns.get_level_values(0):
            return raw["Close"]
        if "Close" in raw.columns.get_level_values(1):
            return raw.xs("Close", axis=1, level=1)
        raise KeyError(f"No 'Close' column found: {list(raw.columns)[:5]}...")
    if "Close" not in raw.columns:
        raise KeyError(f"No 'Close' column found: {list(raw.columns)}")
    return raw[["Close"]].rename(columns={"Close": tickers[0]})


def outside_price_limit(logret, tol: float = 0.01):
    """True where a daily log return is outside the BIST price limit (plus a small rounding tolerance).

    The limit is ±10% in SIMPLE returns, which is asymmetric in log returns:
    +10% -> log(1.10) = +0.095, but -10% -> log(0.90) = -0.105.
    A symmetric check such as |r| > log(1.11) wrongly flags genuine limit-down days.
    The limit was ±20% before PRICE_LIMIT_SINCE, so dated input is checked against the limit of its own day;
    plain numbers are checked against today's limit.
    """
    if not isinstance(logret, (pd.Series, pd.DataFrame)):
        return (logret < np.log(1 - PRICE_LIMIT - tol)) | (logret > np.log(1 + PRICE_LIMIT + tol))
    days = logret.index.get_level_values(0)                     # also works for (date, ticker) indexes
    limit = pd.Series(np.where(days < pd.Timestamp(PRICE_LIMIT_SINCE), PRICE_LIMIT_BEFORE, PRICE_LIMIT),
                      index=logret.index)
    lo, hi = np.log(1 - limit - tol), np.log(1 + limit + tol)
    if isinstance(logret, pd.DataFrame):
        return logret.lt(lo, axis=0) | logret.gt(hi, axis=0)
    return (logret < lo) | (logret > hi)


def fix_index_redenomination(index_level: pd.Series) -> pd.Series:
    """Put the whole index history on today's scale.

    On 2020-07-27 Borsa Istanbul removed two zeros from its indices (divided them by 100). If the source did not
    rescale the older values, the index appears to lose 99% in one day. Any one-day jump of about x100 or /100 is
    treated as a change of scale; a series that is already consistent is returned unchanged.
    """
    s = index_level.dropna()
    jumps = (np.log(s).diff().fillna(0) / np.log(100)).round()
    later_jumps = jumps[::-1].cumsum()[::-1] - jumps            # jumps that happen strictly after each day
    return (s * 100.0 ** later_jumps).reindex(index_level.index)


def _download_close(syms: list, auto_adjust: bool) -> pd.DataFrame:
    """Download closes; retry tickers that came back empty one by one.

    With threads, yfinance can fail on single tickers (e.g. "database is locked" from its timezone cache).
    """
    import yfinance as yf

    raw = yf.download(syms, start=START_DATE, end=END_DATE, auto_adjust=auto_adjust,
                      progress=False, threads=False)
    if raw is None or raw.empty:
        raise RuntimeError("yfinance returned no data. Check your internet connection.")
    close = extract_close(raw, syms).reindex(columns=syms)
    for s in [s for s in syms if close[s].isna().all()]:
        one = yf.download(s, start=START_DATE, end=END_DATE, auto_adjust=auto_adjust,
                          progress=False, threads=False)
        if one is not None and not one.empty:
            close[s] = extract_close(one, [s]).iloc[:, 0].reindex(close.index)
            print(f"  Retried {s}: OK")
    return close


def download_prices() -> pd.DataFrame:
    """Read the frozen files; if there are none, download adjusted and unadjusted prices and freeze them.

    Nothing is written unless BOTH downloads are complete: a half download must never be frozen.
    """
    if os.path.exists(PRICES_CSV):
        return pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)

    import yfinance as yf

    prices = _download_close(list(TICKERS) + [BENCH, FX, GOLD], auto_adjust=True)
    raw = _download_close(list(TICKERS), auto_adjust=False)
    empty = sorted({c for df in (prices, raw) for c in df.columns if df[c].isna().all()})
    if empty:
        raise RuntimeError(f"No data for {empty}. Nothing was saved; wait a few minutes and run it again.")

    os.makedirs(DATA_DIR, exist_ok=True)
    prices.to_csv(PRICES_CSV, index_label="Date", lineterminator="\n")
    raw.to_csv(RAW_CSV, index_label="Date", lineterminator="\n")
    manifest = {"source": "Yahoo Finance", "yfinance_version": yf.__version__,
                "downloaded_on": pd.Timestamp.now().date().isoformat(),
                "start": START_DATE, "end_exclusive": END_DATE,
                "sha256": {os.path.basename(p): file_hash(p) for p in (PRICES_CSV, RAW_CSV)}}
    with open(MANIFEST, "w", encoding="utf-8", newline="\n") as f:
        json.dump(manifest, f, indent=2)
        f.write("\n")
    return pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True)


def file_hash(path: str) -> str:
    """Fingerprint of a frozen file. Line endings are normalised because Git on Windows may change them."""
    with open(path, "rb") as f:
        return hashlib.sha256(f.read().replace(b"\r\n", b"\n")).hexdigest()


def synthetic_prices(seed: int = 6) -> pd.DataFrame:
    """BIST-like synthetic data for offline rehearsal: market + FX + sector factors, two stress periods,
    the ±10% price limit, a public holiday and one unadjusted bonus-issue day."""
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range(START_DATE, END_DATE, inclusive="left")
    T = len(dates)
    mkt_vol = np.full(T, 0.014)
    for a, b in [("2024-07-25", "2024-08-20"), ("2025-03-19", "2025-04-15")]:
        mkt_vol[(dates >= a) & (dates <= b)] = 0.028
    mkt = rng.standard_t(4, T) / np.sqrt(2) * mkt_vol + 0.0012
    fx = rng.normal(0.0009, 0.004, T)
    sectors = sorted(set(TICKERS.values()))
    sec_f = {s: rng.normal(0, 0.009, T) for s in sectors}
    fx_beta = {"Banking": -1.2, "Holding": -0.4, "Retail": -0.6, "Telecom": -0.5,
               "Automotive": 1.0, "Steel": 1.1, "Transport": 1.3, "Defense": 0.8,
               "Construction": 0.9, "Energy": 0.7, "Chemicals": 0.9, "Glass": 0.8}
    rets = {}
    for t, s in TICKERS.items():
        beta = rng.uniform(0.8, 1.3) * (1.25 if s == "Banking" else 1.0)
        idio = rng.standard_t(5, T) / np.sqrt(5 / 3) * rng.uniform(0.010, 0.018)
        rets[t] = beta * mkt + fx_beta[s] * fx * 1.5 + sec_f[s] + idio
    r = pd.DataFrame(rets, index=dates).clip(-0.095, 0.095)
    r[BENCH] = r.mean(axis=1) * 0.9
    r[FX] = fx
    holiday = (dates >= "2026-05-27") & (dates <= "2026-05-29")   # holiday days that Yahoo carries forward
    r.loc[holiday, list(TICKERS) + [BENCH]] = 0.0
    prices = 100 * np.exp(r.cumsum())
    prices[GOLD] = 1200 * np.exp(rng.normal(0.0003, 0.009, T).cumsum())
    raw = prices[list(TICKERS)].copy()
    raw.loc[raw.index >= "2025-02-10", "FROTO.IS"] /= 2.0          # unadjusted bonus issue
    os.makedirs(DATA_DIR, exist_ok=True)
    raw.to_csv(SYN_RAW_CSV)
    return prices


def clean_prices(synthetic: bool = False) -> pd.DataFrame:
    """Prices with one row per day, no cancelled sessions, XU100 on a single scale and USD/TRY on the right day.

    Yahoo stamps USD/TRY one day late: the row of day D holds the rate around 00:00 London time, i.e. the close of
    D-1. Example: the lira crash of 2021-11-23 sits in the row of 2021-11-24. Uncorrected, an alarm raised at the
    close of a crash day would still earn that day's jump in gold or dollars. The next row is therefore used.
    Limitation: for Fridays the next row is the Monday opening, so weekend moves are booked on Friday.
    """
    prices = (synthetic_prices() if synthetic else download_prices()).sort_index()
    prices = prices[~prices.index.duplicated()]
    if not synthetic:
        prices[FX] = prices[FX].shift(-1).fillna(prices[FX].iloc[-1:]).ffill()
    prices = prices.drop(index=pd.to_datetime(CANCELLED_SESSIONS), errors="ignore")
    return prices.assign(**{BENCH: fix_index_redenomination(prices[BENCH])})


def trading_day_prices(prices: pd.DataFrame, verbose: bool = False) -> pd.DataFrame:
    """Stock prices on genuine trading days only (holidays and days with stale quotes removed)."""
    stocks = prices[[t for t in TICKERS if t in prices.columns]].dropna(how="all")
    missing = stocks.isna().mean()
    keep = missing[missing < MAX_MISSING].index.tolist()
    dropped = sorted(set(TICKERS) - set(keep))
    if dropped and verbose:
        print(f"  Warning: more than {MAX_MISSING:.0%} missing data, dropped stocks: {dropped}")
    stocks = stocks.loc[prices[BENCH].first_valid_index():, keep].dropna()
    # Public holidays: Yahoo carries the price forward, so every stock has exactly 0 return. On a few genuine trading
    # days almost all quotes are stale in the same way. Drop these rows BEFORE taking differences, so that the next
    # return covers the whole gap for stocks, XU100, USD/TRY and gold alike and no move is lost.
    stale = (stocks.diff() == 0).mean(axis=1) >= STALE_SHARE
    if stale.any() and verbose:
        print(f"  Dropped {int(stale.sum())} days where at least {STALE_SHARE:.0%} of the stocks returned 0 "
              f"(holiday or stale): {[d.date().isoformat() for d in stocks.index[stale]]}")
    return stocks.loc[~stale]


def _returns_on(days: pd.DatetimeIndex, level: pd.Series) -> pd.Series:
    """Log returns between consecutive trading days; a missing level takes the last known one."""
    return np.log(level.ffill().reindex(days)).diff().iloc[1:]


def load_gold(synthetic: bool = False) -> pd.Series:
    """Daily log return of gold in TRY, on the same days as load_data().

    TRY gold = gold in USD x USD/TRY. Gold futures also trade on Turkish holidays (and rest on US ones), so the
    last known price is carried to the next BIST day before differences are taken.
    """
    prices = clean_prices(synthetic)
    days = trading_day_prices(prices).index
    return _returns_on(days, prices[GOLD].ffill() * prices[FX].ffill()).rename("GOLD_TRY")


def load_data(synthetic: bool = False):
    """Return (stock log returns, XU100 log return, USD/TRY log return)."""
    prices = clean_prices(synthetic)
    stocks = trading_day_prices(prices, verbose=True)
    rets = np.log(stocks).diff().iloc[1:]
    return rets, _returns_on(stocks.index, prices[BENCH]), _returns_on(stocks.index, prices[FX])


def split(rets: pd.DataFrame):
    """Train/test split. The test period starts on the first trading day after TRAIN_END."""
    train = rets.loc[:TRAIN_END]
    test = rets.loc[rets.index > pd.Timestamp(TRAIN_END)]
    return train, test


def act0(rets: pd.DataFrame, synthetic: bool = False):
    """Act 0: data summary and the bonus-issue trap."""
    import matplotlib.pyplot as plt
    from src.plotting import BLUE, RED, savefig

    print("\n=== ACT 0 — Data and the honesty contract ===")
    train, test = split(rets)
    print(f"  {rets.shape[1]} stocks, {len(rets)} trading days ({rets.index[0].date()} – {rets.index[-1].date()})")
    print(f"  Train: {len(train)} days  |  Test: {len(test)} days  |  Split: {TRAIN_END}")

    raw_path = SYN_RAW_CSV if synthetic else RAW_CSV
    if not os.path.exists(raw_path):
        print("  (No unadjusted price file; bonus-issue check skipped.)")
    else:
        raw = pd.read_csv(raw_path, index_col=0, parse_dates=True)
        st = np.log(raw).diff().stack().dropna()
        bad = st[outside_price_limit(st)]
        print(f"  Days beyond the daily price limit in UNADJUSTED prices: {len(bad)} (fake returns)")
        if len(bad):
            print(bad.sort_values().head(5).round(3).to_string())
            d, t = bad.abs().idxmax()
            win = raw.loc[d - pd.Timedelta(days=60): d + pd.Timedelta(days=60), t]
            adj = np.exp(rets[t].cumsum()).loc[win.index.min(): win.index.max()]
            fig, ax = plt.subplots(1, 2, figsize=(11, 3.6))
            ax[0].plot(win, color=RED); ax[0].axvline(d, ls="--", color="grey")
            ax[0].set_title(f"{t.replace('.IS', '')}: unadjusted price")
            ax[1].plot(adj, color=BLUE); ax[1].set_title(f"{t.replace('.IS', '')}: adjusted (auto_adjust)")
            for a in ax:
                a.tick_params(axis="x", rotation=30)
            savefig("0_bonus_issue_trap.png")
    over = int(outside_price_limit(rets).sum().sum())
    print(f"  Days beyond the limit in ADJUSTED returns: {over} (should be 0)")


# Paid rights issues between 2015 and 2026 known in advance: (stock, start, end of the window to inspect, peers).
# The price drops on the ex-date without any loss for the owner; Yahoo may or may not have adjusted for it.
RIGHTS_ISSUES = [("YKBNK.IS", "2018-06-01", "2018-07-15", ["GARAN.IS", "AKBNK.IS", "ISCTR.IS"]),
                 ("AKBNK.IS", "2018-12-25", "2019-01-25", ["GARAN.IS", "YKBNK.IS", "ISCTR.IS"])]

# Reviewed on 2026-12-16: Yahoo closes slightly beyond ±10% (-11.2% and +11.5%), on days when the whole market moved
# the same way. A small quote error of about one point; the frozen value is kept as it is.
KNOWN_LIMIT_BREACHES = {("2020-03-16", "TOASO.IS"), ("2022-12-19", "ISCTR.IS")}


def freeze_report() -> int:
    """Print the checks to read BEFORE committing frozen data. Returns the number of lines marked LOOK.

    LOOK does not mean wrong; it means a person has to look at it. Only data quality is checked here,
    no strategy result is computed.
    """
    looks = 0

    def line(ok, text):
        nonlocal looks
        looks += not ok
        print(f"  {'OK  ' if ok else 'LOOK'}  {text}")

    def day(d):
        return d.date().isoformat()

    frozen = pd.read_csv(PRICES_CSV, index_col=0, parse_dates=True).sort_index()
    print("\n=== Frozen data report ===")
    print(f"  {len(frozen)} rows, {frozen.shape[1]} columns, {day(frozen.index[0])} - {day(frozen.index[-1])}")

    stocks = frozen[list(TICKERS)]
    days = stocks.index[stocks.notna().sum(axis=1) >= len(TICKERS) / 2]
    on_days = frozen.loc[days]
    open_days = frozen.loc[trading_day_prices(clean_prices()).index]
    first = on_days.apply(lambda c: c.first_valid_index())
    last = on_days.apply(lambda c: c.last_valid_index())
    late = first[first > pd.Timestamp(START_DATE) + pd.Timedelta(days=15)]
    early = last[last < pd.Timestamp(END_DATE) - pd.Timedelta(days=10)]
    line(late.empty, f"all series start in January 2015 {({k: day(v) for k, v in late.items()} or '')}")
    line(early.empty, f"all series reach the end date {({k: day(v) for k, v in early.items()} or '')}")
    miss = open_days.isna().mean()
    miss = miss[miss > pd.Series(0.01, index=miss.index).where(miss.index != GOLD, 0.05)].round(3)
    line(miss.empty, f"missing trading days per series below 1% (gold, closed on US holidays: 5%) "
                     f"{(miss.to_dict() or '')}")
    lost = int(on_days[list(TICKERS)].isna().any(axis=1).sum())
    line(lost <= 0.01 * len(days), f"days lost because at least one stock is missing: {lost} of {len(days)}")
    line((days.day_of_week < 5).all(), f"weekend rows: {int((days.day_of_week >= 5).sum())}")

    rets, bench, fx = load_data()
    line(rets.shape[1] == len(TICKERS), f"{rets.shape[1]} of {len(TICKERS)} stocks kept after cleaning")
    train, test = split(rets)
    print(f"        {len(rets)} return days: train {len(train)}, test {len(test)} (split {TRAIN_END})")
    flags = rets.stack()[outside_price_limit(rets).stack()]
    new_flags = [x for x in flags.index if (day(x[0]), x[1]) not in KNOWN_LIMIT_BREACHES]
    line(not new_flags, f"adjusted returns beyond the price limit of their day: {len(flags)}, "
                        f"of which not yet reviewed: {len(new_flags)}")
    for (d, t), r in flags.items():
        print(f"          {day(d)}  {t:<9} {np.exp(r) - 1:+.1%}")
    for t, a, b, peers in RIGHTS_ISSUES:
        gap = (rets[t] - rets[peers].mean(axis=1)).loc[a:b]
        d = gap.idxmin()
        line(gap[d] > -0.10, f"rights issue {t}: worst day against other banks {day(d)}, "
                             f"{np.exp(rets.loc[d, t]) - 1:+.1%} vs {np.exp(rets.loc[d, peers].mean()) - 1:+.1%}")

    old_scale = np.log(frozen[BENCH].dropna()).diff().abs().max() > np.log(50)
    print(f"        XU100 in the file {'had' if old_scale else 'did not have'} the two-zeros break "
          f"of July 2020{' (corrected in code)' if old_scale else ''}")
    corr = rets.mean(axis=1).groupby(rets.index.year).corr(bench)
    line(corr.min() > 0.85, f"XU100 moves with the stocks every year (lowest correlation {corr.min():.2f}, "
                            f"{corr.idxmin()})")
    for name, s, cap in [("XU100", bench, 0.12), ("USD/TRY", fx, 0.08), ("gold in TRY", load_gold(), 0.10)]:
        line(not s.isna().any(), f"{name}: {int(s.isna().sum())} missing returns")
        big = s[s.abs() > cap]
        print(f"        {name}: daily moves above {cap:.0%}, compare the dates with the news: "
              f"{[f'{day(d)} {np.exp(r) - 1:+.1%}' for d, r in big.items()]}")

    if os.path.exists(V1_PRICES_CSV):
        v1 = np.log(pd.read_csv(V1_PRICES_CSV, index_col=0, parse_dates=True)[list(TICKERS)].dropna()).diff()
        new = np.log(stocks.dropna()).diff()
        both = v1.index.intersection(new.index)[1:]
        diff = (v1.loc[both] - new.loc[both]).abs().stack()
        diff = diff[diff > 0.002]
        line(diff.empty, f"returns equal to the presentation data on {len(both)} shared days "
                         f"({len(diff)} differences above 0.2 points)")
        for (d, t), r in diff.sort_values(ascending=False).head(10).items():
            print(f"          {day(d)}  {t:<9} {r:.4f}")
    print(f"\n  {looks} line(s) marked LOOK\n")
    return looks


if __name__ == "__main__":
    download_prices()
    freeze_report()
