"""
Walk-forward backtest and regime monitoring (Member C).

Rule: on every rebalancing day only data from BEFORE that day is used.
"""
import numpy as np
import pandas as pd

from src.config import AR_WINDOW, COST_BPS, LOOKBACK, TRAIN_END
from src.clustering import choose_k, hier_labels

EW = "Equal weight"
CB = "Cluster-balanced"
STRATS = [EW, CB]


def cluster_weights_from_labels(window: pd.DataFrame, labels) -> pd.Series:
    """Equal weight across clusters, inverse volatility within each cluster."""
    labels = pd.Series(np.asarray(labels), index=window.columns)
    vol = window.std()
    w = pd.Series(0.0, index=window.columns)
    clusters = sorted(labels.unique())
    for c in clusters:
        m = labels[labels == c].index
        iv = 1 / vol[m]
        w[m] = iv / iv.sum() / len(clusters)
    return w


def cluster_risk_weights(window: pd.DataFrame, k: int) -> pd.Series:
    return cluster_weights_from_labels(window, hier_labels(window, k)[0])


def rebalance_dates(rets: pd.DataFrame) -> pd.DatetimeIndex:
    test_idx = rets.index[rets.index > pd.Timestamp(TRAIN_END)]
    firsts = pd.Series(test_idx, index=test_idx).groupby(test_idx.to_period("M")).first()
    return pd.DatetimeIndex(firsts.values)


def run_backtest(rets: pd.DataFrame, k: int, fixed_labels=None):
    """Monthly rebalancing. Returns (daily returns, start-of-period weights, period returns).

    If fixed_labels is given (leakage demo only), the clusters are kept fixed.
    """
    simple = np.exp(rets) - 1
    dates = rebalance_dates(rets)
    N = rets.shape[1]
    w_ew = pd.Series(1 / N, index=rets.columns)
    daily = {s: [] for s in STRATS}
    weights = {s: {} for s in STRATS}
    period_rets = {}
    prev = {s: None for s in STRATS}
    for i, d in enumerate(dates):
        end = dates[i + 1] if i + 1 < len(dates) else None
        period = simple.loc[(simple.index >= d) & ((simple.index < end) if end is not None else True)]
        hist = rets.loc[rets.index < d].tail(LOOKBACK)          # day d EXCLUDED: past data only
        if fixed_labels is not None:
            w_cl = cluster_weights_from_labels(hist, fixed_labels)
        else:
            w_cl = cluster_risk_weights(hist, k)
        growth = (1 + period).cumprod()
        period_rets[d] = growth.iloc[-1] - 1
        for name, w in zip(STRATS, [w_ew, w_cl]):
            cost = 0.0 if prev[name] is None else (w - prev[name]).abs().sum() * COST_BPS / 1e4
            val = (growth * w).sum(axis=1)                       # weights drift with prices during the month
            pr = val.pct_change()
            pr.iloc[0] = val.iloc[0] - 1
            pr.iloc[0] -= cost
            daily[name].append(pr)
            weights[name][d] = w
            end_w = growth.iloc[-1] * w
            prev[name] = end_w / end_w.sum()
    daily = pd.DataFrame({s: pd.concat(v) for s, v in daily.items()})
    weights = {s: pd.DataFrame(v).T for s, v in weights.items()}
    return daily, weights, pd.DataFrame(period_rets).T


def metrics(r: pd.Series) -> pd.Series:
    ann = 252
    eq = (1 + r).cumprod()
    return pd.Series({
        "Ann. return": eq.iloc[-1] ** (ann / len(r)) - 1,
        "Ann. vol": r.std() * np.sqrt(ann),
        "Return/vol": (r.mean() * ann) / (r.std() * np.sqrt(ann)),
        "Max drawdown": (eq / eq.cummax() - 1).min(),
    })


def attribution(weights: dict, period_rets: pd.DataFrame) -> pd.DataFrame:
    """Approximate contribution: for each period, start-of-period weight x the stock's period return, summed.
    Shows which stocks explain the gap between the cluster-balanced and equal-weight portfolios."""
    contrib = {s: (weights[s] * period_rets).sum() for s in STRATS}
    out = pd.DataFrame(contrib)
    out["Difference"] = out[CB] - out[EW]
    out["Avg. weight (cluster)"] = weights[CB].mean()
    return out.sort_values("Difference", ascending=False)


def absorption_ratio(rets: pd.DataFrame, window: int = AR_WINDOW):
    """Kritzman et al. (2011): share of the first N/5 covariance eigenvalues (rolling window)."""
    k = max(1, rets.shape[1] // 5)
    ar = {}
    for i in range(window, len(rets) + 1):
        v = np.linalg.eigvalsh(np.cov(rets.iloc[i - window:i].values, rowvar=False))[::-1]
        ar[rets.index[i - 1]] = v[:k].sum() / v.sum()
    return pd.Series(ar), k


def _fmt(table: pd.DataFrame) -> str:
    out = table.copy().astype(object)
    for c in table:
        out[c] = table[c].map(lambda x: f"{x:.2f}" if c == "Return/vol" else f"{x:.1%}")
    return out.to_string()


def act3(rets, bench, fx, k=None):
    import matplotlib.pyplot as plt
    from src.data import split
    from src.plotting import BLUE, GREY, RED, savefig

    print("\n=== ACT 3 — Does the decision change? Walk-forward test ===")
    train, _ = split(rets)
    k = k or choose_k(train)
    bt, weights, period_rets = run_backtest(rets, k)
    usd = bt.sub(np.exp(fx.reindex(bt.index).fillna(0)) - 1, axis=0)
    table = pd.DataFrame({f"{s} (TRY)": metrics(bt[s]) for s in STRATS}
                         | {f"{s} (USD, approx.)": metrics(usd[s]) for s in STRATS}).T
    print(f"  Test: {bt.index[0].date()} – {bt.index[-1].date()}, k = {k}, cost {COST_BPS} bp one-way")
    print(_fmt(table))

    print("\n  Sensitivity — cluster-balanced return/vol for different k "
          f"(equal weight: {metrics(bt[EW])['Return/vol']:.2f}):")
    sens = {kk: metrics(run_backtest(rets, kk)[0][CB])["Return/vol"] for kk in range(2, 9)}
    print("   " + "  ".join(f"k={kk}: {v:.2f}" for kk, v in sens.items()))

    att = attribution(weights, period_rets)
    print("\n  Stocks that explain most of the gap (approx. contribution, cluster − equal weight):")
    print(att.head(5).map(lambda x: f"{x:+.1%}").to_string())

    full_labels = hier_labels(rets, k)[0]                        # test data included: LEAKAGE DEMO ONLY
    leak = run_backtest(rets, k, fixed_labels=full_labels)[0]
    print("\n  LEAKAGE DEMO — if the clusters are found on all data, test period included:")
    print(f"   Cluster-balanced return/vol: honest = {metrics(bt[CB])['Return/vol']:.2f}"
          f" | leaky = {metrics(leak[CB])['Return/vol']:.2f}")

    fig, ax = plt.subplots(figsize=(9, 4))
    ax.plot((1 + bt[EW]).cumprod(), color=GREY, label=EW)
    ax.plot((1 + bt[CB]).cumprod(), color=BLUE, label=CB)
    ax.set_title("Cumulative return in the test period (TRY, after costs)")
    ax.legend(frameon=False)
    savefig("3a_backtest.png")

    ar, kk = absorption_ratio(rets)
    xu = np.exp(bench.fillna(0).cumsum()).reindex(ar.index)
    fig, ax1 = plt.subplots(figsize=(9, 4))
    ax1.plot(ar, color=RED); ax1.set_ylabel(f"Absorption ratio (first {kk} PCs)", color=RED)
    ax2 = ax1.twinx(); ax2.plot(xu, color=GREY, lw=1); ax2.set_ylabel("XU100 (1 = start)")
    ax1.axvline(pd.Timestamp(TRAIN_END), ls="--", color="grey")
    ax1.set_title(f"When does the market turn into a single bet? ({AR_WINDOW}-day window)")
    savefig("3b_absorption_ratio.png")
    return bt, table, att


# =====================================================================================================
# Final project: six portfolios, daily alarms, costs (Member C). Rules: docs/strategy_spec.md.
# Run:  python -m src.backtest
# =====================================================================================================
from src.risk import (ALARM_EXPOSURE, POSITION_CAP, POSITION_CAP_FIRST_RUN, SLIPPAGE_BPS, SLIPPAGE_ROBUST,  # noqa: E402
                      cap_weights, concentration, cost_rate, performance, to_usd, trading)

XU = "XU100 buy-and-hold"
CBN = "Cluster-balanced, no alarm"
CB_PCA = "Cluster + PCA alarm"
CB_CL = "Cluster + clustering alarm"
CB_OR = "Cluster + combined alarm"
PORTFOLIOS = [XU, EW, CBN, CB_PCA, CB_CL, CB_OR]
BENCH_ASSET = "XU100"
GOLD_ASSET = "GOLD"


def simulate(simple: pd.DataFrame, targets: dict, rate: float):
    """Daily simulation with trades at the close.

    simple: daily simple returns of the instruments; the first row is the first day of the simulation.
    targets: {date: weights over instruments}; on that day's close the holdings are moved to these weights.
             Weights may sum to less than 1; the rest is TRY cash with 0% return.
    rate: cost per unit of traded value (buys and sells).

    The portfolio starts as 1 in cash before the first day. On each day the holdings first earn that day's
    return (so a trade at the close of day t earns returns from t+1 on), then the trade is made. The cost is
    paid out of the portfolio: after the trade, value = value before the trade - rate x traded value.
    Returns (daily net returns, traded value / value, costs / value, end-of-day weights).
    """
    cols = simple.columns
    R = simple.to_numpy(dtype=float)
    if not np.isfinite(R).all():
        raise ValueError("Instrument returns must be finite")
    h = np.zeros(len(cols))
    cash, prev = 1.0, 1.0
    rets, turn, cost, w_end = [], [], [], []
    for i, d in enumerate(simple.index):
        h = h * (1 + R[i])
        value = h.sum() + cash
        traded = paid = 0.0
        if d in targets:
            w = targets[d].reindex(cols).fillna(0.0).to_numpy(dtype=float)
            if (w < -1e-12).any() or w.sum() > 1 + 1e-9:
                raise ValueError(f"Invalid target weights on {d.date()}")
            after = value
            for _ in range(5):                                  # cost depends on the value after the cost
                traded = np.abs(w * after - h).sum()
                after = value - rate * traded
            paid = value - after
            h, cash = w * after, after * (1 - w.sum())
            traded, paid, value = traded / value, paid / value, after
        rets.append(value / prev - 1)
        turn.append(traded)
        cost.append(paid)
        w_end.append(h / value)
        prev = value
    idx = simple.index
    return (pd.Series(rets, index=idx), pd.Series(turn, index=idx), pd.Series(cost, index=idx),
            pd.DataFrame(w_end, index=idx, columns=cols))


def first_days_of_months(days: pd.DatetimeIndex) -> pd.DatetimeIndex:
    s = pd.Series(days, index=days)
    return pd.DatetimeIndex(s.groupby(days.to_period("M")).first().values)


def monthly_cluster_targets(rets: pd.DataFrame, fill_days: pd.DatetimeIndex, k: int) -> dict:
    """Cluster-balanced stock weights for each monthly trade day f, using only the 250 returns before f
    (decided at the close of the previous day, traded at the close of f)."""
    from src.clustering import cluster_risk_weights
    return {f: cluster_risk_weights(rets.loc[rets.index < f].tail(LOOKBACK), k) for f in fill_days}


def alarm_state(alarm: pd.Series) -> pd.Series:
    """Alarm on/off at each close: a missing value keeps the last valid state; before the first valid value: off."""
    return alarm.astype("boolean").ffill().fillna(False).astype(bool)


def compute_alarms(rets: pd.DataFrame, k: int) -> dict:
    """PCA, clustering and combined alarms on every day, known at that day's close.
    Thresholds come from training scores only; windows only look back, so the test period is never used
    to decide anything before it."""
    from src.alarm_cluster import cluster_alarm, fit_cluster_thresholds, rolling_silhouette
    from src.alarm_pca import fit_pca_thresholds, pca_alarm, rolling_absorption_ratio

    ar = rolling_absorption_ratio(rets, window=AR_WINDOW)
    on, off = fit_pca_thresholds(ar, train_end=TRAIN_END)
    pca = pca_alarm(ar, on=on, off=off)
    sil = rolling_silhouette(rets, window=AR_WINDOW, k=k)
    c_on, c_off = fit_cluster_thresholds(sil, train_end=TRAIN_END)
    clu = cluster_alarm(sil, on=c_on, off=c_off)
    combined = (pca.astype("boolean") | clu.astype("boolean")).rename("combined_alarm")  # True|NA = True
    return {"pca": pca, "cluster": clu, "combined": combined,
            "thresholds": {"pca": (on, off), "cluster": (c_on, c_off)}}


def alarm_targets(month_targets: dict, state: pd.Series, days: pd.DatetimeIndex, sleeve: str | None = None) -> dict:
    """Targets of an alarm portfolio.

    state: alarm on/off at each close (all days, test and before). The state known at the close of t is
    traded at the close of t+1. A trade happens on every monthly day and on every day after the state
    changed. Target = exposure x this month's cluster weights; the rest goes to the sleeve (cash or gold).
    """
    used = state.shift(1).reindex(days)                        # state decided at the previous close
    if used.isna().any():
        raise ValueError("The alarm state must be known on the day before every trading day")
    used = used.astype(bool)
    months = sorted(month_targets)
    targets = {}
    for i, f in enumerate(days):
        current = [m for m in months if m <= f]
        if not current:
            continue
        changed = i > 0 and used.iloc[i] != used.iloc[i - 1]
        if f in month_targets or changed or i == 0:
            e = ALARM_EXPOSURE if used.iloc[i] else 1.0
            w = month_targets[current[-1]] * e
            if sleeve is not None:
                w = pd.concat([w, pd.Series({sleeve: 1.0 - e})])
            targets[f] = w
    return targets


def run_final(rets: pd.DataFrame, bench: pd.Series, k: int, alarms: dict, *,
              slippage_bps: float = SLIPPAGE_BPS, gold: pd.Series | None = None,
              gold_one_day_late: bool = False, cap: float | None = None) -> dict:
    """The six portfolios on the test period (first trading day after TRAIN_END to the end).

    alarms: {"pca", "cluster", "combined"} -> alarm Series on all days (see compute_alarms).
    gold: TRY gold log returns; if given, the alarm portfolios hold gold instead of cash (robustness).
    gold_one_day_late: gold is assumed to be bought and sold one day later than the stocks. Gold closes in
        New York a few hours after Borsa Istanbul, so this conservative variant removes any doubt about timing.
    cap: largest weight of one stock in the cluster-balanced targets (robustness), see risk.cap_weights.
    Every portfolio starts in cash and buys at the close of the first test day, paying the cost.
    """
    days = rets.index[rets.index > pd.Timestamp(TRAIN_END)]
    simple = np.exp(rets.loc[days]) - 1
    simple[BENCH_ASSET] = np.exp(bench.reindex(days)) - 1
    sleeve = None
    if gold is not None:
        g = gold.shift(-1) if gold_one_day_late else gold          # return of day t+1 booked on day t
        simple[GOLD_ASSET] = (np.exp(g.reindex(days)) - 1).fillna(0.0)
        sleeve = GOLD_ASSET
    months = first_days_of_months(days)
    month_targets = monthly_cluster_targets(rets, months, k)
    if cap is not None:
        month_targets = {f: cap_weights(w, cap) for f, w in month_targets.items()}
    stocks = rets.columns
    ew = pd.Series(1 / len(stocks), index=stocks)

    targets = {XU: {days[0]: pd.Series({BENCH_ASSET: 1.0})},
               EW: {f: ew for f in months},
               CBN: dict(month_targets)}
    for name, key in [(CB_PCA, "pca"), (CB_CL, "cluster"), (CB_OR, "combined")]:
        targets[name] = alarm_targets(month_targets, alarm_state(alarms[key]), days, sleeve)

    rate = cost_rate(slippage_bps)
    out = {"returns": {}, "turnover": {}, "costs": {}, "weights": {}}
    for name in PORTFOLIOS:
        r, t, c, w = simulate(simple, targets[name], rate)
        out["returns"][name], out["turnover"][name], out["costs"][name] = r, t, c
        out["weights"][name] = w
    for key in ["returns", "turnover", "costs"]:
        out[key] = pd.DataFrame(out[key])
    risky = [c for c in simple.columns if c != GOLD_ASSET]          # stocks and the XU100 index
    out["stock_share"] = pd.DataFrame({n: w[risky].sum(axis=1) for n, w in out["weights"].items()})
    out["month_targets"] = pd.DataFrame(month_targets).T
    out["targets"] = targets
    return out


def summary_tables(res: dict, fx: pd.Series) -> dict:
    """Performance in TRY and USD, trading activity and concentration of the stock weights."""
    r = res["returns"]
    tables = {
        "TRY": pd.DataFrame({n: performance(r[n]) for n in r}).T,
        "USD": pd.DataFrame({n: performance(to_usd(r[n], fx)) for n in r}).T,
        "Trading": pd.DataFrame({n: trading(res["turnover"][n], res["costs"][n], res["stock_share"][n])
                                 for n in r}).T,
        "Concentration": pd.DataFrame({
            EW: concentration(pd.DataFrame(1.0, index=res["month_targets"].index,
                                           columns=res["month_targets"].columns)),
            "Cluster-balanced (monthly targets)": concentration(res["month_targets"]),
        }).T,
    }
    return tables


def _pct(table: pd.DataFrame) -> pd.DataFrame:
    out = table.copy().astype(object)
    for c in table:
        if c in ("Return/vol",) or c.startswith("Effective") or c == "Trading days":
            out[c] = table[c].map(lambda x: f"{x:.2f}" if c != "Trading days" else f"{int(x)}")
        elif c.startswith("HHI"):
            out[c] = table[c].map(lambda x: f"{x:.3f}")
        else:
            out[c] = table[c].map(lambda x: f"{x:.1%}")
    return out


def final_report(out_dir: str = "results") -> dict:
    """Run the main scenario and the robustness scenarios, print the tables and save them as CSV."""
    import os

    import matplotlib.pyplot as plt

    from src.clustering import choose_k
    from src.data import load_data, load_gold, split
    from src.plotting import BLUE, GREY, LIGHT, ORANGE, RED, savefig

    rets, bench, fx = load_data()
    gold = load_gold()
    k = choose_k(split(rets)[0])
    alarms = compute_alarms(rets, k)
    days = rets.index[rets.index > pd.Timestamp(TRAIN_END)]
    print(f"\n=== Final backtest: {days[0].date()} – {days[-1].date()}, {len(days)} days, k = {k} ===")
    print(f"  Thresholds (training only): PCA on > {alarms['thresholds']['pca'][0]:.4f}, "
          f"off <= {alarms['thresholds']['pca'][1]:.4f} | clustering on < {alarms['thresholds']['cluster'][0]:.4f}, "
          f"off >= {alarms['thresholds']['cluster'][1]:.4f}")

    os.makedirs(out_dir, exist_ok=True)
    main = run_final(rets, bench, k, alarms)
    tables = summary_tables(main, fx)
    for name, t in tables.items():
        print(f"\n  --- {name} (main scenario: cash at 0%, slippage {SLIPPAGE_BPS} bp + commission {COST_BPS} bp) ---")
        print(_pct(t).to_string())
        t.to_csv(os.path.join(out_dir, f"final_{name.lower()}.csv"), float_format="%.6f")

    rows = {}
    for label, kw in ([(f"slippage {s} bp", {"slippage_bps": s}) for s in (SLIPPAGE_BPS, *SLIPPAGE_ROBUST)]
                      + [("gold instead of cash", {"gold": gold}),
                         ("gold, traded one day later (post hoc)", {"gold": gold, "gold_one_day_late": True}),
                         (f"position cap {POSITION_CAP:.0%} (post hoc)", {"cap": POSITION_CAP}),
                         (f"position cap {POSITION_CAP_FIRST_RUN:.0%} (post hoc, first run)",
                          {"cap": POSITION_CAP_FIRST_RUN})]):
        res = main if label == f"slippage {SLIPPAGE_BPS} bp" else run_final(rets, bench, k, alarms, **kw)
        perf = pd.DataFrame({n: performance(res["returns"][n]) for n in PORTFOLIOS}).T
        for n in PORTFOLIOS:
            rows[(label, n)] = perf.loc[n]
    robust = pd.DataFrame(rows).T
    robust.index.names = ["Scenario", "Portfolio"]
    print("\n  --- Robustness (TRY) ---")
    print(_pct(robust).to_string())
    robust.to_csv(os.path.join(out_dir, "final_robustness.csv"), float_format="%.6f")

    act = pd.DataFrame({n: {"Days with alarm on (test)": float(alarm_state(alarms[n]).reindex(days).mean()),
                            "Alarm starts (test)": int((alarm_state(alarms[n]).reindex(days).astype(int)
                                                        .diff() == 1).sum())}
                        for n in ["pca", "cluster", "combined"]}).T
    print("\n  --- Alarm activity in the test period ---")
    shown = act.astype(object)
    shown.iloc[:, 0] = act.iloc[:, 0].map(lambda x: f"{x:.1%}")
    shown.iloc[:, 1] = act.iloc[:, 1].map(lambda x: f"{int(x)}")
    print(shown.to_string())
    act.to_csv(os.path.join(out_dir, "final_alarm_activity.csv"), float_format="%.6f")
    main["returns"].to_csv(os.path.join(out_dir, "final_daily_returns_try.csv"), float_format="%.8f")

    fig, ax = plt.subplots(figsize=(10, 4.5))
    colours = {XU: GREY, EW: LIGHT, CBN: BLUE, CB_PCA: RED, CB_CL: ORANGE, CB_OR: "#5b8c5a"}
    for n in PORTFOLIOS:
        ax.plot((1 + main["returns"][n]).cumprod(), color=colours[n], label=n, lw=1.3)
    ax.set_yscale("log")
    ax.set_title("Test period, TRY, after costs (log scale)")
    ax.legend(frameon=False, fontsize=8)
    savefig("final_wealth.png")
    return {"main": main, "tables": tables, "robustness": robust, "alarms": alarms, "activity": act}


if __name__ == "__main__":
    final_report()
