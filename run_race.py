"""Run the early-warning race (strategy_spec.md, section 10) and write docs/race_results.md.

    python run_race.py

Alarms are computed causally on the full sample with thresholds fitted on the
training period only. Training and test periods are scored separately.
"""

import pandas as pd

from src.alarm_cluster import cluster_alarm, fit_cluster_thresholds, rolling_silhouette
from src.alarm_pca import alarm_onsets, fit_pca_thresholds, pca_alarm, rolling_absorption_ratio
from src.clustering import choose_k
from src.config import AR_WINDOW, TRAIN_END
from src.data import load_data, split
from src.race import race

OUT = "docs/race_results.md"


def build_alarms(rets: pd.DataFrame, train: pd.DataFrame) -> dict:
    ar = rolling_absorption_ratio(rets, window=AR_WINDOW)
    pca_on, pca_off = fit_pca_thresholds(ar, train_end=TRAIN_END)
    pca = pca_alarm(ar, on=pca_on, off=pca_off)

    k = choose_k(train)
    sil = rolling_silhouette(rets, window=AR_WINDOW, k=k)
    cl_on, cl_off = fit_cluster_thresholds(sil, train_end=TRAIN_END)
    clus = cluster_alarm(sil, on=cl_on, off=cl_off)

    combined = (pca | clus).rename("combined_alarm")      # Kleene logic: True | NA = True
    params = {"k": k, "pca_on": pca_on, "pca_off": pca_off, "cluster_on": cl_on, "cluster_off": cl_off}
    return {"PCA": pca, "Clustering": clus, "Combined": combined}, params


def _markdown(df: pd.DataFrame) -> str:
    cols = [str(c) for c in df.columns]
    lines = ["| " + " | ".join(cols) + " |", "|" + "---|" * len(cols)]
    for row in df.itertuples(index=False):
        cells = []
        for v in row:
            if isinstance(v, pd.Timestamp):
                cells.append(v.date().isoformat())
            elif isinstance(v, float):
                cells.append("–" if pd.isna(v) else f"{v:g}")
            else:
                cells.append(str(v))
        lines.append("| " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main() -> None:
    rets, bench, fx = load_data()
    train, test = split(rets)
    alarms, params = build_alarms(rets, train)
    onsets = {name: list(alarm_onsets(a)) for name, a in alarms.items()}
    bench = bench.loc[rets.index]
    bench_usd = (bench - fx.loc[rets.index]).rename("XU100_USD")   # log return of XU100 in US dollars

    parts = [
        "# Early-warning race results",
        "",
        "Rules: [strategy_spec.md](strategy_spec.md), section 10. Produced by `python run_race.py` on the frozen data.",
        "",
        f"Fixed parameters: k = {params['k']}; PCA on > {params['pca_on']:.4f}, off <= {params['pca_off']:.4f}; "
        f"clustering on < {params['cluster_on']:.4f}, off >= {params['cluster_off']:.4f} (all from training data).",
    ]
    runs = [("Training (2015–2020)", train, bench), ("Test (2021–2026)", test, bench)]
    runs += [("Post-hoc, stress in US dollars: training (2015–2020)", train, bench_usd),
             ("Post-hoc, stress in US dollars: test (2021–2026)", test, bench_usd)]
    for label, frame, index_returns in runs:
        if label.startswith("Post-hoc") and "training" in label:
            parts += ["", "---", "",
                      "## Post-hoc exploratory analysis (not part of the pre-registered result)", "",
                      "Added on 2026-12-20, **after** we saw that the test period contains no crisis under the "
                      "main rule (XU100 in Turkish lira). Every rule is unchanged except that XU100 is measured in "
                      "US dollars. The specification agreed before the test results (strategy_spec.md) asked for "
                      "dollar results of portfolio performance only, not for a dollar stress definition, so these "
                      "numbers are post-hoc and exploratory and must be read with that in mind."]
        table, summary = race(onsets, index_returns, start=frame.index[0], end=frame.index[-1])
        print(f"\n=== {label}\n{table.to_string()}\n{summary.to_string()}")
        summary = summary.reset_index().rename(columns={"index": "alarm"})
        parts += ["", f"## {label}", "", "### Crises", "",
                  _markdown(table) if len(table) else "No crisis in this period.",
                  "", "### Summary", "", _markdown(summary)]
        starts = {n: [d.date().isoformat() for d in o if frame.index[0] <= d <= frame.index[-1]]
                  for n, o in onsets.items()}
        parts += ["", "### Alarm starts", ""] + [f"- **{n}:** {', '.join(d) or 'none'}" for n, d in starts.items()]

    with open(OUT, "w", encoding="utf-8") as f:
        f.write("\n".join(parts) + "\n")
    print(f"\nWrote {OUT}")


if __name__ == "__main__":
    main()
