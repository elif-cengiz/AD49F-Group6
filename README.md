# AD49F Group 6 — Diversification and stress alarms in BIST equities

Boğaziçi University · AD 49F, Data and Decisions

Do 20 BIST stocks provide 20 independent sources of risk? We use PCA and hierarchical clustering to study how diversification changes over time. We then ask whether either method warns before market stress and whether reducing equity exposure improves a cluster-balanced portfolio after trading costs.

## Method

Monthly cluster-balanced targets use the 250 trading observations before each rebalance. The method applies average linkage to Pearson correlation distance, `sqrt((1 - correlation) / 2)`. Training-only silhouette selection over `k = 2–8` chose `k = 2`. Each realized cluster receives equal capital, allocated by inverse sample volatility within the cluster.

Both alarms use 120-observation windows through the current close and training-only thresholds:

| Alarm | Measure | Turns on | Turns off |
| --- | --- | --- | --- |
| PCA | Fraction of covariance variance explained by the first four components | Above the training 90th percentile | At or below the training median |
| Clustering | Mean silhouette of the fixed-`k` partition fitted in each window | Below the training 10th percentile | At or above the training median |

Between thresholds each alarm retains its state. The combined signal uses OR, and an unavailable signal retains the last valid exposure state. The main simulation holds 100% equity when the alarm is off and targets 50% equity and 50% TRY cash at zero nominal return when it is on.

The backtest compares six portfolios:

1. BIST 100 (XU100) buy-and-hold.
2. Equal-weight equities.
3. Cluster-balanced equities without alarms.
4. Cluster-balanced equities with the PCA alarm.
5. Cluster-balanced equities with the clustering alarm.
6. Cluster-balanced equities with the combined alarm.

A decision at close `t` can trade at close `t+1`. The new holdings first earn the return ending at close `t+2`. All portfolios start in cash and pay for the first allocation. Commission is 10 bp per side on traded notional, plus 10 bp baseline slippage. The simulation nets monthly and alarm trades that share a fill date. Portfolio performance is reported in TRY and USD. The original early-warning test defines stress using XU100 in TRY. See the [approved strategy](docs/strategy_spec.md), [decision log](docs/decisions.md), and [final results](docs/results.md).

## Frozen data and split

The two extended CSVs in `data/` are Yahoo Finance snapshots downloaded on 2026-12-16 with yfinance 1.8.0. They cover 2015-01-01 to 2026-10-01. The adjusted file contains the 20 fixed BIST equities, XU100, USD/TRY, and COMEX gold futures. The unadjusted file contains the equity closes. The [manifest](data/manifest.json) records both SHA-256 checksums.

`src.data.load_data()` cleans adjusted closes and aligns daily log returns to BIST trading dates. `load_gold()` separately returns gold in TRY for robustness analysis. The cleaned dataset contains **2,941** observations:

| Sample | Actual return dates | Observations |
| --- | --- | ---: |
| Training | 2015-01-05 to 2020-12-31 | 1,505 |
| Test | 2021-01-04 to 2026-10-01 | 1,436 |

The stock universe is fixed, and some later dates were examined in the earlier presentation. Both limit the interpretation of the final test results.

## Installation and execution

From the repository root, create a virtual environment and install dependencies:

```bash
python -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
```

On Windows PowerShell, run `& .\.venv\Scripts\Activate.ps1` instead of `source`, or use `.\.venv\Scripts\python.exe` in place of `python`. The verification environment used Python 3.13.14.

Check that both extended CSVs and the manifest are present before running the analysis. The loader can download a new snapshot when its cache is missing. With the frozen files present, analysis runs offline.

```bash
python -m src.backtest    # Regenerates results/final_*.csv and figs/final_wealth.png
python run_race.py        # Regenerates docs/race_results.md
python -m pytest tests/   # Complete suite, including frozen-data checks
python tests/run_all.py   # Standalone test runner
```

The published presentation can still be reproduced from [the `v1-results` tag](https://github.com/elif-cengiz/AD49F-Group6/tree/v1-results). Its results remain available via `git show v1-results:docs/results.md`.

## Repository structure

| Path | Purpose |
| --- | --- |
| `src/config.py`, `src/data.py`, `data/` | Sample dates, universe, cleaning, and frozen input files |
| `src/pca.py`, `src/alarm_pca.py` | PCA analysis and the absorption-ratio alarm |
| `src/clustering.py`, `src/alarm_cluster.py` | Hierarchical clustering, portfolio weights, and the rolling silhouette alarm |
| `src/backtest.py`, `src/risk.py` | Six-portfolio simulation, execution, costs, and performance metrics |
| `run_race.py`, `src/race.py` | Original TRY warning comparison and exploratory USD comparison |
| `results/`, `docs/`, `tests/` | Published CSV outputs, specifications and findings, and verification tests |

## Team and AI use

| Member | Contributions |
| --- | --- |
| Elif Sude Cengiz | PCA analysis and alarm, strategy specification, and early-warning evaluation |
| Ahmet Sait Çevik | Clustering, cluster-balanced weights, silhouette alarm and hysteresis, and integration documentation |
| Berke Maraşlı | Extended frozen dataset and cleaning, six-portfolio backtest, trading costs, and performance and robustness outputs |

The team used Claude Code and OpenAI Codex for coding, tests, debugging, review, and documentation. The [AI usage log](docs/ai_log.md) records what the tools produced, the team's checks, and mistakes found during verification.
