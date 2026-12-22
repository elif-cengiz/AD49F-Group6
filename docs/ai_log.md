# Claude Code usage log

One entry per meaningful session. The "we audited the tool" moment in the presentation is chosen from here.

## Template

### [Date] — [Member] — [Topic]
- **Prompt:** (copy it exactly)
- **What Claude produced:** (file/function name, commit hash)
- **How we verified it:** (which test, which manual check)
- **Bug caught / fix:** (if any; screenshot: docs/img/...)
- **Lesson:** (one sentence)

## Entries

### 2026-10-07 — Preparation — Benchmark alignment bug
- **Prompt:** "Write a sanity test checking that the correlation between PC scores and XU100 is above 0.8."
- **What Claude produced:** tests/test_pca.py::test_pc1_is_market_factor
- **How we verified it:** The test FAILED on its first run. Cause: the XU100 return was differenced after the
  prices were aligned to the return dates, so the first day stayed NaN and np.corrcoef returned NaN.
  pandas .corr() silently skips NaN, so the demo output looked fine.
- **Bug caught / fix:** Align to the BIST calendar first, then take differences (src/data.py, load_data).
- **Lesson:** Silent NaNs are the most dangerous bugs; output that "looks right" is not enough.

### 2026-10-09 — Elif — First run on real data: two data problems
- **Prompt:** "Here is the output of `python grup6_demo.py --act all` on real data. What looks wrong?"
- **What Claude produced:** `outside_price_limit()` and `_download_close()` in src/data.py; a new test in tests/test_data.py
- **How we verified it:** ACT 0 reported 24 "impossible" days in ADJUSTED returns (should be 0). All were about -0.105,
  e.g. 19–21 March 2025 (a market-wide sell-off with many stocks limit-down). A -10% move is log(0.9) = -0.105 in log
  returns, but the check used |r| > log(1.11) = 0.104, so genuine limit-down days were flagged. Separately, ASELS failed
  to download ("database is locked", a yfinance threading issue) and was silently dropped, leaving 19 stocks.
- **Bug caught / fix:** Asymmetric limits in log space [log(0.89), log(1.11)]; download without threads and retry
  empty tickers one by one. New test: a -10% day is not flagged, a halving price is.
- **After the fix:** 0 days beyond the limit in both adjusted and "unadjusted" prices. Yahoo's unadjusted close is
  already adjusted for bonus issues, so the bonus-issue trap does not appear in Yahoo data (it does in raw exchange data).
- **Lesson:** A ±10% rule is not ±0.10 in log returns. And a warning that drops a stock changes every result after it.
### 2026-10-25 — Elif — Claude Code summary of src/pca.py
- **Prompt:** "Explain in 5 sentences what src/pca.py does. Do not change any files."
- **What Claude produced:** A summary of `fit_pca`, the helper functions and `act1` (Claude Code in VS Code, read-only).
- **How we verified it:** Compared each claim with the code line by line. Almost everything was correct.
- **Bug caught / fix:** Claude said `fit_pca` "uses only the training data". In fact `fit_pca` fits whatever it is given; the training-only guarantee comes from `act1` (which passes `split(rets)[0]`) and from the test `test_fit_ignores_test_period`. `act1` even passes the full sample on purpose for the leakage check.
- **Lesson:** An AI summary can state a guarantee that the code does not enforce by itself; check where the guarantee really comes from.

### 2026-12-17 — Ahmet — Clustering and rolling silhouette alarm

- **Task:** Build and verify a close-dated clustering alarm, calibrate on training observations, and document the research and integration limits.
- **AI-assisted work:** Codex helped implement `src/alarm_cluster.py`, the targeted `ValueError` subclass in `src/clustering.py`, and the deterministic tests in `tests/test_alarm_cluster.py`. The review traced existing callers and checked the rolling slice, calibration boundary, and timing contract.
- **Numerical checks:** During the portfolio review, a scripted reference check used NumPy correlation distances and a small portfolio with expected weights `[0.30, 0.20, 0.50]`. The deterministic hand-worked portfolio fixture reproduced `[1/3, 1/6, 1/4, 1/4]`. The hand-worked alarm fixture used interpolation rank `(5 - 1) * 0.10 = 0.4`, giving `0.14`, and the code returned `[True, False, False, pd.NA]` for scores `[0.10, 0.14, 0.20, NaN]`. These were scripted comparisons with expected values.
- **Test results:** The complete synthetic runner passed 54 of 54 tests, including 17 clustering and 17 alarm tests. The frozen-data smoke test verified both manifest hashes, selected provisional `k=2` on training returns, and yielded 1,386 valid rolling scores, 119 warm-up dates, and zero invalid full windows. The fitted training threshold was 0.114099 with 139 flagged training dates. Local historical CSV hashes matched their originals.
- **Limits:** The training alarm rate follows from the fitted quantile. The window and quantile need team approval, equal cluster capital can concentrate the portfolio, and the fixed universe and previously reviewed dates limit later out-of-sample interpretation. The 2021–2026 strategy test period was unevaluated in this work.

### 2026-12-18 — Ahmet — Clustering hysteresis aligned with PCA

- **AI-assisted work:** Codex compared the PCA and clustering interfaces, implemented training-only on/off calibration and the clustering state machine, and added deterministic onset and compatibility tests. The legacy single-threshold call still works.
- **Verification:** Both runners passed 72 tests before editing and 80 afterward, with zero failures or skips. Each ran all six frozen-data tests with the CSVs present, and the frozen manifest hashes matched before and after. The hand-worked sequence matched both the nullable Boolean outputs and zero-based onset positions 2 and 8.
- **Training check:** The frozen 2015–2020 slice yielded `k=2`, 1,386 valid 120-observation scores, an opening threshold of 0.114098686, and a closing threshold of 0.139847815. There were 11 episodes and 413 active observations (29.80% of valid scores). The methodology lists all episode dates and durations.
- **Limits:** The diagnostics use parameters fitted on the same training period and provide no predictive claim. The strategy test period was unevaluated. Before the backtest, both alarms need the same test-boundary initialization convention.
### 2026-12-18 — Elif — PCA absorption-ratio alarm

- **Task:** Build the "PCA eye": a close-dated absorption-ratio alarm with the same interface as the clustering alarm.
- **Prompt:** "Write src/alarm_pca.py with our agreed parameters (covariance, first 4 components, 120-day window, on above the training 90th percentile, off at the training median) and deterministic tests."
- **What Claude produced:** `rolling_absorption_ratio`, `fit_pca_thresholds`, `pca_alarm` (with hysteresis) and `alarm_onsets` in src/alarm_pca.py, and 9 tests in tests/test_alarm_pca.py.
- **How we verified it:** On the training data the new ratio matches the presentation's `absorption_ratio` helper in src/backtest.py exactly. One test compares a window with a hand eigenvalue computation, another checks that changing future returns does not change past values. The full runner passed 72 of 72 tests.
- **Training-only check:** Thresholds on = 0.7321 and off = 0.6757 from 1,386 valid training scores. The alarm started 3 times in training (2015-11-11, 2016-11-03, 2020-03-12) and did not start during the August 2018 currency crisis. The 2021–2026 test period was not evaluated.
- **Lesson:** Hysteresis (on above the 90th percentile, off at the median) keeps the alarm from switching every day when the ratio hovers near one threshold.
### 2026-12-18 — Elif — Early-warning race

- **Task:** Implement the race rules of strategy_spec.md section 10 (stress days, crises, start of the fall, early/late/missed, false and undetermined alarms).
- **What Claude produced:** src/race.py and 8 deterministic tests in tests/test_race.py.
- **How we verified it:** Hand-built price paths check the exact 15% edge (a fall of exactly 15% is not stress), the 60-day edge (60 days early counts, 61 does not), merging of close crises and the tie rule for the start of the fall. Two fixture mistakes in the first draft were caught by the tests and fixed. The full runner passed 80 of 80 tests.
- **Training-only check:** One crisis in 2015–2020 (Covid: fall from 2020-02-17, first stress day 2020-03-10); all three alarms missed it. August 2018 is not a stress period under the TRY definition. The test period was not evaluated.
- **Review fix (2026-12-20):** A teammate found that one alarm start could be both an early warning and a false alarm, and that starts outside a period could be scored in it. Alarm starts are now scored with the same window as crises (warned / false / undetermined, 80 days of data needed to call a start false), and each period only sees its own alarms and crises. Two edge-case tests were added; 82 of 82 tests pass.
### 2026-12-22 — Elif — Report language review and assembly

- **Language review (2026-12-21):** Asked Gemini to review only the English and clarity of Elif's report sections (1, 3, 7). Accepted 16 of 17 wording suggestions (one adapted); kept "alarm start" as the defined term. No numbers or labels were changed.
- **Report assembly (2026-12-22):** Claude assembled the three authors' sections into one PDF (docs/AD49F_Group6_Final_Report.pdf), rebuilt Berke's tables from results/final_trading.csv, added Figure 1 (python -m src.backtest at v2-final; the result CSVs were reproduced unchanged) and drafted the summary, reproducibility note and contribution table.
- **Final check (2026-12-22):** Gemini reviewed the assembled report for inconsistencies and overclaims. Four valid issues were fixed (gold timing wording, the 20% cap reference, the "fixed in advance" wording for later additions, and the PCA shock dates); the other points were PDF-reading errors or rounding.
