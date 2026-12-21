# Early-warning race results

Rules: [strategy_spec.md](strategy_spec.md), section 10. Produced by `python run_race.py` on the frozen data.

Fixed parameters: k = 2; PCA on > 0.7321, off <= 0.6757; clustering on < 0.1141, off >= 0.1398 (all from training data).

## Training (2015–2020)

### Crises

| fall_start | first_stress | last_stress | stress_days | PCA | Clustering | Combined |
|---|---|---|---|---|---|---|
| 2020-02-17 | 2020-03-10 | 2020-04-06 | 19 | missed | missed | missed |

### Summary

| alarm | crises | early | late | missed | mean_lead_days | alarm_starts | warned | false_alarms | undetermined |
|---|---|---|---|---|---|---|---|---|---|
| PCA | 1 | 0 | 0 | 1 | – | 3 | 1 | 2 | 0 |
| Clustering | 1 | 0 | 0 | 1 | – | 11 | 0 | 11 | 0 |
| Combined | 1 | 0 | 0 | 1 | – | 12 | 1 | 11 | 0 |

### Alarm starts

- **PCA:** 2015-11-11, 2016-11-03, 2020-03-12
- **Clustering:** 2015-06-29, 2015-09-07, 2015-11-27, 2016-07-13, 2016-12-09, 2017-07-05, 2017-09-08, 2018-02-05, 2018-08-17, 2018-08-29, 2018-11-29
- **Combined:** 2015-06-29, 2015-09-07, 2015-11-11, 2016-07-13, 2016-11-03, 2017-07-05, 2017-09-08, 2018-02-05, 2018-08-17, 2018-08-29, 2018-11-29, 2020-03-12

## Test (2021–2026)

### Crises

No crisis in this period.

### Summary

| alarm | crises | early | late | missed | mean_lead_days | alarm_starts | warned | false_alarms | undetermined |
|---|---|---|---|---|---|---|---|---|---|
| PCA | 0 | 0 | 0 | 0 | – | 4 | 0 | 4 | 0 |
| Clustering | 0 | 0 | 0 | 0 | – | 8 | 0 | 8 | 0 |
| Combined | 0 | 0 | 0 | 0 | – | 5 | 0 | 5 | 0 |

### Alarm starts

- **PCA:** 2021-03-22, 2021-12-21, 2023-01-25, 2025-03-19
- **Clustering:** 2021-11-15, 2022-12-15, 2023-05-10, 2023-08-10, 2024-02-20, 2024-03-01, 2024-04-26, 2024-05-20
- **Combined:** 2021-03-22, 2021-11-15, 2021-12-21, 2022-12-15, 2025-03-19

---

## Post-hoc exploratory analysis (not part of the pre-registered result)

Added on 2026-12-20, **after** we saw that the test period contains no crisis under the main rule (XU100 in Turkish lira). Every rule is unchanged except that XU100 is measured in US dollars. The specification agreed before the test results (strategy_spec.md) asked for dollar results of portfolio performance only, not for a dollar stress definition, so these numbers are post-hoc and exploratory and must be read with that in mind.

## Post-hoc, stress in US dollars: training (2015–2020)

### Crises

| fall_start | first_stress | last_stress | stress_days | PCA | Clustering | Combined |
|---|---|---|---|---|---|---|
| 2015-02-19 | 2015-03-13 | 2015-03-13 | 1 | missed | missed | missed |
| 2015-05-18 | 2015-06-15 | 2015-06-15 | 1 | missed | missed | missed |
| 2015-08-11 | 2015-09-07 | 2015-09-09 | 3 | missed | early, 30 d | early, 30 d |
| 2015-11-20 | 2015-12-11 | 2015-12-14 | 2 | early, 7 d | early, 51 d | early, 51 d |
| 2016-04-29 | 2016-05-18 | 2016-05-23 | 3 | missed | missed | missed |
| 2016-10-31 | 2016-11-24 | 2016-12-01 | 2 | late, 3 d after fall start | missed | late, 3 d after fall start |
| 2018-04-03 | 2018-05-03 | 2018-05-25 | 11 | missed | early, 41 d | early, 41 d |
| 2018-07-09 | 2018-08-06 | 2018-09-12 | 20 | missed | missed | missed |
| 2019-02-28 | 2019-03-28 | 2019-03-28 | 1 | missed | missed | missed |
| 2019-04-05 | 2019-05-07 | 2019-05-23 | 6 | missed | missed | missed |
| 2020-02-17 | 2020-03-10 | 2020-04-08 | 21 | missed | missed | missed |
| 2020-07-24 | 2020-08-06 | 2020-08-25 | 4 | missed | missed | missed |

### Summary

| alarm | crises | early | late | missed | mean_lead_days | alarm_starts | warned | false_alarms | undetermined |
|---|---|---|---|---|---|---|---|---|---|
| PCA | 12 | 1 | 1 | 10 | 7 | 3 | 3 | 0 | 0 |
| Clustering | 12 | 3 | 0 | 9 | 40.6667 | 11 | 6 | 5 | 0 |
| Combined | 12 | 3 | 1 | 8 | 40.6667 | 12 | 8 | 4 | 0 |

### Alarm starts

- **PCA:** 2015-11-11, 2016-11-03, 2020-03-12
- **Clustering:** 2015-06-29, 2015-09-07, 2015-11-27, 2016-07-13, 2016-12-09, 2017-07-05, 2017-09-08, 2018-02-05, 2018-08-17, 2018-08-29, 2018-11-29
- **Combined:** 2015-06-29, 2015-09-07, 2015-11-11, 2016-07-13, 2016-11-03, 2017-07-05, 2017-09-08, 2018-02-05, 2018-08-17, 2018-08-29, 2018-11-29, 2020-03-12

## Post-hoc, stress in US dollars: test (2021–2026)

### Crises

| fall_start | first_stress | last_stress | stress_days | PCA | Clustering | Combined |
|---|---|---|---|---|---|---|
| 2021-02-19 | 2021-03-19 | 2021-04-15 | 14 | missed | missed | missed |
| 2021-11-15 | 2021-11-30 | 2021-12-17 | 4 | missed | early, 0 d | early, 0 d |
| 2025-03-17 | 2025-04-14 | 2025-04-17 | 4 | late, 2 d after fall start | missed | late, 2 d after fall start |
| 2026-09-09 | 2026-09-30 | 2026-09-30 | 1 | missed | missed | missed |

### Summary

| alarm | crises | early | late | missed | mean_lead_days | alarm_starts | warned | false_alarms | undetermined |
|---|---|---|---|---|---|---|---|---|---|
| PCA | 4 | 0 | 1 | 3 | – | 4 | 2 | 2 | 0 |
| Clustering | 4 | 1 | 0 | 3 | 0 | 8 | 1 | 7 | 0 |
| Combined | 4 | 1 | 1 | 2 | 0 | 5 | 3 | 2 | 0 |

### Alarm starts

- **PCA:** 2021-03-22, 2021-12-21, 2023-01-25, 2025-03-19
- **Clustering:** 2021-11-15, 2022-12-15, 2023-05-10, 2023-08-10, 2024-02-20, 2024-03-01, 2024-04-26, 2024-05-20
- **Combined:** 2021-03-22, 2021-11-15, 2021-12-21, 2022-12-15, 2025-03-19
