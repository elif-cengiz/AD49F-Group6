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
