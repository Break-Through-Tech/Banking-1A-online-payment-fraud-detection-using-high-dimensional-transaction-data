# Task #20: Drift Recheck

## Objective
Recheck model performance and feature distribution stability between the first half and second half of the transaction data.

## 1. Population Stability / Feature Drift
The existing drift analysis shows that several features have distribution shifts over time.

The largest population stability indices include:
- `id_31`: 2.57
- `id_13`: 2.31
- `V145`: 1.23
- `V150`: 1.19
- `V159`: 1.17
- `V144`: 1.14
- `V152`: 1.14
- `V151`: 0.90
- `id_30`: 0.86
- `id_38`: 0.82

The drift plot uses 0.25 as the reference threshold for a large distribution shift. Several features exceed this threshold, indicating that their distributions change substantially over time.

## 2. Threshold Stability: Probability Ranking

Performance was compared between the first half and second half of the data at 1% and 5% review rates.

| Period | Review Rate | Precision | Recall | Fraud Dollar Share |
|---|---:|---:|---:|---:|
| First half | 1% | 0.9836 | 0.2786 | 0.2123 |
| First half | 5% | 0.5331 | 0.7540 | 0.7563 |
| Second half | 1% | 0.9108 | 0.2812 | 0.2185 |
| Second half | 5% | 0.4297 | 0.6623 | 0.6473 |

At the 1% review rate, recall remained relatively stable, but precision decreased in the second half. At the 5% review rate, both precision and recall decreased in the second half, along with the fraud dollar share captured.

## 3. Expected-Loss Ranking

The expected-loss ranking was also evaluated across the two time periods.

| Period | Review Rate | Threshold | Precision | Recall | Fraud Dollar Share |
|---|---:|---:|---:|---:|
| First half | 1% | 107.20 | 0.6995 | 0.1981 | 0.5176 |
| First half | 5% | 22.93 | 0.4918 | 0.6955 | 0.8254 |
| Second half | 1% | 105.93 | 0.5939 | 0.1833 | 0.4279 |
| Second half | 5% | 22.09 | 0.3728 | 0.5746 | 0.7052 |

Expected-loss ranking captured a larger share of fraud dollars than probability ranking, particularly at the 5% review rate. However, its performance also declined in the second half.

## 4. Conclusion

The drift recheck indicates that model performance is not completely stable over time. Several features show substantial distribution shifts, and performance metrics decrease in the second half, particularly at the 5% review rate.

Expected-loss ranking captures more fraud dollars than probability ranking, supporting its use when the objective is to prioritize transactions based on financial loss.

These results suggest that monitoring by time period and feature segment is important. The model should be evaluated regularly for drift and performance degradation before deployment.

