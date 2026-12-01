# Robustness by Segment on the Blind Test (Nov Task 19, #76)

Model: frozen tuned XGBoost (#71), scored once on the blind test (#72) · Policy frozen on validation in commit `e60f98c` · 85,430 transactions, 2,994 frauds (3.50%)

**Recall** here is the share of a segment's frauds flagged by the frozen **5% fraud-probability threshold**, applied to all transactions (overall: **65.1%**). The 5% expected-loss threshold is shown too (overall 57.4%); it favours large transactions by design. A segment is **flagged** when its recall is more than 10 points below the overall rate. Segments with fewer than 30 frauds are marked too small to judge. Overall AUPRC: 0.588.

**Flagged segments:** `ProductCD=W`, `DeviceType=missing`, `has_identity=0`.

Overlap: 99% of the 67,644 transactions in any flagged segment are in all of them (66,743 transactions, 1,255 frauds, recall 43.8%). So the flags largely describe **one group**, not separate problems: transactions in all flagged segments at once, where the model has the least information to go on.

## Product code

| Segment | Transactions | Frauds | Fraud rate | AUPRC | Recall, 5% probability | Recall, 5% expected loss | Note |
|---|---|---|---|---|---|---|---|
| W | 66,743 | 1,255 | 1.88% | 0.367 | 43.8% | 44.5% | **flagged** |
| C | 9,191 | 1,252 | 13.62% | 0.763 | 83.7% | 66.6% |  |
| R | 4,094 | 202 | 4.93% | 0.824 | 87.1% | 85.6% |  |
| S | 2,913 | 132 | 4.53% | 0.606 | 57.6% | 47.0% |  |
| H | 2,489 | 153 | 6.15% | 0.508 | 64.1% | 60.8% |  |

## Card network

| Segment | Transactions | Frauds | Fraud rate | AUPRC | Recall, 5% probability | Recall, 5% expected loss | Note |
|---|---|---|---|---|---|---|---|
| visa | 55,066 | 1,992 | 3.62% | 0.581 | 64.2% | 55.8% |  |
| mastercard | 27,923 | 893 | 3.20% | 0.616 | 67.7% | 60.5% |  |
| discover | 888 | 76 | 8.56% | 0.520 | 55.3% | 63.2% |  |
| american express | 809 | 18 | 2.22% | 0.418 | 61.1% | 55.6% | too small to judge |
| missing | 744 | 15 | 2.02% | 0.688 | 80.0% | 73.3% | too small to judge |

## Card type

| Segment | Transactions | Frauds | Fraud rate | AUPRC | Recall, 5% probability | Recall, 5% expected loss | Note |
|---|---|---|---|---|---|---|---|
| debit | 64,458 | 1,699 | 2.64% | 0.574 | 60.0% | 52.9% |  |
| credit | 20,229 | 1,280 | 6.33% | 0.614 | 71.6% | 63.4% |  |
| missing | 743 | 15 | 2.02% | 0.693 | 80.0% | 73.3% | too small to judge |

## Device type

| Segment | Transactions | Frauds | Fraud rate | AUPRC | Recall, 5% probability | Recall, 5% expected loss | Note |
|---|---|---|---|---|---|---|---|
| missing | 67,644 | 1,314 | 1.94% | 0.375 | 44.4% | 44.7% | **flagged** |
| desktop | 10,210 | 777 | 7.61% | 0.784 | 85.2% | 72.7% |  |
| mobile | 7,576 | 903 | 11.92% | 0.711 | 77.9% | 62.9% |  |

## Has identity record

| Segment | Transactions | Frauds | Fraud rate | AUPRC | Recall, 5% probability | Recall, 5% expected loss | Note |
|---|---|---|---|---|---|---|---|
| 0 | 67,169 | 1,279 | 1.90% | 0.374 | 44.6% | 45.2% | **flagged** |
| 1 | 18,261 | 1,715 | 9.39% | 0.737 | 80.3% | 66.6% |  |

## Amount band

| Segment | Transactions | Frauds | Fraud rate | AUPRC | Recall, 5% probability | Recall, 5% expected loss | Note |
|---|---|---|---|---|---|---|---|
| under $25 | 6,389 | 534 | 8.36% | 0.722 | 79.2% | 51.1% |  |
| $25 to $100 | 44,132 | 1,284 | 2.91% | 0.591 | 61.9% | 51.7% |  |
| $100 to $250 | 25,751 | 698 | 2.71% | 0.510 | 60.0% | 57.6% |  |
| $250 to $500 | 5,539 | 262 | 4.73% | 0.603 | 63.0% | 72.9% |  |
| $500 and up | 3,619 | 216 | 5.97% | 0.456 | 67.6% | 88.0% |  |

## Where the primary policy misses fraud (Task 18, #50)

Primary policy: 1% budget, expected loss at or above the frozen threshold. It misses 2,487 of 2,994 frauds, worth $255,571.

| Segment | Missed frauds | Share of missed frauds | Missed fraud dollars | Share of missed dollars |
|---|---|---|---|---|
| Product code: W | 1,058 | 42.5% | $186,201 | 72.9% |
| Product code: C | 1,128 | 45.4% | $42,865 | 16.8% |
| Product code: R | 62 | 2.5% | $9,475 | 3.7% |
| Product code: S | 132 | 5.3% | $5,945 | 2.3% |
| Product code: H | 107 | 4.3% | $11,085 | 4.3% |
| Has identity record: 0 | 1,074 | 43.2% | $187,622 | 73.4% |
| Has identity record: 1 | 1,413 | 56.8% | $67,949 | 26.6% |
| Amount band: under $25 | 534 | 21.5% | $7,849 | 3.1% |
| Amount band: $25 to $100 | 1,267 | 50.9% | $66,422 | 26.0% |
| Amount band: $100 to $250 | 488 | 19.6% | $68,343 | 26.7% |
| Amount band: $250 to $500 | 120 | 4.8% | $41,275 | 16.1% |
| Amount band: $500 and up | 78 | 3.1% | $71,682 | 28.0% |

## Caveats

- One blind month. Small segments carry wide uncertainty even above the 30-fraud cut-off.
- Segments overlap (a transaction is in one segment of each table), so the tables are not independent.
- The expected-loss policy deliberately trades small frauds for large ones, so low recall on small amounts under that policy is expected, not a defect.

## Files

- `scripts/robustness_by_segment_task19.py` (reads the saved scores; never scores)
- `results/robustness_task19.json`
