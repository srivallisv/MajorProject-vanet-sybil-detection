# FINAL CONSOLIDATED PERFORMANCE RESULTS

This document consolidates every quoted numerical result across all evaluation tiers of the VANET Sybil Detection pipeline, with explicit source file traceability.

---

## 1. Main 50/50 Balanced Test Split (180 Held-Out Vehicles, 12,602 Windows)
**Source File:** `test_predictions.csv`, `training_results.md`

| Metric | Layer-1 Baseline (Raw $SS > T_{ss}$) | CNN-LSTM Hybrid ($T^* = 0.27$) | Paper Baseline |
|---|---|---|---|
| **Accuracy** | 74.58% | **86.09%** | 82.1% (L1: 73.5%) |
| **Precision** | 95.34% | **86.97%** | — |
| **Recall** | 54.93% | **86.88%** | — |
| **F1-Score** | 69.70% | **86.93%** | 69.3% (L1: 62.8%) |
| **ROC-AUC** | 0.8455 | **0.9359** | — |
| **PR-AUC** | 0.8908 | **0.9570** | — |

### 95% Bootstrap Confidence Intervals (1,000 Resamples over 180 Physical Vehicles, Seed=42)
**Source:** Computed from `test_predictions.csv` grouped by `(seed_id, gt_vehicle_uid)`

| Metric | Layer-1 Baseline (Raw Values) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Accuracy** | 74.41% [66.46%, 81.98%] | **85.99% [81.86%, 89.70%]** |
| **F1-Score** | 68.92% [54.01%, 79.60%] | **86.68% [81.13%, 90.95%]** |
| **ROC-AUC** | 0.8428 [0.7668, 0.9001] | **0.9350 [0.9000, 0.9626]** |

---

## 2. Unseen Physical Vehicles Under Natural Ratio (13,143 Vehicles, 833,912 Windows)
**Source File:** `unseen_predictions.csv`, `unseen_holdout_results.md`, `unseen_holdout_seed_counts.csv`  
*Scope: Physical vehicles in joined_seed0.csv ... joined_seed31.csv with zero representation in the 80k dataset (Assertion verified: 0 overlap).*

- **Total Unseen Physical Vehicles:** 13,143 (Genuine: 10,546, Sybil: 2,597)
- **Total Unseen Windows (W=7):** 833,912 (Genuine: 506,885 [60.78%], Sybil: 327,027 [39.22%])

| Metric | Layer-1 Baseline (Raw $SS > T_{ss}$) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Accuracy** | 72.49% | **81.87%** |
| **Precision** | 79.31% | **73.62%** |
| **Recall** | 40.39% | **83.81%** |
| **F1-Score** | 53.52% | **78.38%** |
| **ROC-AUC** | 0.7097 | **0.8939** |
| **PR-AUC** | 0.6694 | **0.8973** |

### 95% Bootstrap Confidence Intervals (1,000 Resamples over 13,143 Physical Vehicles, Seed=42)
**Source:** Computed from `unseen_predictions.csv` grouped by `(seed_id, gt_vehicle_uid)`

| Metric | Layer-1 Baseline (Raw Values) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Accuracy** | 72.50% [71.49%, 73.51%] | **81.87% [81.34%, 82.44%]** |
| **F1-Score** | 53.46% [51.49%, 55.54%] | **78.36% [77.43%, 79.21%]** |
| **ROC-AUC** | 0.7085 [0.6623, 0.7543] | **0.8932 [0.8700, 0.9154]** |

---

## 3. Vehicle-Level Detection on Unseen Set (13,143 Physical Vehicles)
**Decision Rule:** A physical vehicle is flagged as Sybil if the share of its flagged windows $\ge 0.5$ ($	ext{mean}(	ext{window\_flag}) \ge 0.5$).

| Metric | Layer-1 Baseline (Raw Values) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Vehicle Accuracy** | 82.08% | **83.54%** |
| **Vehicle Precision** | 59.15% | **54.74%** |
| **Vehicle Recall** | 30.11% | **96.50%** |
| **Vehicle F1-Score** | 39.91% | **69.85%** |

### Vehicle-Level Confusion Matrices
**Layer-1 Baseline:**
```
[[10006   540]
 [ 1815   782]]
```
*(Genuine [10,546]: 10,006 cleared, 540 false alarms; Sybil [2,597]: 782 detected, 1,815 missed)*

**CNN-LSTM Hybrid:**
```
[[8474 2072]
 [  91 2506]]
```
*(Genuine [10,546]: 8,474 cleared, 2,072 false alarms; Sybil [2,597]: 2,506 detected, 91 missed)*

---

## 4. Unseen Set Under Controlled 50/50 Mix (654,054 Windows)
**Source File:** `unseen_holdout_results.md`  
*Genuine windows subsampled to 327,027 to match Sybil window count.*

| Metric | Layer-1 Baseline (Raw Values) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Accuracy** | 66.80% | **82.23%** |
| **Precision** | 85.61% | **81.24%** |
| **Recall** | 40.39% | **83.81%** |
| **F1-Score** | 54.88% | **82.51%** |
| **ROC-AUC** | 0.7097 | **0.8940** |
| **PR-AUC** | 0.7471 | **0.9228** |

---

## 5. DQN Secure Dynamic Routing vs Greedy Baseline (500 Journeys)
**Source File:** `dqn_routing_eval.csv`, `dqn_routing_results.md`

| Metric | Baseline Router (Greedy Geographic) | DQN Agent (Ours) | Impact |
|---|---|---|---|
| **Average Reward per Journey** | 0.7086 | **0.8428** | +0.1342 |
| **Delivery Success Rate (%)** | 99.80% | **98.80%** | -1.00% |
| **Average Hop Count** | 2.38 | **1.44** | -0.94 hops |
| **Average E2E Delay (seconds)** | 0.006397s | **0.003847s** | -0.002550s |
| **Blacklist Avoidance Rate (%)** | 96.30% | **98.61%** | +2.31% |

- **Route Divergence Rate:** 99.80% of journeys
- **Security Benefit:** In 6.61% of diverged routes, DQN successfully avoided Sybil nodes selected by baseline.

---

## 6. Evaluation Limitation
*These 13,143 unseen vehicles originate from the same 32 simulation runs (identical network geometries, traffic seeds, and background traffic) as the training vehicles, but possess disjoint physical vehicle IDs, trajectory paths, and pseudonym rotation schedules.*
