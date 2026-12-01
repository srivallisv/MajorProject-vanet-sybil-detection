# Operating Point Sensitivity Analysis
> **Label:** Sensitivity analysis, not retuning.

This document reports the performance of the trained CNN-LSTM model across multiple operating thresholds $\tau \in \{0.27, 0.40, 0.50, 0.60\}$ on the unseen physical vehicle holdout set (13,143 physical vehicles, 833,912 sliding windows, $W=7$).

The primary operating threshold remains $T^* = 0.27$, which was tuned strictly on the validation split. This sensitivity analysis documents the operational trade-offs between precision, recall, and false-positive rate without any model retraining or hyperparameter retuning.

---

## 1. Window-Level and Vehicle-Level Sensitivity

**Vehicle Decision Rule:** A physical vehicle is flagged as Sybil if the share of its flagged windows $\ge 0.5$ ($\text{mean}(\text{window\_flag}) \ge 0.5$).

### Summary Performance Table

| Threshold ($\tau$) | Metric Tier | Precision | Recall | False-Positive Rate (FPR) | F1-Score |
|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.27** (Primary $T^*$) | **Window-Level** | 73.62% | 83.81% | 19.38% | 78.38% |
| | **Vehicle-Level** | 54.74% | 96.50% | 19.65% | 69.85% |
| **0.40** | **Window-Level** | 80.70% | 80.81% | 12.47% | 80.75% |
| | **Vehicle-Level** | 65.95% | 94.26% | 11.99% | 77.60% |
| **0.50** | **Window-Level** | 83.77% | 78.72% | 9.84% | 81.16% |
| | **Vehicle-Level** | 71.64% | 92.99% | 9.07% | 80.93% |
| **0.60** | **Window-Level** | 86.31% | 76.41% | 7.82% | 81.06% |
| | **Vehicle-Level** | 76.56% | 90.95% | 6.86% | 83.14% |

---

## 2. Detailed Counts & Confusion Matrices

### Window-Level Counts (Total Windows = 833,912: Genuine = 506,885, Sybil = 327,027)

| Threshold ($\tau$) | TP | FP | TN | FN | Window Precision | Window Recall | Window FPR | Window F1 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.27** | 274,078 | 98,212 | 408,673 | 52,949 | 0.736195 | 0.838090 | 0.193756 | 0.783845 |
| **0.40** | 264,275 | 63,215 | 443,670 | 62,752 | 0.806971 | 0.808114 | 0.124713 | 0.807542 |
| **0.50** | 257,435 | 49,891 | 456,994 | 69,592 | 0.837661 | 0.787198 | 0.098427 | 0.811646 |
| **0.60** | 249,891 | 39,653 | 467,232 | 77,136 | 0.863050 | 0.764130 | 0.078229 | 0.810583 |

### Vehicle-Level Counts (Total Vehicles = 13,143: Genuine = 10,546, Sybil = 2,597)

| Threshold ($\tau$) | TP | FP | TN | FN | Vehicle Precision | Vehicle Recall | Vehicle FPR | Vehicle F1 |
|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|:---:|
| **0.27** | 2,506 | 2,072 | 8,474 | 91 | 0.547401 | 0.964960 | 0.196473 | 0.698537 |
| **0.40** | 2,448 | 1,264 | 9,282 | 149 | 0.659483 | 0.942626 | 0.119856 | 0.776034 |
| **0.50** | 2,415 | 956 | 9,590 | 182 | 0.716405 | 0.929919 | 0.090650 | 0.809316 |
| **0.60** | 2,362 | 723 | 9,823 | 235 | 0.765640 | 0.909511 | 0.068557 | 0.831397 |

---

## 3. Analysis

1. **Security-First Stance ($T^* = 0.27$):**
   - The primary threshold $T^* = 0.27$ prioritizes catching malicious nodes, identifying **96.50%** of all Sybil physical vehicles (2,506 of 2,597), with only 91 missed across 13,143 unseen vehicles.
2. **False-Positive Suppression ($\tau = 0.40 - 0.60$):**
   - Raising the threshold to $\tau = 0.50$ reduces vehicle false alarms by over 53% (from 2,072 down to 956, vehicle FPR = 9.07%), while vehicle recall remains exceptional at **92.99%** (2,415 of 2,597 Sybil vehicles caught).
   - At $\tau = 0.60$, vehicle false alarms fall to 723 (vehicle FPR = 6.86%, precision = 76.56%), with vehicle recall holding at **90.95%**.

