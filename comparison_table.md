# Consolidated Comparison: Paper Existing Methodology vs Our System

This table consolidates every plotted mean comparing the Springer paper baseline (*Existing Methodology*, Table 1) against our frozen balanced test split results and DQN routing evaluation results.

> **Note on Paper Baseline:** Values for *Paper Existing Methodology* are the named constants declared from Table 1 of the paper. Paper *Proposed Methodology* numbers are explicitly omitted as requested.

| Category | Metric | Paper Existing Methodology | Our Baseline (Layer-1 / Greedy Router) | Our Proposed (CNN-LSTM / DQN Agent) | Scope / Definition Notes |
|:---|:---|:---:|:---:|:---:|:---|
| Detection | **Accuracy (%)** | 77.70 | 74.58 | **86.09** | Balanced test split (180 vehicles, 12,602 windows) |
| Detection | **Precision (%)** | 48.80 | 95.34 | **86.97** | Balanced test split |
| Detection | **Recall (%)** | 60.30 | 54.93 | **86.88** | Balanced test split |
| Detection | **F1-Score (%)** | 58.60 | 69.70 | **86.93** | Balanced test split |
| Detection | **False Positive Rate (FPR, %)** | 20.50 | 3.05 | **14.81** | FP / (FP + TN) on test split |
| Detection | **False Negative Rate (FNR, %)** | 39.10 | 45.07 | **13.12** | FN / (FN + TP) on test split |
| Routing | **Delivery Success Rate (%) [PDR]** | 57.80 | 99.80 | **98.80** | Evaluated on 500 held-out journeys |
| Routing | **Blacklist Avoidance Rate (%) [BAR]** | 97.05 | 96.30 | **98.61** | 1.0 - (blacklisted_hops / total_hops) |
| Routing | **Average End-to-End Delay (s)** | 0.0033 | 0.006397 | **0.003847** | Mean journey transmission delay |
| Routing | **Average Hop Count** | N/A | 2.38 | **1.44** | DQN terminates when neighbor is within range of destination |

---
### Key Observations:
1. **Sybil Detection:** Our CNN-LSTM achieves **86.09% Accuracy** and **86.93% F1-Score** on the balanced test split, surpassing the paper existing baseline (77.7% Acc, 58.6% F1).
2. **Error Rates:** CNN-LSTM lowers False Negative Rate from 39.1% to **13.12%** (a reduction of 25.98 percentage points), while keeping False Positive Rate at **14.81%** (lower than paper existing 20.5%).
3. **Routing Security:** Our DQN router achieves **98.61% Blacklist Avoidance Rate** compared to 96.30% for greedy routing and 97.05% for the paper baseline.
4. **Routing Comparability Caution:** As established in the accompanying investigation report, DQN evaluation journeys use an early termination condition when within transmission range of the destination, whereas baseline routing and paper routing require explicit delivery to the destination node.
