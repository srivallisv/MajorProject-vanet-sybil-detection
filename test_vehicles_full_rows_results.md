# Natural-Ratio Holdout Evaluation Results

## 1. Split & Evaluation Configuration
- **Source Data**: Full simulation runs (`joined_seed0.csv` to `joined_seed31.csv`)
- **Evaluation Split**: 180 held-out physical vehicles from 70/15/15 physical vehicle split (Seed 42)
- **Data Leakage Proof**: Zero vehicle overlap with 70% training split (837 vehicles) or 15% validation split (181 vehicles)
- **Class Distribution**: Natural, un-subsampled ratio (6,078 Genuine rows / 7,379 Sybil rows)
- **Total Evaluated Windows (W=7)**: 13,457

---

## 2. Overall Performance Metrics
| Metric | Layer-1 Baseline (Raw Values) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Accuracy** | 75.06% | **86.64%** |
| **Precision** | 95.89% | **88.05%** |
| **Recall** | 56.96% | **87.51%** |
| **F1-Score** | 71.47% | **87.78%** |
| **ROC-AUC** | 0.8536 | **0.9400** |
| **PR-AUC** | 0.9021 | **0.9615** |

### Confusion Matrices
**Layer-1 Baseline (Raw):**
```
[[5898  180]
 [3176 4203]]
```

**CNN-LSTM Hybrid ($T^* = 0.27$):**
```
[[5202  876]
 [ 922 6457]]
```

---

## 3. Per-Attack-Profile Recall Table
| Attack Profile   |   Total Windows |   Detected Sybil |   Recall (%) |
|:-----------------|----------------:|-----------------:|-------------:|
| FullAttacker     |            2454 |             2423 |        98.74 |
| IrregularBeacon  |            1915 |             1864 |        97.34 |
| MultiPseudonym   |            1490 |             1018 |        68.32 |
| PositionJumper   |            1141 |              847 |        74.23 |
| VDFShortcutter   |             379 |              305 |        80.47 |

---

## 4. Per-Density Performance Table (N = 50 to 300)
|   Density (N) |   Windows |   Accuracy (%) |   Precision (%) |   Recall (%) |   F1-Score (%) |
|--------------:|----------:|---------------:|----------------:|-------------:|---------------:|
|            50 |      2240 |          76.96 |           90.1  |        71.14 |          79.51 |
|           100 |      2914 |          84.45 |           83.77 |        91.56 |          87.49 |
|           150 |      1016 |          94.69 |           92.99 |        97.18 |          95.04 |
|           200 |      2204 |          89.93 |           86.26 |        96.11 |          90.92 |
|           250 |      3295 |          89.53 |           91.06 |        91.3  |          91.18 |
|           300 |      1788 |          88.37 |           87.15 |        76.71 |          81.59 |
