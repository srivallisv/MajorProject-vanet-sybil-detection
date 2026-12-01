# Unseen Vehicle Natural-Ratio Holdout & 50/50 Mix Results

## 1. Experimental Scope & Limitation
- **Unseen Vehicle Definition**: Evaluates all physical vehicles in `joined_seed0.csv` to `joined_seed31.csv` whose `(seed_id, gt_vehicle_uid)` is **NOT** among the 1,198 vehicles in the 80k dataset.
- **Data Leakage Proof**: Zero vehicle overlap with `vanet_dataset_80k_sidecar.csv` (Assertion: `len(intersection) == 0`).
- **Simulation Environment Limitation**: *Note that these vehicles come from the same 32 simulation runs as the training vehicles (same traffic seeds and network geometries), but represent completely distinct, previously unseen physical vehicles and pseudonym trajectories.*
- **Unseen Physical Vehicles**: 13,143 (Genuine: 10,546, Sybil: 2,597)
- **Total Evaluated Windows (W=7)**: 833,912 (Genuine: 506,885 [60.78%], Sybil: 327,027 [39.22%])

---

## 2. Table 1: Unseen Vehicles Under Natural Ratio (Full Observations)
| Metric | Layer-1 Baseline (Raw $SS > T_{ss}$) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Accuracy** | 72.49% | **81.87%** |
| **Precision** | 79.31% | **73.62%** |
| **Recall** | 40.39% | **83.81%** |
| **F1-Score** | 53.52% | **78.38%** |
| **ROC-AUC** | 0.7097 | **0.8939** |
| **PR-AUC** | 0.6694 | **0.8973** |

### Confusion Matrices (Natural Ratio)
**Layer-1 Baseline (Raw Values):**
```
[[472419  34466]
 [194949 132078]]
```

**CNN-LSTM Hybrid ($T^* = 0.27$):**
```
[[408673  98212]
 [ 52949 274078]]
```

---

## 3. Table 2: Controlled 50/50 Mix (Genuine Windows Subsampled)
*Genuine windows subsampled to 327,027 to match Sybil window count, isolating the effect of unseen vehicles from class prevalence.*

| Metric | Layer-1 Baseline (Raw $SS > T_{ss}$) | CNN-LSTM Hybrid ($T^* = 0.27$) |
|---|---|---|
| **Accuracy** | 66.80% | **82.23%** |
| **Precision** | 85.61% | **81.24%** |
| **Recall** | 40.39% | **83.81%** |
| **F1-Score** | 54.88% | **82.51%** |
| **ROC-AUC** | 0.7097 | **0.8940** |
| **PR-AUC** | 0.7471 | **0.9228** |

### Confusion Matrices (50/50 Mix)
**Layer-1 Baseline (Raw Values):**
```
[[304827  22200]
 [194949 132078]]
```

**CNN-LSTM Hybrid ($T^* = 0.27$):**
```
[[263756  63271]
 [ 52949 274078]]
```

---

## 4. Per-Attack-Profile Recall Table (Unseen Natural Holdout)
| Attack Profile   |   Total Windows |   Layer-1 Recall (%) |   CNN-LSTM Recall (%) |
|:-----------------|----------------:|---------------------:|----------------------:|
| FullAttacker     |           80801 |                68.94 |                 97.44 |
| IrregularBeacon  |           67803 |                70.68 |                 96.12 |
| MultiPseudonym   |           77015 |                13.05 |                 70.23 |
| PositionJumper   |           52404 |                25.88 |                 72.21 |
| VDFShortcutter   |           49004 |                 9.86 |                 78.04 |

---

## 5. Per-Density Performance Table (Unseen Natural Holdout, N = 50 to 300)
|   Density (N) |   Windows |   L1 Acc (%) |   L1 F1 (%) |   CNN Acc (%) |   CNN Prec (%) |   CNN Rec (%) |   CNN F1 (%) |
|--------------:|----------:|-------------:|------------:|--------------:|---------------:|--------------:|-------------:|
|            50 |     29792 |        77.96 |       59.12 |         78.59 |          61.05 |         79.77 |        69.17 |
|           100 |     79871 |        77.99 |       49.77 |         81.33 |          62.58 |         83.94 |        71.7  |
|           150 |    110396 |        72.3  |       42.06 |         81.93 |          71.22 |         80.99 |        75.79 |
|           200 |    160371 |        72.93 |       56.53 |         81.71 |          75.02 |         82.34 |        78.51 |
|           250 |    208297 |        71.8  |       57.93 |         83.94 |          78.72 |         85.94 |        82.17 |
|           300 |    245185 |        70.41 |       51.72 |         80.78 |          73.5  |         84.26 |        78.51 |
