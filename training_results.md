# CNN-LSTM Sybil Detection Training Results Summary

## Dataset & Split Configuration
- **Canonical Dataset**: `balanced_dataset_80k/vanet_dataset_80k.csv` (80000 rows)
- **Train Split**: 837 physical vehicles (55563 rows, 55563 windows)
- **Validation Split**: 181 physical vehicles (11835 rows, 11835 windows)
- **Test Split**: 180 physical vehicles (12602 rows, 12602 windows)
- **Imputation**: Training median $T_a = 1.0240$ with binary indicator feature `T_a_missing`
- **Encoding**: Lane ID (192 train categories), Direction ($\sin, \cos$)
- **Input Dimension**: 25 features, window length $W = 7$

## Training Parameters & Optimization
- **Epochs Run**: 16 (Early stopping on validation loss)
- **Tuned Validation Threshold**: $T^* = 0.27$ (optimized for $F_{1.5}$ on validation split: 0.8592)

## Test Split Performance Metrics
| Metric | Layer-1 Baseline (Raw Suspicion Score > Raw $T_{ss}$) | CNN-LSTM Hybrid ($T^* = 0.27$) | Paper Baseline |
|---|---|---|---|
| **Accuracy** | 74.58% | **86.09%** | 82.1% (L1: 73.5%) |
| **Precision** | 95.34% | **86.97%** | — |
| **Recall** | 54.93% | **86.88%** | — |
| **F1-Score** | 69.70% | **86.93%** | 69.3% (L1: 62.8%) |
| **ROC-AUC** | 0.8455 | **0.9359** | — |
| **PR-AUC** | 0.8908 | **0.9570** | — |

### Test Confusion Matrices
**Layer-1 Baseline (Raw Values):**
```
[[5713  180]
 [3024 3685]]
```
*(Row 0: Genuine, Row 1: Sybil; Col 0: Pred Genuine, Col 1: Pred Sybil)*

**CNN-LSTM Hybrid ($T^* = 0.27$):**
```
[[5020  873]
 [ 880 5829]]
```
*(Row 0: Genuine, Row 1: Sybil; Col 0: Pred Genuine, Col 1: Pred Sybil)*

## Per-Attack-Profile Recall Table
| Attack Profile | Total Test Windows | Detected Sybil | Recall (%) |
|---|---|---|---|
| FullAttacker | 2178 | 2147 | 98.58% |
| IrregularBeacon | 1665 | 1626 | 97.66% |
| MultiPseudonym | 1457 | 996 | 68.36% |
| PositionJumper | 1030 | 755 | 73.30% |
| VDFShortcutter | 379 | 305 | 80.47% |

## Per-Density Performance Table (N = 50 to 300)
| Density (N) | Windows | Accuracy (%) | Precision (%) | Recall (%) | F1-Score (%) |
|---|---|---|---|---|---|
| 50.0 | 2073.0 | 76.60% | 88.72% | 69.76% | 78.10% |
| 100.0 | 2752.0 | 83.54% | 82.24% | 90.69% | 86.26% |
| 150.0 | 1016.0 | 94.69% | 92.99% | 97.18% | 95.04% |
| 200.0 | 2169.0 | 90.36% | 86.16% | 96.97% | 91.24% |
| 250.0 | 2969.0 | 88.38% | 89.39% | 89.67% | 89.53% |
| 300.0 | 1623.0 | 87.25% | 87.31% | 76.71% | 81.67% |

## Blacklist Output Summary
- **Blacklisted Vehicle Entities**: 195
- **Output Files**: `blacklist_table.csv`, `examples/veins/blacklist_table.csv`
- **Trained Model**: `cnn_lstm_model.keras`
- **Fitted Scaler**: `scaler.joblib`
