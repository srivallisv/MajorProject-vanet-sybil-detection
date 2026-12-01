# Comparison Table: Springer Paper Baseline vs Proposed (Current Dataset)

Baseline values are read directly from the Springer ICCSI 2026 paper graphs (`paper_baseline_per_density.csv` and `paper_baseline_routing.csv`).
Proposed values are computed by script directly from the current frozen deliverables (`test_predictions.csv` at $T^*=0.27$ and Rule A routing evaluation on 500 journeys).

## 1. Detection Performance vs Vehicle Density (Node Count)

| Metric | Density | Baseline (paper, read from graphs) | Proposed (current dataset) | Difference (Proposed - Baseline) |
| :--- | :---: | :---: | :---: | :---: |
| Accuracy (%) | 50 | 82.50% | 76.60% | -5.90% |
| Accuracy (%) | 100 | 79.20% | 83.54% | +4.34% |
| Accuracy (%) | 150 | 75.80% | 94.69% | +18.89% |
| Accuracy (%) | 200 | 73.20% | 90.36% | +17.16% |
| Accuracy (%) | 250 | 71.30% | 88.38% | +17.08% |
| Accuracy (%) | 300 | 72.00% | 87.25% | +15.25% |
| Accuracy (%) | 350 | 72.90% | N/A (max density 300) | N/A |
| Precision (%) | 50 | 54.70% | 88.72% | +34.02% |
| Precision (%) | 100 | 50.90% | 82.24% | +31.34% |
| Precision (%) | 150 | 47.60% | 92.99% | +45.39% |
| Precision (%) | 200 | 44.10% | 86.16% | +42.06% |
| Precision (%) | 250 | 42.50% | 89.39% | +46.89% |
| Precision (%) | 300 | 43.30% | 87.31% | +44.01% |
| Precision (%) | 350 | 44.40% | N/A (max density 300) | N/A |
| Recall (%) | 50 | 48.30% | 69.76% | +21.46% |
| Recall (%) | 100 | 39.70% | 90.69% | +50.99% |
| Recall (%) | 150 | 67.60% | 97.18% | +29.58% |
| Recall (%) | 200 | 54.80% | 96.97% | +42.17% |
| Recall (%) | 250 | 71.60% | 89.67% | +18.07% |
| Recall (%) | 300 | 64.80% | 76.71% | +11.91% |
| Recall (%) | 350 | 60.80% | N/A (max density 300) | N/A |
| F1 Score (%) | 50 | 61.70% | 78.10% | +16.40% |
| F1 Score (%) | 100 | 58.60% | 86.26% | +27.66% |
| F1 Score (%) | 150 | 56.40% | 95.04% | +38.64% |
| F1 Score (%) | 200 | 52.30% | 91.24% | +38.94% |
| F1 Score (%) | 250 | 51.90% | 89.53% | +37.63% |
| F1 Score (%) | 300 | 53.90% | 81.67% | +27.77% |
| F1 Score (%) | 350 | 55.70% | N/A (max density 300) | N/A |
| False Positive Rate (%) | 50 | 15.10% | 13.21% | -1.89% |
| False Positive Rate (%) | 100 | 17.20% | 25.93% | +8.73% |
| False Positive Rate (%) | 150 | 20.20% | 8.06% | -12.14% |
| False Positive Rate (%) | 200 | 22.80% | 16.73% | -6.07% |
| False Positive Rate (%) | 250 | 24.60% | 13.22% | -11.38% |
| False Positive Rate (%) | 300 | 25.40% | 6.56% | -18.84% |
| False Negative Rate (%) | 50 | 35.60% | 30.24% | -5.36% |
| False Negative Rate (%) | 100 | 59.70% | 9.31% | -50.39% |
| False Negative Rate (%) | 150 | 28.70% | 2.82% | -25.88% |
| False Negative Rate (%) | 200 | 51.90% | 3.03% | -48.87% |
| False Negative Rate (%) | 250 | 28.80% | 10.33% | -18.47% |
| False Negative Rate (%) | 300 | 35.10% | 23.29% | -11.81% |
| False Negative Rate (%) | 350 | 39.10% | N/A (max density 300) | N/A |

## 2. Overall Detection Summary

| Metric | Baseline (paper Table 1) | Proposed (balanced test split) | Difference (Proposed - Baseline) |
| :--- | :---: | :---: | :---: |
| Accuracy (%) (Overall / Mean) | 77.70% | 86.09% | +8.39% |
| Precision (%) (Overall / Mean) | 48.80% | 86.97% | +38.17% |
| Recall (%) (Overall / Mean) | 60.30% | 86.88% | +26.58% |
| F1 Score (%) (Overall / Mean) | 58.60% | 86.93% | +28.33% |
| False Positive Rate (%) (Overall / Mean) | 20.50% | 14.81% | -5.69% |
| False Negative Rate (%) (Overall / Mean) | 39.10% | 13.12% | -25.98% |

## 3. Secure Routing Performance (500 Held-Out Journeys)

| Routing Metric | Baseline Router (paper) | DQN Agent (current dataset, Rule A) | Difference | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Delivery Success Rate (%)** | 57.80% | 98.80% | +41.00% | Evaluated on 500 held-out journeys (Rule A) |
| **Blacklist Avoidance Rate (%)** | 97.05% | 97.45% | +0.40% | 1.0 - (blacklisted_hops / total_hops) (Rule A) |
| **Average End-to-End Delay (s)** | 0.0033 s | 0.006516 s | +0.0032 s | Mean journey transmission delay (Rule A) |
| **Average Hop Count** | N/A | 2.428 | N/A | Mean hops taken to destination (Rule A) |
