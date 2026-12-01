#!/usr/bin/env python3
"""
run_natural_ratio_holdout.py
Evaluates the trained CNN-LSTM model and raw Layer-1 baseline on the held-out test split
under its natural, un-subsampled class distribution from the full simulation runs (seeds 0-31).

Rules strictly enforced:
1. Physical Vehicle Isolation: Strictly evaluates the 180 physical test vehicles held out
   during 70/15/15 stratification (zero overlap with 70% train or 15% val split).
2. Natural Prevalence: Extracts all recorded vehicle observations from joined_seed0.csv to
   joined_seed31.csv without 50/50 artificial subsampling.
3. Preprocessing: Uses training median T_a, training lane categories, and fitted scaler.joblib.
4. Layer-1 Baseline: Computed strictly on raw values: raw Suspicion Score > raw Dynamic Threshold (T_ss).
5. Model Evaluation: Uses trained cnn_lstm_model.keras evaluated at tuned threshold T* = 0.27.
"""

import os
import sys
import joblib
import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, average_precision_score, confusion_matrix
)

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

def main():
    print("=" * 80)
    print("NATURAL-RATIO HOLDOUT EVALUATION (UN-SUBSAMPLED TEST VEHICLES)")
    print("=" * 80)

    # 1. Load canonical dataset and sidecar to determine exact 70/15/15 physical vehicle splits
    canon_path = "balanced_dataset_80k/vanet_dataset_80k.csv"
    side_path = "balanced_dataset_80k/vanet_dataset_80k_sidecar.csv"
    assert os.path.exists(canon_path), f"Missing {canon_path}"
    assert os.path.exists(side_path), f"Missing {side_path}"

    df_canon = pd.read_csv(canon_path)
    df_side = pd.read_csv(side_path)
    for col in ['seed_id', 'gt_vehicle_uid', 'gt_attack_profile', 'density']:
        df_canon[col] = df_side[col]

    phys_df = df_canon[['seed_id', 'gt_vehicle_uid', 'Label']].drop_duplicates(subset=['seed_id', 'gt_vehicle_uid'])
    rng = np.random.default_rng(42)
    gen_v = phys_df[phys_df['Label'] == 'Genuine'][['seed_id', 'gt_vehicle_uid']].values
    syb_v = phys_df[phys_df['Label'] == 'Sybil'][['seed_id', 'gt_vehicle_uid']].values
    rng.shuffle(gen_v)
    rng.shuffle(syb_v)

    n_g, n_s = len(gen_v), len(syb_v)
    tr_g, tr_s = gen_v[:int(0.70 * n_g)], syb_v[:int(0.70 * n_s)]
    va_g, va_s = gen_v[int(0.70 * n_g):int(0.85 * n_g)], syb_v[int(0.70 * n_s):int(0.85 * n_s)]
    te_g, te_s = gen_v[int(0.85 * n_g):], syb_v[int(0.85 * n_s):]

    train_vids = set((int(s), v) for s, v in np.vstack([tr_g, tr_s]))
    val_vids = set((int(s), v) for s, v in np.vstack([va_g, va_s]))
    test_vids = set((int(s), v) for s, v in np.vstack([te_g, te_s]))

    assert len(train_vids.intersection(test_vids)) == 0, "Data leakage detected: train and test vehicles overlap!"
    assert len(val_vids.intersection(test_vids)) == 0, "Data leakage detected: val and test vehicles overlap!"
    print(f"Verified disjoint vehicle splits:")
    print(f"  Training Vehicles:   {len(train_vids)} ({len(tr_g)} Genuine, {len(tr_s)} Sybil)")
    print(f"  Validation Vehicles: {len(val_vids)} ({len(va_g)} Genuine, {len(va_s)} Sybil)")
    print(f"  Held-out Test:       {len(test_vids)} ({len(te_g)} Genuine, {len(te_s)} Sybil)")

    # Training metadata for consistent preprocessing
    veh_keys = list(zip(df_canon['seed_id'].astype(int), df_canon['gt_vehicle_uid']))
    train_df = df_canon[[k in train_vids for k in veh_keys]].copy()
    lane_map = {lane: idx + 1 for idx, lane in enumerate(train_df['Lane ID'].unique())}
    med_ta = train_df['VDF Solve Time (T_a)'].median()

    # 2. Extract un-subsampled rows for held-out test vehicles from full simulation runs
    runs_dir = "vanet_dataset/runs"
    holdout_parts = []
    for sid in range(32):
        fpath = os.path.join(runs_dir, f"joined_seed{sid}.csv")
        if not os.path.exists(fpath):
            continue
        d = pd.read_csv(fpath)
        d['seed_id'] = sid
        mask = d['gt_vehicle_uid'].apply(lambda v: (sid, v) in test_vids)
        if mask.any():
            holdout_parts.append(d[mask])

    df_holdout = pd.concat(holdout_parts, ignore_index=True)
    print(f"\nExtracted un-subsampled holdout rows across seeds 0-31: {len(df_holdout):,} rows")
    gen_cnt = (df_holdout['label'] == 'Genuine').sum()
    syb_cnt = (df_holdout['label'] == 'Sybil').sum()
    print(f"  Natural class distribution: Genuine = {gen_cnt:,} ({gen_cnt/len(df_holdout):.2%}), Sybil = {syb_cnt:,} ({syb_cnt/len(df_holdout):.2%})")

    # Map column names
    col_map = {
        'pseudonym_id': 'Vehicle ID', 'timestamp': 'Timestamp', 'x': 'X Position', 'y': 'Y Position',
        'speed': 'Speed', 'acceleration': 'Acceleration', 'heading': 'Direction', 'lane_id': 'Lane ID',
        'neighbor_count': 'Neighbor Count', 'dist_to_rsu': 'Distance to RSU', 'rsu_id': 'Associated RSU ID',
        'vdf_solve_time': 'VDF Solve Time (T_a)', 'vdf_expected_time': 'Expected VDF Time (T_e)',
        'rssi': 'RSSI', 'pdr': 'Packet Delivery Ratio', 'e2e_delay': 'End-to-End Delay',
        'vdf_score': 'VDF Score', 'spatial_score': 'Spatial Score', 'temporal_score': 'Temporal Score',
        'history_score': 'History Score', 'w_vdf': 'Dynamic Weight (alpha)', 'w_spatial': 'Dynamic Weight (beta)',
        'w_temporal': 'Dynamic Weight (gamma)', 'w_history': 'Dynamic Weight (delta)',
        'suspicion_score': 'Suspicion Score', 't_ss': 'Dynamic Threshold (T_ss)', 'label': 'Label'
    }
    df_holdout = df_holdout.rename(columns={k: v for k, v in col_map.items() if k in df_holdout.columns})

    # Capture raw values before scaling
    df_holdout['raw_Suspicion_Score'] = df_holdout['Suspicion Score'].astype(float)
    df_holdout['raw_Dynamic_Threshold'] = df_holdout['Dynamic Threshold (T_ss)'].astype(float)

    # Imputation & encoding
    df_holdout['T_a_missing'] = df_holdout['VDF Solve Time (T_a)'].isna().astype(float)
    df_holdout['VDF Solve Time (T_a)'] = df_holdout['VDF Solve Time (T_a)'].fillna(med_ta)
    rad = np.radians(df_holdout['Direction'].astype(float))
    df_holdout['Direction_sin'] = np.sin(rad)
    df_holdout['Direction_cos'] = np.cos(rad)
    df_holdout['Lane ID'] = df_holdout['Lane ID'].map(lane_map).fillna(0).astype(int)

    feature_cols = [
        'X Position', 'Y Position', 'Speed', 'Acceleration',
        'Direction_sin', 'Direction_cos', 'Lane ID', 'Neighbor Count', 'Distance to RSU',
        'VDF Solve Time (T_a)', 'T_a_missing', 'Expected VDF Time (T_e)', 'RSSI',
        'Packet Delivery Ratio', 'End-to-End Delay',
        'VDF Score', 'Spatial Score', 'Temporal Score', 'History Score',
        'Dynamic Weight (alpha)', 'Dynamic Weight (beta)', 'Dynamic Weight (gamma)', 'Dynamic Weight (delta)',
        'Suspicion Score', 'Dynamic Threshold (T_ss)'
    ]

    scaler = joblib.load('scaler.joblib')
    df_holdout_scaled = df_holdout.copy()
    df_holdout_scaled[feature_cols] = scaler.transform(df_holdout[feature_cols])

    # Construct sequences W=7
    window_size = 7
    X_list, y_list = [], []
    raw_ss_list, raw_tss_list = [], []
    std_ss_list, std_tss_list = [], []
    meta_list = []

    for (sid, vid), group in df_holdout_scaled.groupby(['seed_id', 'Vehicle ID'], sort=False):
        group_sorted = group.sort_values(by='Timestamp')
        feat_mat = group_sorted[feature_cols].values
        labels = (group_sorted['Label'] == 'Sybil').astype(int).values
        rss = group_sorted['raw_Suspicion_Score'].values
        rtss = group_sorted['raw_Dynamic_Threshold'].values
        sss = group_sorted['Suspicion Score'].values
        stss = group_sorted['Dynamic Threshold (T_ss)'].values
        ts_arr = group_sorted['Timestamp'].values
        prof_arr = group_sorted['gt_attack_profile'].values if 'gt_attack_profile' in group_sorted.columns else ['N/A'] * len(group_sorted)
        dens_arr = group_sorted['density'].values if 'density' in group_sorted.columns else [0] * len(group_sorted)

        N_g = len(group_sorted)
        for i in range(N_g):
            start_idx = max(0, i - window_size + 1)
            w_feats = feat_mat[start_idx : i + 1]
            if len(w_feats) < window_size:
                pad_len = window_size - len(w_feats)
                pad_block = np.repeat(w_feats[0:1], pad_len, axis=0)
                w_feats = np.vstack([pad_block, w_feats])
            X_list.append(w_feats)
            y_list.append(labels[i])
            raw_ss_list.append(rss[i])
            raw_tss_list.append(rtss[i])
            std_ss_list.append(sss[i])
            std_tss_list.append(stss[i])
            meta_list.append({
                'seed_id': sid,
                'Vehicle ID': vid,
                'Timestamp': ts_arr[i],
                'gt_attack_profile': prof_arr[i],
                'density': dens_arr[i]
            })

    X_te = np.array(X_list, dtype=np.float32)
    y_te = np.array(y_list, dtype=np.int32)
    raw_ss_arr = np.array(raw_ss_list)
    raw_tss_arr = np.array(raw_tss_list)
    std_ss_arr = np.array(std_ss_list)
    std_tss_arr = np.array(std_tss_list)

    print(f"Constructed {len(X_te):,} contiguous sequences (W=7) for natural-ratio holdout.")

    # 3. Layer-1 Baseline Evaluation (Raw Values Rule)
    l1_preds = (raw_ss_arr > raw_tss_arr).astype(int)
    l1_acc = accuracy_score(y_te, l1_preds)
    l1_prec = precision_score(y_te, l1_preds, zero_division=0)
    l1_rec = recall_score(y_te, l1_preds, zero_division=0)
    l1_f1 = f1_score(y_te, l1_preds, zero_division=0)
    l1_auc = roc_auc_score(y_te, raw_ss_arr)
    l1_prauc = average_precision_score(y_te, raw_ss_arr)
    cm_l1 = confusion_matrix(y_te, l1_preds)

    # 4. CNN-LSTM Model Evaluation
    model = tf.keras.models.load_model('cnn_lstm_model.keras')
    test_preds = model.predict(X_te, batch_size=256, verbose=0).flatten()
    best_threshold = 0.27
    bin_test_preds = (test_preds >= best_threshold).astype(int)

    acc = accuracy_score(y_te, bin_test_preds)
    prec = precision_score(y_te, bin_test_preds, zero_division=0)
    rec = recall_score(y_te, bin_test_preds, zero_division=0)
    f1 = f1_score(y_te, bin_test_preds, zero_division=0)
    auc = roc_auc_score(y_te, test_preds)
    prauc = average_precision_score(y_te, test_preds)
    cm_cnn = confusion_matrix(y_te, bin_test_preds)

    print("\n" + "=" * 70)
    print("NATURAL-RATIO HOLDOUT PERFORMANCE COMPARISON")
    print("=" * 70)
    print(f"{'Metric':<25} | {'Layer-1 Baseline (Raw)':<22} | {'CNN-LSTM Hybrid (T*=0.27)':<25}")
    print("-" * 75)
    print(f"{'Accuracy':<25} | {l1_acc * 100.0:>20.2f}% | {acc * 100.0:>23.2f}%")
    print(f"{'Precision':<25} | {l1_prec * 100.0:>20.2f}% | {prec * 100.0:>23.2f}%")
    print(f"{'Recall':<25} | {l1_rec * 100.0:>20.2f}% | {rec * 100.0:>23.2f}%")
    print(f"{'F1-Score':<25} | {l1_f1 * 100.0:>20.2f}% | {f1 * 100.0:>23.2f}%")
    print(f"{'ROC-AUC':<25} | {l1_auc:>21.4f} | {auc:>24.4f}")
    print(f"{'PR-AUC':<25} | {l1_prauc:>21.4f} | {prauc:>24.4f}")
    print("=" * 75)

    print("\nLayer-1 Confusion Matrix:\n", cm_l1)
    print("CNN-LSTM Confusion Matrix:\n", cm_cnn)

    # 5. Per-Attack-Profile Breakdown
    df_meta = pd.DataFrame(meta_list)
    syb_mask = (y_te == 1)
    test_syb_profs = df_meta.loc[syb_mask, 'gt_attack_profile'].values
    test_syb_preds = bin_test_preds[syb_mask]

    prof_report = []
    for prof in sorted(np.unique(test_syb_profs)):
        p_mask = (test_syb_profs == prof)
        tot = int(p_mask.sum())
        det = int((test_syb_preds[p_mask] == 1).sum())
        r = (det / tot) * 100.0 if tot > 0 else 0.0
        prof_report.append({
            'Attack Profile': prof,
            'Total Windows': tot,
            'Detected Sybil': det,
            'Recall (%)': round(r, 2)
        })
    df_prof = pd.DataFrame(prof_report)
    print("\n" + "=" * 70)
    print("PER-ATTACK-PROFILE RECALL ON HOLDOUT WINDOWS")
    print("=" * 70)
    print(df_prof.to_string(index=False))

    # 6. Per-Density Breakdown
    dens_report = []
    for dens in sorted(df_meta['density'].unique()):
        d_mask = (df_meta['density'].values == dens)
        y_d = y_te[d_mask]
        p_d = bin_test_preds[d_mask]
        tot = len(y_d)
        acc_d = accuracy_score(y_d, p_d) * 100.0
        prec_d = precision_score(y_d, p_d, zero_division=0) * 100.0
        rec_d = recall_score(y_d, p_d, zero_division=0) * 100.0
        f1_d = f1_score(y_d, p_d, zero_division=0) * 100.0
        dens_report.append({
            'Density (N)': dens,
            'Windows': tot,
            'Accuracy (%)': round(acc_d, 2),
            'Precision (%)': round(prec_d, 2),
            'Recall (%)': round(rec_d, 2),
            'F1-Score (%)': round(f1_d, 2)
        })
    df_dens = pd.DataFrame(dens_report)
    print("\n" + "=" * 70)
    print("PER-DENSITY PERFORMANCE TABLE ON HOLDOUT (N = 50 to 300)")
    print("=" * 70)
    print(df_dens.to_string(index=False))

    # 7. Save holdout_predictions.csv
    preds_df = pd.DataFrame({
        'seed_id': df_meta['seed_id'],
        'Vehicle ID': df_meta['Vehicle ID'],
        'Timestamp': df_meta['Timestamp'],
        'Actual Label': y_te,
        'Prediction Probability': test_preds,
        'Predicted Label': bin_test_preds,
        'raw Suspicion Score': raw_ss_arr,
        'raw Dynamic Threshold (T_ss)': raw_tss_arr,
        'standardised Suspicion Score': std_ss_arr,
        'standardised Dynamic Threshold (T_ss)': std_tss_arr,
        'Layer 1 Predicted': l1_preds,
        'gt_attack_profile': df_meta['gt_attack_profile'],
        'density': df_meta['density']
    })
    preds_df.to_csv('natural_ratio_holdout_predictions.csv', index=False)
    print(f"\nSaved holdout predictions to natural_ratio_holdout_predictions.csv ({len(preds_df):,} rows)")

    # 8. Save natural_ratio_holdout_results.md
    md_content = f"""# Natural-Ratio Holdout Evaluation Results

## 1. Split & Evaluation Configuration
- **Source Data**: Full simulation runs (`joined_seed0.csv` to `joined_seed31.csv`)
- **Evaluation Split**: 180 held-out physical vehicles from 70/15/15 physical vehicle split (Seed 42)
- **Data Leakage Proof**: Zero vehicle overlap with 70% training split (837 vehicles) or 15% validation split (181 vehicles)
- **Class Distribution**: Natural, un-subsampled ratio ({gen_cnt:,} Genuine rows / {syb_cnt:,} Sybil rows)
- **Total Evaluated Windows (W=7)**: {len(X_te):,}

---

## 2. Overall Performance Metrics
| Metric | Layer-1 Baseline (Raw Values) | CNN-LSTM Hybrid ($T^* = {best_threshold:.2f}$) |
|---|---|---|
| **Accuracy** | {l1_acc * 100.0:.2f}% | **{acc * 100.0:.2f}%** |
| **Precision** | {l1_prec * 100.0:.2f}% | **{prec * 100.0:.2f}%** |
| **Recall** | {l1_rec * 100.0:.2f}% | **{rec * 100.0:.2f}%** |
| **F1-Score** | {l1_f1 * 100.0:.2f}% | **{f1 * 100.0:.2f}%** |
| **ROC-AUC** | {l1_auc:.4f} | **{auc:.4f}** |
| **PR-AUC** | {l1_prauc:.4f} | **{prauc:.4f}** |

### Confusion Matrices
**Layer-1 Baseline (Raw):**
```
{cm_l1}
```

**CNN-LSTM Hybrid ($T^* = {best_threshold:.2f}$):**
```
{cm_cnn}
```

---

## 3. Per-Attack-Profile Recall Table
{df_prof.to_markdown(index=False)}

---

## 4. Per-Density Performance Table (N = 50 to 300)
{df_dens.to_markdown(index=False)}
"""
    with open('natural_ratio_holdout_results.md', 'w', encoding='utf-8') as f:
        f.write(md_content)
    print("Saved evaluation report to natural_ratio_holdout_results.md")

if __name__ == '__main__':
    main()

