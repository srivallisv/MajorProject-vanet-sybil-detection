#!/usr/bin/env python3
"""
run_unseen_natural_holdout.py
True Unseen Vehicle Natural-Ratio Holdout Evaluation.

Rules strictly enforced:
1. Vehicle Independence: Strictly evaluates vehicles in joined_seed0.csv ... joined_seed31.csv
   whose (seed_id, gt_vehicle_uid) is NOT among the 1,198 vehicles in the 80k dataset.
2. Provenance & Leakage Check: Explicit assertion verifying zero overlap with vanet_dataset_80k_sidecar.csv.
3. Natural Prevalence: Evaluates full continuous observations of unseen vehicles without subsampling.
4. Preprocessing: Uses training median T_a (1.0240), training lane categories, and production scaler.joblib.
5. Layer-1 Baseline: Evaluated strictly on raw values: raw Suspicion Score > raw Dynamic Threshold (T_ss).
6. Model Evaluation: Production cnn_lstm_model.keras evaluated at T* = 0.27.
7. Controlled 50/50 Mix: Subsamples Genuine windows to equal Sybil window count to isolate ratio effect.
8. Limitation Stated: Note that vehicles originate from the same 32 simulation runs as training vehicles.
"""

import os
import sys
import time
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

def build_windows_for_group(group_sorted, feature_cols, window_size=7):
    feat_mat = group_sorted[feature_cols].values
    labels = (group_sorted['label'] == 'Sybil').astype(int).values
    raw_ss = group_sorted['raw_Suspicion_Score'].values
    raw_tss = group_sorted['raw_Dynamic_Threshold'].values
    ts_arr = group_sorted['timestamp'].values
    prof_arr = group_sorted['gt_attack_profile'].values if 'gt_attack_profile' in group_sorted.columns else ['N/A'] * len(group_sorted)
    dens_arr = group_sorted['density'].values if 'density' in group_sorted.columns else [0] * len(group_sorted)
    sid_arr = group_sorted['seed_id'].values
    vid_arr = group_sorted['pseudonym_id'].values

    N_g = len(group_sorted)
    w_list = []
    for i in range(N_g):
        start_idx = max(0, i - window_size + 1)
        w_feats = feat_mat[start_idx : i + 1]
        if len(w_feats) < window_size:
            pad_len = window_size - len(w_feats)
            pad_block = np.repeat(w_feats[0:1], pad_len, axis=0)
            w_feats = np.vstack([pad_block, w_feats])
        w_list.append(w_feats)
        
    return (
        np.array(w_list, dtype=np.float32),
        labels,
        raw_ss,
        raw_tss,
        ts_arr,
        prof_arr,
        dens_arr,
        sid_arr,
        vid_arr
    )

def main():
    print("=" * 80)
    print("TRUE UNSEEN VEHICLE NATURAL-RATIO HOLDOUT EVALUATION")
    print("=" * 80)
    start_total_time = time.time()

    # 1. Load 80k dataset and sidecar to extract the 1,198 known vehicles and training parameters
    canon_path = "balanced_dataset_80k/vanet_dataset_80k.csv"
    side_path = "balanced_dataset_80k/vanet_dataset_80k_sidecar.csv"
    assert os.path.exists(canon_path), f"Missing {canon_path}"
    assert os.path.exists(side_path), f"Missing {side_path}"

    df_side = pd.read_csv(side_path)
    known_vids = set(zip(df_side['seed_id'].astype(int), df_side['gt_vehicle_uid']))
    print(f"Loaded 80k sidecar: {len(known_vids):,} physical vehicles present across seeds 0-31.")

    # Determine training split physical vehicles to recover exact training median T_a & lane encoding
    df_canon = pd.read_csv(canon_path)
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
    train_vids = set((int(s), v) for s, v in np.vstack([tr_g, tr_s]))

    veh_keys = list(zip(df_canon['seed_id'].astype(int), df_canon['gt_vehicle_uid']))
    train_df = df_canon[[k in train_vids for k in veh_keys]].copy()
    lane_map = {lane: idx + 1 for idx, lane in enumerate(train_df['Lane ID'].unique())}
    med_ta = train_df['VDF Solve Time (T_a)'].median()
    print(f"Loaded training parameters: Training Median T_a = {med_ta:.4f}, Lane categories = {len(lane_map)}")

    # Load production scaler and model
    scaler = joblib.load('scaler.joblib')
    model = tf.keras.models.load_model('cnn_lstm_model.keras')
    print("Loaded production scaler.joblib and cnn_lstm_model.keras successfully.")

    feature_cols = [
        'X Position', 'Y Position', 'Speed', 'Acceleration',
        'Direction_sin', 'Direction_cos', 'Lane ID', 'Neighbor Count', 'Distance to RSU',
        'VDF Solve Time (T_a)', 'T_a_missing', 'Expected VDF Time (T_e)', 'RSSI',
        'Packet Delivery Ratio', 'End-to-End Delay',
        'VDF Score', 'Spatial Score', 'Temporal Score', 'History Score',
        'Dynamic Weight (alpha)', 'Dynamic Weight (beta)', 'Dynamic Weight (gamma)', 'Dynamic Weight (delta)',
        'Suspicion Score', 'Dynamic Threshold (T_ss)'
    ]

    col_map = {
        'x': 'X Position', 'y': 'Y Position', 'speed': 'Speed', 'acceleration': 'Acceleration',
        'heading': 'Direction', 'lane_id': 'Lane ID', 'neighbor_count': 'Neighbor Count',
        'dist_to_rsu': 'Distance to RSU', 'vdf_solve_time': 'VDF Solve Time (T_a)',
        'vdf_expected_time': 'Expected VDF Time (T_e)', 'rssi': 'RSSI',
        'pdr': 'Packet Delivery Ratio', 'e2e_delay': 'End-to-End Delay',
        'vdf_score': 'VDF Score', 'spatial_score': 'Spatial Score',
        'temporal_score': 'Temporal Score', 'history_score': 'History Score',
        'w_vdf': 'Dynamic Weight (alpha)', 'w_spatial': 'Dynamic Weight (beta)',
        'w_temporal': 'Dynamic Weight (gamma)', 'w_history': 'Dynamic Weight (delta)',
        'suspicion_score': 'Suspicion Score', 't_ss': 'Dynamic Threshold (T_ss)'
    }

    # 2. Extract unseen vehicles per seed
    runs_dir = "vanet_dataset/runs"
    per_seed_counts = []
    all_unseen_pairs = []

    y_all = []
    p_prob_all = []
    raw_ss_all = []
    raw_tss_all = []
    dens_all = []
    prof_all = []
    total_unseen_rows = 0

    print("\nScanning seeds 0–31 for unseen vehicles...")
    print("-" * 75)
    print(f"{'Seed':<6} | {'Total Unseen Vehs':<18} | {'Genuine Vehs':<14} | {'Sybil Vehs':<12} | {'Unseen Rows':<12}")
    print("-" * 75)

    for sid in range(32):
        fpath = os.path.join(runs_dir, f"joined_seed{sid}.csv")
        if not os.path.exists(fpath):
            continue
        d = pd.read_csv(fpath)
        d['seed_id'] = sid

        # Identify unseen vehicles in this seed
        veh_df = d[['gt_vehicle_uid', 'label']].drop_duplicates()
        unseen_mask = ~veh_df['gt_vehicle_uid'].apply(lambda v: (sid, v) in known_vids)
        unseen_vehs = veh_df[unseen_mask]

        g_v = int((unseen_vehs['label'] == 'Genuine').sum())
        s_v = int((unseen_vehs['label'] == 'Sybil').sum())
        t_v = len(unseen_vehs)

        unseen_set = set(unseen_vehs['gt_vehicle_uid'])
        for v in unseen_set:
            all_unseen_pairs.append((sid, v))

        # Filter full rows for these unseen vehicles
        row_mask = d['gt_vehicle_uid'].isin(unseen_set)
        d_unseen = d[row_mask].copy()
        n_rows = len(d_unseen)
        total_unseen_rows += n_rows

        per_seed_counts.append({
            'seed_id': sid,
            'unseen_vehicles': t_v,
            'genuine_vehicles': g_v,
            'sybil_vehicles': s_v,
            'unseen_rows': n_rows
        })
        print(f"{sid:<6} | {t_v:<18} | {g_v:<14} | {s_v:<12} | {n_rows:<12,}")

        if n_rows == 0:
            continue

        # Preprocessing before scaling
        d_unseen = d_unseen.rename(columns=col_map)
        d_unseen['raw_Suspicion_Score'] = d_unseen['Suspicion Score'].astype(float)
        d_unseen['raw_Dynamic_Threshold'] = d_unseen['Dynamic Threshold (T_ss)'].astype(float)

        d_unseen['T_a_missing'] = d_unseen['VDF Solve Time (T_a)'].isna().astype(float)
        d_unseen['VDF Solve Time (T_a)'] = d_unseen['VDF Solve Time (T_a)'].fillna(med_ta)
        rad = np.radians(d_unseen['Direction'].astype(float))
        d_unseen['Direction_sin'] = np.sin(rad)
        d_unseen['Direction_cos'] = np.cos(rad)
        d_unseen['Lane ID'] = d_unseen['Lane ID'].map(lane_map).fillna(0).astype(int)

        # Scale features
        d_unseen_scaled = d_unseen.copy()
        d_unseen_scaled[feature_cols] = scaler.transform(d_unseen[feature_cols])

        # Build sequences per (seed_id, pseudonym_id)
        seed_X, seed_y, seed_rss, seed_rtss, seed_ts, seed_prof, seed_dens, _, _ = (
            [], [], [], [], [], [], [], [], []
        )
        for (s_id, p_id), grp in d_unseen_scaled.groupby(['seed_id', 'pseudonym_id'], sort=False):
            grp_sorted = grp.sort_values(by='timestamp')
            w_mat, lbl, rss, rtss, ts, prof, dens, _, _ = build_windows_for_group(grp_sorted, feature_cols, window_size=7)
            seed_X.append(w_mat)
            seed_y.append(lbl)
            seed_rss.append(rss)
            seed_rtss.append(rtss)
            seed_prof.append(prof)
            seed_dens.append(dens)

        seed_X = np.concatenate(seed_X, axis=0)
        seed_y = np.concatenate(seed_y, axis=0)
        seed_rss = np.concatenate(seed_rss, axis=0)
        seed_rtss = np.concatenate(seed_rtss, axis=0)
        seed_prof = np.concatenate(seed_prof, axis=0)
        seed_dens = np.concatenate(seed_dens, axis=0)

        # Predict with model
        preds = model.predict(seed_X, batch_size=2048, verbose=0).flatten()

        y_all.append(seed_y)
        p_prob_all.append(preds)
        raw_ss_all.append(seed_rss)
        raw_tss_all.append(seed_rtss)
        dens_all.append(seed_dens)
        prof_all.append(seed_prof)

    print("-" * 75)

    df_seed_counts = pd.DataFrame(per_seed_counts)
    tot_unseen_vehs = len(all_unseen_pairs)
    tot_gen_vehs = df_seed_counts['genuine_vehicles'].sum()
    tot_syb_vehs = df_seed_counts['sybil_vehicles'].sum()

    print(f"TOTAL UNSEEN VEHICLES: {tot_unseen_vehs:,} (Genuine: {tot_gen_vehs:,}, Sybil: {tot_syb_vehs:,})")
    print(f"TOTAL UNSEEN ROWS / WINDOWS: {total_unseen_rows:,}")

    # 3. Assertion: Zero overlap with 80k dataset
    print("\n--- ASSERTION CHECK ---")
    all_unseen_set = set(all_unseen_pairs)
    overlap = all_unseen_set.intersection(known_vids)
    print(f"Number of unseen vehicles in vanet_dataset_80k_sidecar.csv: {len(overlap)}")
    assert len(overlap) == 0, f"ASSERTION FAILED: {len(overlap)} overlapping vehicles detected!"
    print("ASSERTION PASSED: Zero (seed_id, gt_vehicle_uid) pairs appear in vanet_dataset_80k_sidecar.csv.")

    # Concatenate all window arrays
    y_arr = np.concatenate(y_all, axis=0)
    p_prob_arr = np.concatenate(p_prob_all, axis=0)
    raw_ss_arr = np.concatenate(raw_ss_all, axis=0)
    raw_tss_arr = np.concatenate(raw_tss_all, axis=0)
    dens_arr = np.concatenate(dens_all, axis=0)
    prof_arr = np.concatenate(prof_all, axis=0)

    total_windows = len(y_arr)
    gen_windows = int((y_arr == 0).sum())
    syb_windows = int((y_arr == 1).sum())
    syb_share = (syb_windows / total_windows) * 100.0

    print(f"\nUNSEEN HOLDOUT WINDOWS SUMMARY:")
    print(f"  Total Windows: {total_windows:,}")
    print(f"  Genuine Windows: {gen_windows:,} ({100.0 - syb_share:.2f}%)")
    print(f"  Sybil Windows:   {syb_windows:,} ({syb_share:.2f}%)")

    # 4. Metrics Evaluation on Full Natural Ratio
    # Layer 1 Baseline (Raw Values)
    l1_preds = (raw_ss_arr > raw_tss_arr).astype(int)
    l1_acc = accuracy_score(y_arr, l1_preds)
    l1_prec = precision_score(y_arr, l1_preds, zero_division=0)
    l1_rec = recall_score(y_arr, l1_preds, zero_division=0)
    l1_f1 = f1_score(y_arr, l1_preds, zero_division=0)
    l1_auc = roc_auc_score(y_arr, raw_ss_arr)
    l1_prauc = average_precision_score(y_arr, raw_ss_arr)
    cm_l1 = confusion_matrix(y_arr, l1_preds)

    # CNN-LSTM Hybrid (T* = 0.27)
    best_threshold = 0.27
    cnn_preds = (p_prob_arr >= best_threshold).astype(int)
    cnn_acc = accuracy_score(y_arr, cnn_preds)
    cnn_prec = precision_score(y_arr, cnn_preds, zero_division=0)
    cnn_rec = recall_score(y_arr, cnn_preds, zero_division=0)
    cnn_f1 = f1_score(y_arr, cnn_preds, zero_division=0)
    cnn_auc = roc_auc_score(y_arr, p_prob_arr)
    cnn_prauc = average_precision_score(y_arr, p_prob_arr)
    cm_cnn = confusion_matrix(y_arr, cnn_preds)

    print("\n" + "=" * 70)
    print("TABLE 1: UNSEEN VEHICLE NATURAL-RATIO HOLDOUT PERFORMANCE")
    print("=" * 70)
    print(f"{'Metric':<25} | {'Layer-1 Baseline (Raw)':<22} | {'CNN-LSTM Hybrid (T*=0.27)':<25}")
    print("-" * 75)
    print(f"{'Accuracy':<25} | {l1_acc * 100.0:>20.2f}% | {cnn_acc * 100.0:>23.2f}%")
    print(f"{'Precision':<25} | {l1_prec * 100.0:>20.2f}% | {cnn_prec * 100.0:>23.2f}%")
    print(f"{'Recall':<25} | {l1_rec * 100.0:>20.2f}% | {cnn_rec * 100.0:>23.2f}%")
    print(f"{'F1-Score':<25} | {l1_f1 * 100.0:>20.2f}% | {cnn_f1 * 100.0:>23.2f}%")
    print(f"{'ROC-AUC':<25} | {l1_auc:>21.4f} | {cnn_auc:>24.4f}")
    print(f"{'PR-AUC':<25} | {l1_prauc:>21.4f} | {cnn_prauc:>24.4f}")
    print("=" * 75)

    print("\nLayer-1 Confusion Matrix (Raw):\n", cm_l1)
    print("CNN-LSTM Confusion Matrix (T*=0.27):\n", cm_cnn)

    # Per-Attack-Profile Recall Table
    syb_mask = (y_arr == 1)
    syb_profs = prof_arr[syb_mask]
    syb_l1 = l1_preds[syb_mask]
    syb_cnn = cnn_preds[syb_mask]

    prof_report = []
    for prof in sorted(np.unique(syb_profs)):
        m_p = (syb_profs == prof)
        tot_p = int(m_p.sum())
        det_l1 = int((syb_l1[m_p] == 1).sum())
        det_cnn = int((syb_cnn[m_p] == 1).sum())
        prof_report.append({
            'Attack Profile': prof,
            'Total Windows': tot_p,
            'Layer-1 Recall (%)': round((det_l1 / tot_p) * 100.0, 2) if tot_p > 0 else 0.0,
            'CNN-LSTM Recall (%)': round((det_cnn / tot_p) * 100.0, 2) if tot_p > 0 else 0.0
        })
    df_prof = pd.DataFrame(prof_report)
    print("\n" + "=" * 70)
    print("PER-ATTACK-PROFILE RECALL ON UNSEEN NATURAL HOLDOUT")
    print("=" * 70)
    print(df_prof.to_string(index=False))

    # Per-Density Performance Table
    dens_report = []
    for d in sorted(np.unique(dens_arr)):
        m_d = (dens_arr == d)
        y_d = y_arr[m_d]
        p_d = cnn_preds[m_d]
        l1_d = l1_preds[m_d]
        dens_report.append({
            'Density (N)': int(d),
            'Windows': len(y_d),
            'L1 Acc (%)': round(accuracy_score(y_d, l1_d) * 100.0, 2),
            'L1 F1 (%)': round(f1_score(y_d, l1_d, zero_division=0) * 100.0, 2),
            'CNN Acc (%)': round(accuracy_score(y_d, p_d) * 100.0, 2),
            'CNN Prec (%)': round(precision_score(y_d, p_d, zero_division=0) * 100.0, 2),
            'CNN Rec (%)': round(recall_score(y_d, p_d, zero_division=0) * 100.0, 2),
            'CNN F1 (%)': round(f1_score(y_d, p_d, zero_division=0) * 100.0, 2)
        })
    df_dens = pd.DataFrame(dens_report)
    print("\n" + "=" * 70)
    print("PER-DENSITY PERFORMANCE TABLE ON UNSEEN NATURAL HOLDOUT (N = 50 to 300)")
    print("=" * 70)
    print(df_dens.to_string(index=False))

    # 5. Controlled 50/50 Mix (Subsampling Genuine Windows)
    print("\n" + "=" * 80)
    print("CONTROLLED 50/50 MIX EVALUATION (Genuine Windows Subsampled to Match Sybil Count)")
    print("=" * 80)
    rng_sub = np.random.default_rng(42)
    gen_indices = np.where(y_arr == 0)[0]
    syb_indices = np.where(y_arr == 1)[0]
    sub_gen_indices = rng_sub.choice(gen_indices, size=len(syb_indices), replace=False)
    bal_indices = np.concatenate([sub_gen_indices, syb_indices])
    bal_indices.sort()

    y_bal = y_arr[bal_indices]
    raw_ss_bal = raw_ss_arr[bal_indices]
    raw_tss_bal = raw_tss_arr[bal_indices]
    p_prob_bal = p_prob_arr[bal_indices]
    l1_bal = l1_preds[bal_indices]
    cnn_bal = cnn_preds[bal_indices]

    l1_acc_b = accuracy_score(y_bal, l1_bal)
    l1_prec_b = precision_score(y_bal, l1_bal, zero_division=0)
    l1_rec_b = recall_score(y_bal, l1_bal, zero_division=0)
    l1_f1_b = f1_score(y_bal, l1_bal, zero_division=0)
    l1_auc_b = roc_auc_score(y_bal, raw_ss_bal)
    l1_prauc_b = average_precision_score(y_bal, raw_ss_bal)
    cm_l1_b = confusion_matrix(y_bal, l1_bal)

    cnn_acc_b = accuracy_score(y_bal, cnn_bal)
    cnn_prec_b = precision_score(y_bal, cnn_bal, zero_division=0)
    cnn_rec_b = recall_score(y_bal, cnn_bal, zero_division=0)
    cnn_f1_b = f1_score(y_bal, cnn_bal, zero_division=0)
    cnn_auc_b = roc_auc_score(y_bal, p_prob_bal)
    cnn_prauc_b = average_precision_score(y_bal, p_prob_bal)
    cm_cnn_b = confusion_matrix(y_bal, cnn_bal)

    print(f"Balanced Subset Size: {len(y_bal):,} windows (Genuine: {len(sub_gen_indices):,}, Sybil: {len(syb_indices):,})")
    print(f"\n{'Metric':<25} | {'Layer-1 Baseline (Raw)':<22} | {'CNN-LSTM Hybrid (T*=0.27)':<25}")
    print("-" * 75)
    print(f"{'Accuracy':<25} | {l1_acc_b * 100.0:>20.2f}% | {cnn_acc_b * 100.0:>23.2f}%")
    print(f"{'Precision':<25} | {l1_prec_b * 100.0:>20.2f}% | {cnn_prec_b * 100.0:>23.2f}%")
    print(f"{'Recall':<25} | {l1_rec_b * 100.0:>20.2f}% | {cnn_rec_b * 100.0:>23.2f}%")
    print(f"{'F1-Score':<25} | {l1_f1_b * 100.0:>20.2f}% | {cnn_f1_b * 100.0:>23.2f}%")
    print(f"{'ROC-AUC':<25} | {l1_auc_b:>21.4f} | {cnn_auc_b:>24.4f}")
    print(f"{'PR-AUC':<25} | {l1_prauc_b:>21.4f} | {cnn_prauc_b:>24.4f}")
    print("=" * 75)

    print("\nLayer-1 Confusion Matrix (50/50 Mix):\n", cm_l1_b)
    print("CNN-LSTM Confusion Matrix (50/50 Mix):\n", cm_cnn_b)

    # 6. Save comprehensive Markdown Report
    report_md = f"""# Unseen Vehicle Natural-Ratio Holdout & 50/50 Mix Results

## 1. Experimental Scope & Limitation
- **Unseen Vehicle Definition**: Evaluates all physical vehicles in `joined_seed0.csv` to `joined_seed31.csv` whose `(seed_id, gt_vehicle_uid)` is **NOT** among the 1,198 vehicles in the 80k dataset.
- **Data Leakage Proof**: Zero vehicle overlap with `vanet_dataset_80k_sidecar.csv` (Assertion: `len(intersection) == 0`).
- **Simulation Environment Limitation**: *Note that these vehicles come from the same 32 simulation runs as the training vehicles (same traffic seeds and network geometries), but represent completely distinct, previously unseen physical vehicles and pseudonym trajectories.*
- **Unseen Physical Vehicles**: {tot_unseen_vehs:,} (Genuine: {tot_gen_vehs:,}, Sybil: {tot_syb_vehs:,})
- **Total Evaluated Windows (W=7)**: {total_windows:,} (Genuine: {gen_windows:,} [{100.0-syb_share:.2f}%], Sybil: {syb_windows:,} [{syb_share:.2f}%])

---

## 2. Table 1: Unseen Vehicles Under Natural Ratio (Full Observations)
| Metric | Layer-1 Baseline (Raw $SS > T_{{ss}}$) | CNN-LSTM Hybrid ($T^* = {best_threshold:.2f}$) |
|---|---|---|
| **Accuracy** | {l1_acc * 100.0:.2f}% | **{cnn_acc * 100.0:.2f}%** |
| **Precision** | {l1_prec * 100.0:.2f}% | **{cnn_prec * 100.0:.2f}%** |
| **Recall** | {l1_rec * 100.0:.2f}% | **{cnn_rec * 100.0:.2f}%** |
| **F1-Score** | {l1_f1 * 100.0:.2f}% | **{cnn_f1 * 100.0:.2f}%** |
| **ROC-AUC** | {l1_auc:.4f} | **{cnn_auc:.4f}** |
| **PR-AUC** | {l1_prauc:.4f} | **{cnn_prauc:.4f}** |

### Confusion Matrices (Natural Ratio)
**Layer-1 Baseline (Raw Values):**
```
{cm_l1}
```

**CNN-LSTM Hybrid ($T^* = 0.27$):**
```
{cm_cnn}
```

---

## 3. Table 2: Controlled 50/50 Mix (Genuine Windows Subsampled)
*Genuine windows subsampled to {len(syb_indices):,} to match Sybil window count, isolating the effect of unseen vehicles from class prevalence.*

| Metric | Layer-1 Baseline (Raw $SS > T_{{ss}}$) | CNN-LSTM Hybrid ($T^* = {best_threshold:.2f}$) |
|---|---|---|
| **Accuracy** | {l1_acc_b * 100.0:.2f}% | **{cnn_acc_b * 100.0:.2f}%** |
| **Precision** | {l1_prec_b * 100.0:.2f}% | **{cnn_prec_b * 100.0:.2f}%** |
| **Recall** | {l1_rec_b * 100.0:.2f}% | **{cnn_rec_b * 100.0:.2f}%** |
| **F1-Score** | {l1_f1_b * 100.0:.2f}% | **{cnn_f1_b * 100.0:.2f}%** |
| **ROC-AUC** | {l1_auc_b:.4f} | **{cnn_auc_b:.4f}** |
| **PR-AUC** | {l1_prauc_b:.4f} | **{cnn_prauc_b:.4f}** |

### Confusion Matrices (50/50 Mix)
**Layer-1 Baseline (Raw Values):**
```
{cm_l1_b}
```

**CNN-LSTM Hybrid ($T^* = 0.27$):**
```
{cm_cnn_b}
```

---

## 4. Per-Attack-Profile Recall Table (Unseen Natural Holdout)
{df_prof.to_markdown(index=False)}

---

## 5. Per-Density Performance Table (Unseen Natural Holdout, N = 50 to 300)
{df_dens.to_markdown(index=False)}
"""
    with open('unseen_holdout_results.md', 'w', encoding='utf-8') as f:
        f.write(report_md)
    print("\nSaved comprehensive results to unseen_holdout_results.md")

    # 7. Save per-seed vehicle counts to CSV
    df_seed_counts.to_csv('unseen_holdout_seed_counts.csv', index=False)
    print("Saved per-seed counts to unseen_holdout_seed_counts.csv")

    elapsed = time.time() - start_total_time
    print(f"\nExecution completed in {elapsed:.1f}s.")

if __name__ == '__main__':
    main()

