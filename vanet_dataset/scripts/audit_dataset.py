#!/usr/bin/env python3
"""
audit_dataset.py — Generates audit_report.txt with statistical metrics:
- Three class ratios (vehicle-level, pseudonym-level, row-level) per density
- Class-conditional means of each feature
- Univariate ROC-AUC per numerical column
- Layer-1 flag rate per attack profile
- Weight saturation (share of rows where one softmax weight > 0.99)
- Share of rows where t_ss equals its lower clip (0.35)
"""

import sys
import os
import pandas as pd
import numpy as np
from sklearn.metrics import roc_auc_score

def audit(df, report_path="vanet_dataset/reports/audit_report.txt", csv_path=None):
    lines = []
    lines.append("=======================================================")
    lines.append("             DATASET AUDIT REPORT")
    lines.append("=======================================================\n")
    if csv_path and os.path.exists(csv_path):
        import hashlib
        h = hashlib.sha256()
        with open(csv_path, 'rb') as f:
            while chunk := f.read(65536):
                h.update(chunk)
        lines.append(f"Source Dataset: {csv_path}")
        lines.append(f"Dataset SHA-256: {h.hexdigest().upper()}\n")
    lines.append(f"Total Rows: {len(df)}")
    lines.append(f"Unique Runs: {df['run_id'].nunique()}")
    lines.append(f"Densities: {df['density'].unique().tolist()}\n")

    # 1. Class Ratios per density
    lines.append("--- 1. Class Ratios (Row, Pseudonym, Vehicle Level) ---")
    densities = sorted(df['density'].unique())
    for d in densities:
        sub = df[df['density'] == d]
        row_sybil_share = (sub['label'] == 'Sybil').mean() * 100.0
        
        # Pseudonym level
        p_labels = sub.groupby('pseudonym_id')['label'].first()
        pseudo_sybil_share = (p_labels == 'Sybil').mean() * 100.0
        
        # Vehicle level
        v_labels = sub.groupby('gt_vehicle_id')['label'].first()
        veh_sybil_share = (v_labels == 'Sybil').mean() * 100.0
        
        lines.append(f"Density N={d}:")
        lines.append(f"  Row-level Sybil share:       {row_sybil_share:.2f}% ({sum(sub['label']=='Sybil')}/{len(sub)})")
        lines.append(f"  Pseudonym-level Sybil share: {pseudo_sybil_share:.2f}% ({sum(p_labels=='Sybil')}/{len(p_labels)})")
        lines.append(f"  Vehicle-level Sybil share:   {veh_sybil_share:.2f}% ({sum(v_labels=='Sybil')}/{len(v_labels)})")
    lines.append("")

    # 2. Class-Conditional Means
    lines.append("--- 2. Class-Conditional Feature Means ---")
    numeric_features = [
        'speed', 'acceleration', 'dist_to_rsu', 'rssi', 'pdr', 'e2e_delay',
        'beacon_interval', 'beacon_cv', 'neighbor_count',
        'vdf_difficulty_T', 'vdf_solve_time', 'vdf_expected_time', 'vdf_age',
        'vdf_score', 'spatial_score', 'temporal_score', 'history_score',
        'w_vdf', 'w_spatial', 'w_temporal', 'w_history',
        'suspicion_score', 't_ss'
    ]
    gen_means = df[df['label'] == 'Genuine'][numeric_features].mean()
    sybil_means = df[df['label'] == 'Sybil'][numeric_features].mean()
    mean_table = pd.DataFrame({'Genuine': gen_means, 'Sybil': sybil_means})
    mean_table['Difference'] = mean_table['Sybil'] - mean_table['Genuine']
    lines.append(mean_table.to_string())
    lines.append("")

    # 3. Univariate ROC-AUC
    lines.append("--- 3. Univariate ROC-AUC per Feature ---")
    y_true = (df['label'] == 'Sybil').astype(int)
    auc_results = {}
    for col in numeric_features:
        vals = df[col].fillna(0)
        if vals.nunique() > 1:
            auc = roc_auc_score(y_true, vals)
            # Report orientation-independent AUC
            auc_eff = max(auc, 1.0 - auc)
            auc_results[col] = (auc, auc_eff)
            lines.append(f"  {col:<20}: AUC = {auc:.4f} (Effective: {auc_eff:.4f})")
    lines.append("")

    # 4. Layer-1 Flag Rate per Attack Profile
    lines.append("--- 4. Layer-1 Flag Rate per Attack Profile ---")
    profiles = sorted(df['gt_attack_profile'].unique())
    for prof in profiles:
        sub_p = df[df['gt_attack_profile'] == prof]
        flag_rate = sub_p['l1_flag'].mean() * 100.0
        lines.append(f"  {prof:<25}: {flag_rate:.2f}% flagged ({sub_p['l1_flag'].sum()}/{len(sub_p)})")
    lines.append("")

    # 5. Weight Saturation & Threshold Clipping
    lines.append("--- 5. Weight Saturation & Threshold Clipping ---")
    weight_cols = ['w_vdf', 'w_spatial', 'w_temporal', 'w_history']
    max_weights = df[weight_cols].max(axis=1)
    saturated_share = (max_weights > 0.99).mean() * 100.0
    lines.append(f"  Weight Saturation (> 0.99):   {saturated_share:.2f}% of rows")
    
    lower_clip_share = (np.isclose(df['t_ss'], 0.35, atol=1e-4)).mean() * 100.0
    upper_clip_share = (np.isclose(df['t_ss'], 0.75, atol=1e-4)).mean() * 100.0
    lines.append(f"  t_ss at Lower Clip (0.35):   {lower_clip_share:.2f}% of rows")
    lines.append(f"  t_ss at Upper Clip (0.75):   {upper_clip_share:.2f}% of rows")
    lines.append("=======================================================")

    report_text = "\n".join(lines)
    print(report_text)
    if report_path:
        os.makedirs(os.path.dirname(os.path.abspath(report_path)), exist_ok=True)
        with open(report_path, "w") as f:
            f.write(report_text)
        print(f"\nSaved audit report to {report_path}")

if __name__ == '__main__':
    if len(sys.argv) < 2:
        print("Usage: python audit_dataset.py <dataset.csv> [report_path]")
        sys.exit(1)
    csv_file = sys.argv[1]
    rpt_file = sys.argv[2] if len(sys.argv) > 2 else "vanet_dataset/reports/audit_report.txt"
    df = pd.read_csv(csv_file)
    audit(df, rpt_file, csv_file)

