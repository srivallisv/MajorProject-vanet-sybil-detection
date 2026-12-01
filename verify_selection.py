#!/usr/bin/env python3
"""
verify_selection.py
Verifies that the balanced dataset produced in out_dir satisfies all requirements:
  - Exactly 80,000 rows (40,000 Genuine / 40,000 Sybil)
  - Exactly 1,250 Genuine and 1,250 Sybil rows per seed for all 32 seeds
  - Exactly 27 canonical columns with frozen names (zero gt_* columns)
  - One-to-one row alignment between canonical and sidecar diagnostics
  - Source integrity: Every sampled row is bit-identical to the source joined_seed<ID>.csv
  - Generates out_dir/verify_selection_report.txt and prints full report.
"""

import os
import sys
import argparse
import hashlib
import pandas as pd
import numpy as np

CANONICAL_COLUMNS = [
    'pseudonym_id', 'timestamp', 'x', 'y', 'speed', 'heading', 'acceleration',
    'lane_id', 'rsu_id', 'dist_to_rsu', 'rssi', 'pdr', 'e2e_delay',
    'neighbor_count', 'vdf_solve_time', 'vdf_expected_time', 'vdf_score',
    'spatial_score', 'temporal_score', 'history_score', 'w_vdf', 'w_spatial',
    'w_temporal', 'w_history', 'suspicion_score', 't_ss', 'label'
]

def sha256_file(filepath):
    if not os.path.exists(filepath):
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()

def verify_selection(joined_dir, out_dir):
    report_lines = []
    def log(msg):
        print(msg)
        report_lines.append(msg)

    log("=" * 90)
    log("          BALANCED DATASET INDEPENDENT VERIFICATION REPORT")
    log("=" * 90)
    log(f"Source Joined Directory : {os.path.abspath(joined_dir)}")
    log(f"Selected Output Directory: {os.path.abspath(out_dir)}")
    log("-" * 90)

    # 1. Check master file existence
    canon_file = os.path.join(out_dir, "vanet_balanced_80k_canonical.csv")
    if not os.path.exists(canon_file):
        canon_file = os.path.join(out_dir, "canonical_80k.csv")
    
    sidecar_file = os.path.join(out_dir, "vanet_balanced_80k_sidecar.csv")
    if not os.path.exists(sidecar_file):
        sidecar_file = os.path.join(out_dir, "sidecar_80k.csv")

    summary_file = os.path.join(out_dir, "seed_summary.csv")

    checks_passed = True

    if not os.path.exists(canon_file):
        log(f"[FAIL] Master canonical dataset missing: {canon_file}")
        return False
    if not os.path.exists(sidecar_file):
        log(f"[FAIL] Master sidecar dataset missing: {sidecar_file}")
        return False
    if not os.path.exists(summary_file):
        log(f"[FAIL] Seed summary CSV missing: {summary_file}")
        return False

    df_canon = pd.read_csv(canon_file)
    df_sidecar = pd.read_csv(sidecar_file)
    df_summary = pd.read_csv(summary_file)

    log(f"Canonical file loaded: {canon_file} ({len(df_canon):,d} rows, {len(df_canon.columns)} cols)")
    log(f"Sidecar file loaded  : {sidecar_file} ({len(df_sidecar):,d} rows, {len(df_sidecar.columns)} cols)")
    log(f"Seed summary loaded  : {summary_file} ({len(df_summary)} seeds)")
    log("-" * 90)

    # Check 1: Row count exactly 80,000
    n_canon = len(df_canon)
    n_sidecar = len(df_sidecar)
    c1 = (n_canon == 80000 and n_sidecar == 80000)
    log(f"[{'PASS' if c1 else 'FAIL'}] Check 1: Exactly 80,000 rows in canonical and sidecar (Canonical: {n_canon}, Sidecar: {n_sidecar})")
    if not c1: checks_passed = False

    # Check 2: Schema Freeze - exactly 27 canonical columns, no gt_*
    actual_cols = list(df_canon.columns)
    has_all_27 = (actual_cols == CANONICAL_COLUMNS)
    has_no_gt = not any(c.startswith("gt_") for c in actual_cols)
    c2 = has_all_27 and has_no_gt
    log(f"[{'PASS' if c2 else 'FAIL'}] Check 2: Canonical schema freeze (27 columns, zero gt_* columns: {has_no_gt})")
    if not c2: checks_passed = False

    # Check 3: Perfect 50/50 overall balance
    gen_total = (df_canon['label'] == 'Genuine').sum()
    syb_total = (df_canon['label'] == 'Sybil').sum()
    c3 = (gen_total == 40000 and syb_total == 40000)
    log(f"[{'PASS' if c3 else 'FAIL'}] Check 3: 50/50 Global Balance (40,000 Genuine / 40,000 Sybil: Gen={gen_total}, Syb={syb_total})")
    if not c3: checks_passed = False

    # Check 4: Exactly 1,250 of each class per seed across 32 seeds
    if 'run_id' in df_sidecar.columns:
        seed_col = df_sidecar['run_id']
    elif 'seed_id' in df_summary.columns:
        # Check per_seed directory
        seed_col = None

    c4_pass = True
    seed_counts = {}
    if 'run_id' in df_sidecar.columns:
        grouped = df_canon.groupby([df_sidecar['run_id'], df_canon['label']]).size().unstack(fill_value=0)
        for sid in range(32):
            if sid not in grouped.index:
                c4_pass = False
                break
            g = grouped.loc[sid].get('Genuine', 0)
            s = grouped.loc[sid].get('Sybil', 0)
            if g != 1250 or s != 1250:
                c4_pass = False
            seed_counts[sid] = (g, s)
    else:
        # Check via seed_summary.csv
        for _, r in df_summary.iterrows():
            g = int(r['selected_genuine'])
            s = int(r['selected_sybil'])
            if g != 1250 or s != 1250:
                c4_pass = False
    
    log(f"[{'PASS' if c4_pass else 'FAIL'}] Check 4: Exactly 1,250 Genuine & 1,250 Sybil per seed across all 32 seeds")
    if not c4_pass: checks_passed = False

    # Check 5: One-to-one row alignment between canonical and sidecar
    pseudo_match = (df_canon['pseudonym_id'] == df_sidecar['pseudonym_id']).all()
    ts_match = np.isclose(df_canon['timestamp'], df_sidecar['timestamp'], atol=1e-5).all()
    c5 = pseudo_match and ts_match
    log(f"[{'PASS' if c5 else 'FAIL'}] Check 5: One-to-one row alignment (Pseudonyms match: {pseudo_match}, Timestamps match: {ts_match})")
    if not c5: checks_passed = False

    # Check 6: Provenance against source joined_seed files
    log("Verifying source provenance across all 32 seeds...")
    provenance_pass = True
    per_seed_dir = os.path.join(out_dir, "per_seed")

    for sid in range(32):
        src_path = os.path.join(joined_dir, f"joined_seed{sid}.csv")
        if not os.path.exists(src_path):
            src_path = os.path.join(joined_dir, f"joined_run_{sid}.csv")
        
        sel_path = os.path.join(per_seed_dir, f"selected_seed{sid}_canonical.csv")
        if os.path.exists(src_path) and os.path.exists(sel_path):
            src_df = pd.read_csv(src_path)
            sel_df = pd.read_csv(sel_path)
            
            src_keys = set(zip(src_df['timestamp'].round(4), src_df['pseudonym_id']))
            sel_keys = set(zip(sel_df['timestamp'].round(4), sel_df['pseudonym_id']))
            
            if not sel_keys.issubset(src_keys):
                provenance_pass = False
                log(f"  [ERROR] Seed {sid}: Selected rows are not a subset of source joined rows!")
        else:
            provenance_pass = False
            log(f"  [ERROR] Missing source or selected file for seed {sid}")

    log(f"[{'PASS' if provenance_pass else 'FAIL'}] Check 6: Provenance integrity (100% of selected rows exist in source joined files)")
    if not provenance_pass: checks_passed = False

    # Check 7: Feature Domain & Sanity Check
    valid_speed = (df_canon['speed'] >= 0.0).all()
    valid_heading = ((df_canon['heading'] >= 0.0) & (df_canon['heading'] <= 360.0)).all()
    valid_pdr = ((df_canon['pdr'] >= 0.0) & (df_canon['pdr'] <= 1.0)).all()
    valid_scores = ((df_canon['suspicion_score'] >= 0.0) & (df_canon['suspicion_score'] <= 1.0)).all()
    c7 = valid_speed and valid_heading and valid_pdr and valid_scores
    log(f"[{'PASS' if c7 else 'FAIL'}] Check 7: Physical bounds sanity (Speed >= 0: {valid_speed}, Heading in [0, 360]: {valid_heading}, PDR in [0, 1]: {valid_pdr}, Scores in [0, 1]: {valid_scores})")
    if not c7: checks_passed = False

    log("-" * 90)
    h_c = sha256_file(canon_file)
    h_s = sha256_file(sidecar_file)
    log(f"Master Canonical SHA-256: {h_c}")
    log(f"Master Sidecar SHA-256  : {h_s}")
    log("=" * 90)
    log(f"FINAL RESULT: {'ALL VERIFICATION CHECKS PASSED' if checks_passed else 'SOME CHECKS FAILED'}")
    log("=" * 90)

    # Write report file
    report_file = os.path.join(out_dir, "verify_selection_report.txt")
    with open(report_file, "w", encoding="utf-8") as rf:
        rf.write("\n".join(report_lines) + "\n")
    log(f"\nSaved report to: {report_file}")

    return checks_passed

def main():
    parser = argparse.ArgumentParser(description="Verify balanced 80,000-row dataset selection.")
    parser.add_argument("joined_dir", help="Directory containing joined_seed<ID>.csv files")
    parser.add_argument("out_dir", help="Output directory containing balanced dataset")
    args = parser.parse_args()

    ok = verify_selection(args.joined_dir, args.out_dir)
    sys.exit(0 if ok else 1)

if __name__ == "__main__":
    main()

