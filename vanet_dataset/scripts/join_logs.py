#!/usr/bin/env python3
"""
join_logs.py — Pure deterministic join of simulation logs for VANET Sybil dataset.
RULE: NEVER synthesize, interpolate, or randomly generate any values.
Input: fog_run_{run_id}.csv and gt_run_{run_id}.csv
Output:
  - Full 46-column dataset
  - Canonical 27-column dataset (vanet_dataset_canonical.csv)
  - Sidecar diagnostics dataset (vanet_sidecar_groundtruth_diagnostics.csv)
"""

import sys
import os
import glob
import pandas as pd
import numpy as np

FINAL_COLUMNS = [
    "pseudonym_id", "run_id", "density", "timestamp",
    "x", "y", "speed", "heading", "lane_index",
    "acceleration", "edge_id", "lane_id", "rsu_id", "dist_to_rsu",
    "rssi", "pdr", "e2e_delay", "beacon_interval", "beacon_cv", "neighbor_count",
    "vdf_difficulty_T", "vdf_solve_time", "vdf_expected_time", "vdf_age",
    "vdf_score", "spatial_score", "temporal_score", "history_score",
    "w_vdf", "w_spatial", "w_temporal", "w_history",
    "suspicion_score", "t_ss", "l1_flag",
    "label",
    "gt_vehicle_id", "gt_vehicle_uid", "gt_is_ghost", "gt_n_concurrent",
    "gt_attack_profile", "gt_intensity", "gt_pool_slot", "gt_cpu_factor", "gt_true_x", "gt_true_y"
]

CANONICAL_COLUMNS = [
    "pseudonym_id", "timestamp",
    "x", "y", "speed", "heading", "acceleration",
    "lane_id", "rsu_id", "dist_to_rsu",
    "rssi", "pdr", "e2e_delay", "neighbor_count",
    "vdf_solve_time", "vdf_expected_time",
    "vdf_score", "spatial_score", "temporal_score", "history_score",
    "w_vdf", "w_spatial", "w_temporal", "w_history",
    "suspicion_score", "t_ss", "label"
]

SIDECAR_COLUMNS = [
    "pseudonym_id", "timestamp",
    "run_id", "density", "lane_index", "edge_id",
    "beacon_interval", "beacon_cv", "vdf_difficulty_T", "vdf_age", "l1_flag",
    "gt_vehicle_id", "gt_vehicle_uid", "gt_is_ghost", "gt_n_concurrent",
    "gt_attack_profile", "gt_intensity", "gt_pool_slot", "gt_cpu_factor",
    "gt_true_x", "gt_true_y"
]

def split_and_save_canonical_sidecar(df, base_path):
    """Saves both canonical 27-col and sidecar datasets derived from the full joined dataframe."""
    dir_name = os.path.dirname(os.path.abspath(base_path))
    file_name = os.path.basename(base_path)
    
    canon_cols = [c for c in CANONICAL_COLUMNS if c in df.columns]
    sidecar_cols = [c for c in SIDECAR_COLUMNS if c in df.columns]
    
    df_canon = df[canon_cols].copy()
    df_sidecar = df[sidecar_cols].copy()
    
    # Standard output paths
    canon_path = os.path.join(dir_name, file_name.replace(".csv", "_canonical.csv"))
    sidecar_path = os.path.join(dir_name, file_name.replace(".csv", "_sidecar_groundtruth_diagnostics.csv"))
    
    df_canon.to_csv(canon_path, index=False)
    df_sidecar.to_csv(sidecar_path, index=False)
    print(f"  -> Canonical 27-column file ({len(df_canon.columns)} cols, {len(df_canon)} rows): {canon_path}")
    print(f"  -> Sidecar diagnostics file ({len(df_sidecar.columns)} cols, {len(df_sidecar)} rows): {sidecar_path}")
    return canon_path, sidecar_path

def join_run_logs(fog_file, gt_file):
    if not os.path.exists(fog_file):
        raise FileNotFoundError(f"Fog log file not found: {fog_file}")
    if not os.path.exists(gt_file):
        raise FileNotFoundError(f"GT log file not found: {gt_file}")

    df_fog = pd.read_csv(fog_file)
    df_gt = pd.read_csv(gt_file)

    if df_fog.empty:
        print(f"Warning: Fog log {fog_file} is empty.")
        return pd.DataFrame(columns=FINAL_COLUMNS)

    # Standardize join key types: round timestamp to integer seconds
    df_fog['ts_key'] = df_fog['timestamp'].round().astype(int)
    df_gt['ts_key'] = df_gt['timestamp'].round().astype(int)
    df_fog['pseudo_key'] = df_fog['pseudonym_id'].astype(str).str.strip()
    df_gt['pseudo_key'] = df_gt['pseudonym_id'].astype(str).str.strip()

    # Drop duplicate gt rows if any exist for the same (ts_key, pseudo_key)
    df_gt_clean = df_gt.drop_duplicates(subset=['ts_key', 'pseudo_key'])

    # Deterministic inner join
    merged = pd.merge(df_fog, df_gt_clean, on=['ts_key', 'pseudo_key'], suffixes=('', '_gt'))

    n_fog = len(df_fog)
    n_gt = len(df_gt_clean)
    n_matched = len(merged)
    n_dropped = n_fog - n_matched

    print(f"Join accounting: Fog rows = {n_fog}, GT rows = {n_gt}, Matched rows = {n_matched}, Dropped rows = {n_dropped}")

    if n_dropped > 0:
        # Find which fog rows did not match GT
        fog_merged_left = pd.merge(df_fog, df_gt_clean[['ts_key', 'pseudo_key', 'gt_vehicle_id']], on=['ts_key', 'pseudo_key'], how='left')
        dropped_df = fog_merged_left[fog_merged_left['gt_vehicle_id'].isna()]
        print(f"--- LIST OF DROPPED FOG ROWS ({len(dropped_df)}) ---")
        for idx, row in dropped_df.iterrows():
            print(f"Timestamp: {row['timestamp']:.1f}, Pseudonym: {row['pseudonym_id']}, Reason: Vehicle departed before next integer GT log")
        dropped_csv = fog_file.replace("fog_run_", "dropped_rows_run_")
        dropped_df[['timestamp', 'pseudonym_id', 'rsu_id', 'speed']].to_csv(dropped_csv, index=False)
        print(f"Dropped rows saved to {dropped_csv}")

    # Select and order columns
    out = merged[FINAL_COLUMNS].copy()

    # Sort strictly by (run_id, timestamp, pseudonym_id)
    out = out.sort_values(by=['run_id', 'timestamp', 'pseudonym_id']).reset_index(drop=True)
    return out

def main():
    if len(sys.argv) < 3:
        # Default mode: join all runs found in raw_logs directory
        raw_dir = sys.argv[1] if len(sys.argv) > 1 else "vanet_dataset/raw_logs"
        out_csv = "vanet_dataset/dataset/vanet_full.csv"
        fog_files = sorted(glob.glob(os.path.join(raw_dir, "fog_run_*.csv")))
        if not fog_files:
            # Fallback search in examples/veins/raw_logs
            raw_dir = "examples/veins/raw_logs"
            fog_files = sorted(glob.glob(os.path.join(raw_dir, "fog_run_*.csv")))
        
        all_dfs = []
        for f in fog_files:
            run_id = os.path.basename(f).replace("fog_run_", "").replace(".csv", "")
            gt_file = os.path.join(raw_dir, f"gt_run_{run_id}.csv")
            if os.path.exists(gt_file):
                print(f"Joining run {run_id}...")
                df = join_run_logs(f, gt_file)
                all_dfs.append(df)
        
        if all_dfs:
            combined = pd.concat(all_dfs, ignore_index=True)
            combined = combined.sort_values(by=['run_id', 'timestamp', 'pseudonym_id']).reset_index(drop=True)
            os.makedirs(os.path.dirname(out_csv), exist_ok=True)
            combined.to_csv(out_csv, index=False)
            print(f"Successfully written {len(combined)} rows to {out_csv}")
            
            # Write canonical and sidecar for the combined dataset
            canon_combined = os.path.join(os.path.dirname(out_csv), "vanet_dataset_canonical.csv")
            sidecar_combined = os.path.join(os.path.dirname(out_csv), "vanet_sidecar_groundtruth_diagnostics.csv")
            combined[CANONICAL_COLUMNS].to_csv(canon_combined, index=False)
            combined[SIDECAR_COLUMNS].to_csv(sidecar_combined, index=False)
            print(f"Wrote canonical dataset to {canon_combined}")
            print(f"Wrote sidecar diagnostics to {sidecar_combined}")
        else:
            print("No raw logs found to join.")
    else:
        fog_file = sys.argv[1]
        gt_file = sys.argv[2]
        out_csv = sys.argv[3] if len(sys.argv) > 3 else "joined.csv"
        df = join_run_logs(fog_file, gt_file)
        os.makedirs(os.path.dirname(os.path.abspath(out_csv)), exist_ok=True)
        df.to_csv(out_csv, index=False)
        print(f"Joined {len(df)} rows to {out_csv}")
        
        # Split and save canonical and sidecar
        split_and_save_canonical_sidecar(df, out_csv)

if __name__ == "__main__":
    main()
