#!/usr/bin/env python3
"""
build_balanced_dataset.py
Builds an exactly balanced 80,000-row dataset across all 32 seeds from joined run files.
Default: 2,500 rows per seed (1,250 Genuine, 1,250 Sybil) across 32 seeds = 80,000 rows.
Produces:
  - vanet_balanced_80k_canonical.csv (80,000 rows, 27 columns, NO gt_* columns)
  - vanet_balanced_80k_sidecar.csv (80,000 rows, sidecar diagnostic columns aligned 1-to-1)
  - per-seed selected files in out_dir/per_seed/
  - seed_summary.csv in out_dir
"""

import os
import sys
import argparse
import hashlib
import pandas as pd
import numpy as np

# Canonical 27 columns (frozen schema)
CANONICAL_COLUMNS = [
    'pseudonym_id', 'timestamp', 'x', 'y', 'speed', 'heading', 'acceleration',
    'lane_id', 'rsu_id', 'dist_to_rsu', 'rssi', 'pdr', 'e2e_delay',
    'neighbor_count', 'vdf_solve_time', 'vdf_expected_time', 'vdf_score',
    'spatial_score', 'temporal_score', 'history_score', 'w_vdf', 'w_spatial',
    'w_temporal', 'w_history', 'suspicion_score', 't_ss', 'label'
]

# Sidecar diagnostic columns
SIDECAR_COLUMNS = [
    'pseudonym_id', 'timestamp', 'run_id', 'density', 'lane_index', 'edge_id',
    'beacon_interval', 'beacon_cv', 'vdf_difficulty_T', 'vdf_age', 'l1_flag',
    'gt_vehicle_id', 'gt_vehicle_uid', 'gt_is_ghost', 'gt_n_concurrent',
    'gt_attack_profile', 'gt_intensity', 'gt_pool_slot', 'gt_cpu_factor',
    'gt_true_x', 'gt_true_y'
]

def sha256_file(filepath):
    if not os.path.exists(filepath):
        return "MISSING"
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()

def build_balanced_dataset(joined_dir, registry_csv, out_dir, rows_per_seed=2500):
    print("=" * 90)
    print("           BALANCED 80,000-ROW DATASET BUILDER (32 SEEDS)")
    print("=" * 90)
    print(f"Joined source directory : {os.path.abspath(joined_dir)}")
    print(f"Seed registry           : {os.path.abspath(registry_csv)}")
    print(f"Output directory        : {os.path.abspath(out_dir)}")
    print(f"Rows per seed           : {rows_per_seed} ({rows_per_seed//2} Genuine / {rows_per_seed//2} Sybil)")
    print("-" * 90)

    if not os.path.exists(registry_csv):
        raise FileNotFoundError(f"Seed registry not found: {registry_csv}")
    
    df_reg = pd.read_csv(registry_csv)
    total_seeds = len(df_reg)
    target_genuine_per_seed = rows_per_seed // 2
    target_sybil_per_seed = rows_per_seed - target_genuine_per_seed

    per_seed_dir = os.path.join(out_dir, "per_seed")
    os.makedirs(per_seed_dir, exist_ok=True)

    all_selected_canonical = []
    all_selected_sidecar = []
    seed_summaries = []

    for idx, row in df_reg.iterrows():
        sid = int(row['seed_id'])
        density = int(row['density'])
        mix = str(row['mix_name'])

        # Locate joined file
        joined_path = os.path.join(joined_dir, f"joined_seed{sid}.csv")
        if not os.path.exists(joined_path):
            # Check alternative naming
            alt_path = os.path.join(joined_dir, f"joined_run_{sid}.csv")
            if os.path.exists(alt_path):
                joined_path = alt_path
            else:
                raise FileNotFoundError(f"Missing joined CSV for seed {sid}: {joined_path}")

        df = pd.read_csv(joined_path)
        total_rows = len(df)

        # Split into classes
        df_gen = df[df['label'] == 'Genuine']
        df_syb = df[df['label'] == 'Sybil']

        n_gen = len(df_gen)
        n_syb = len(df_syb)

        if n_gen < target_genuine_per_seed:
            raise ValueError(f"Seed {sid}: Insufficient Genuine rows ({n_gen} < {target_genuine_per_seed})")
        if n_syb < target_sybil_per_seed:
            raise ValueError(f"Seed {sid}: Insufficient Sybil rows ({n_syb} < {target_sybil_per_seed})")

        # Deterministic stratified sampling using seed_id as random_state
        sample_gen = df_gen.sample(n=target_genuine_per_seed, random_state=sid, replace=False)
        sample_syb = df_syb.sample(n=target_sybil_per_seed, random_state=sid + 10000, replace=False)

        # Combine and sort by timestamp to preserve temporal continuity
        selected_seed_df = pd.concat([sample_gen, sample_syb], ignore_index=True)
        selected_seed_df = selected_seed_df.sort_values(by=['timestamp', 'pseudonym_id']).reset_index(drop=True)

        # Slice canonical and sidecar
        canon_cols = [c for c in CANONICAL_COLUMNS if c in selected_seed_df.columns]
        sidecar_cols = [c for c in SIDECAR_COLUMNS if c in selected_seed_df.columns]

        # Ensure run_id and density exist in sidecar
        if 'run_id' not in selected_seed_df.columns:
            selected_seed_df['run_id'] = sid
        if 'density' not in selected_seed_df.columns:
            selected_seed_df['density'] = density

        df_canon = selected_seed_df[canon_cols].copy()
        df_sidecar = selected_seed_df[sidecar_cols].copy()

        # Save per-seed selected files
        p_seed_canon = os.path.join(per_seed_dir, f"selected_seed{sid}_canonical.csv")
        p_seed_sidecar = os.path.join(per_seed_dir, f"selected_seed{sid}_sidecar.csv")
        p_seed_full = os.path.join(per_seed_dir, f"selected_seed{sid}_full.csv")

        df_canon.to_csv(p_seed_canon, index=False)
        df_sidecar.to_csv(p_seed_sidecar, index=False)
        selected_seed_df.to_csv(p_seed_full, index=False)

        all_selected_canonical.append(df_canon)
        all_selected_sidecar.append(df_sidecar)

        gen_rate = (target_genuine_per_seed / n_gen) * 100.0
        syb_rate = (target_sybil_per_seed / n_syb) * 100.0

        seed_summaries.append({
            'seed_id': sid,
            'density': density,
            'mix_name': mix,
            'total_rows': total_rows,
            'total_genuine': n_gen,
            'total_sybil': n_syb,
            'selected_rows': len(selected_seed_df),
            'selected_genuine': target_genuine_per_seed,
            'selected_sybil': target_sybil_per_seed,
            'genuine_rate_pct': f"{gen_rate:.2f}%",
            'sybil_rate_pct': f"{syb_rate:.2f}%"
        })

        print(f"Seed {sid:>2} (N={density:>3}, {mix:<16}): Total={total_rows:>6,d} (Gen={n_gen:>5,d}, Syb={n_syb:>5,d}) -> Selected 2,500 (1,250 Gen / 1,250 Syb)")

    # Concatenate master balanced datasets
    master_canonical = pd.concat(all_selected_canonical, ignore_index=True)
    master_sidecar = pd.concat(all_selected_sidecar, ignore_index=True)

    master_canon_path = os.path.join(out_dir, "vanet_balanced_80k_canonical.csv")
    master_sidecar_path = os.path.join(out_dir, "vanet_balanced_80k_sidecar.csv")
    
    # Also save standard root names for convenience
    alt_canon_path = os.path.join(out_dir, "canonical_80k.csv")
    alt_sidecar_path = os.path.join(out_dir, "sidecar_80k.csv")

    master_canonical.to_csv(master_canon_path, index=False)
    master_sidecar.to_csv(master_sidecar_path, index=False)
    master_canonical.to_csv(alt_canon_path, index=False)
    master_sidecar.to_csv(alt_sidecar_path, index=False)

    # Save seed_summary.csv
    df_summary = pd.DataFrame(seed_summaries)
    summary_path = os.path.join(out_dir, "seed_summary.csv")
    df_summary.to_csv(summary_path, index=False)

    h_canon = sha256_file(master_canon_path)
    h_sidecar = sha256_file(master_sidecar_path)

    print("\n" + "=" * 90)
    print("                    BUILD COMPLETE: SUMMARY")
    print("=" * 90)
    print(f"Total seeds processed      : {total_seeds}")
    print(f"Master Canonical rows      : {len(master_canonical):,d} (Cols: {len(master_canonical.columns)})")
    print(f"Master Sidecar rows        : {len(master_sidecar):,d} (Cols: {len(master_sidecar.columns)})")
    print(f"Total Genuine rows         : {(master_canonical['label'] == 'Genuine').sum():,d} (50.0%)")
    print(f"Total Sybil rows           : {(master_canonical['label'] == 'Sybil').sum():,d} (50.0%)")
    print(f"Master Canonical Path      : {master_canon_path}")
    print(f"  SHA-256                  : {h_canon}")
    print(f"Master Sidecar Path        : {master_sidecar_path}")
    print(f"  SHA-256                  : {h_sidecar}")
    print(f"Seed Summary Path          : {summary_path}")
    print("=" * 90)

    # Print the full seed_summary.csv table
    print("\n--- SEED_SUMMARY.CSV ---")
    print(df_summary.to_string(index=False))
    print("------------------------\n")

    return master_canon_path, master_sidecar_path, summary_path

def main():
    parser = argparse.ArgumentParser(description="Build balanced 80,000-row VANET dataset across 32 seeds.")
    parser.add_argument("joined_dir", help="Directory containing joined_seed<ID>.csv files")
    parser.add_argument("seed_registry", help="Path to seed_registry.csv")
    parser.add_argument("out_dir", help="Output directory for balanced dataset")
    parser.add_argument("--rows_per_seed", type=int, default=2500, help="Rows to sample per seed (default: 2500)")
    args = parser.parse_args()

    build_balanced_dataset(args.joined_dir, args.seed_registry, args.out_dir, args.rows_per_seed)

if __name__ == "__main__":
    main()

