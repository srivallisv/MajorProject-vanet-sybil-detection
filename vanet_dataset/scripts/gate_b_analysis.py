#!/usr/bin/env python3
"""
gate_b_analysis.py — Comprehensive analysis script for Gate (b) review.
Calculates:
1. Re-measured fleet metrics with consistent definitions:
   - Total fleet vehicles & vehicle-seconds
   - Vehicle-seconds observed
   - Fleet coverage %
   - % of vehicles observed >= once
2. Observation bias cluster bootstrap (resampling whole vehicles, B=2000)
3. Nakagami LOS PDR and RSSI vs true SUMO-frame distance
4. Attackers observed per profile
5. GPS error distribution (median, p95, p99, max)
6. VDF solve time ratio (Ta/Te) breakdowns:
   - Genuine vs Attacker
   - By CPU class / profile
   - Layer-1 flag rates
7. Speed distribution (observed vs all fleet)
8. E2E delay statistics (min, median, p95 for genuine vs attacker)
"""

import sys
import os
import numpy as np
import pandas as pd

def analyze_gate_b(dataset_csv, gt_csv, rsu_csv=None):
    print("=====================================================================")
    print("                    GATE (b) COMPREHENSIVE ANALYSIS                  ")
    print("=====================================================================")
    
    df = pd.read_csv(dataset_csv)
    gt = pd.read_csv(gt_csv)
    rsu = pd.read_csv(rsu_csv) if rsu_csv and os.path.exists(rsu_csv) else None

    # Filter strictly to measurement window [120, 420] s
    df_win = df[(df['timestamp'] >= 120.0) & (df['timestamp'] <= 420.0)].copy()
    gt_win = gt[(gt['timestamp'] >= 120.0) & (gt['timestamp'] <= 420.0)].copy()

    # ---------------------------------------------------------
    # 1. CONSISTENT COVERAGE METRICS
    # ---------------------------------------------------------
    print("\n--- 1. COVERAGE METRICS (Measurement Window [120, 420] s) ---")
    
    gt_win_unique = gt_win.drop_duplicates(subset=['timestamp', 'gt_vehicle_id'])
    total_fleet_vehs = gt_win_unique['gt_vehicle_id'].nunique()
    gen_gt_vehs = set(gt_win_unique[gt_win_unique['label'] == 'Genuine']['gt_vehicle_id'].unique())
    syb_gt_vehs = set(gt_win_unique[gt_win_unique['label'] == 'Sybil']['gt_vehicle_id'].unique())
    
    total_fleet_veh_secs = len(gt_win_unique)
    gen_fleet_veh_secs = len(gt_win_unique[gt_win_unique['label'] == 'Genuine'])
    syb_fleet_veh_secs = len(gt_win_unique[gt_win_unique['label'] == 'Sybil'])

    obs_win_unique = df_win.drop_duplicates(subset=['timestamp', 'gt_vehicle_id'])
    obs_total_veh_secs = len(obs_win_unique)
    obs_gen_veh_secs = len(obs_win_unique[obs_win_unique['label'] == 'Genuine'])
    obs_syb_veh_secs = len(obs_win_unique[obs_win_unique['label'] == 'Sybil'])

    fleet_cov_pct = (obs_total_veh_secs / total_fleet_veh_secs) * 100.0 if total_fleet_veh_secs > 0 else 0.0
    gen_fleet_cov_pct = (obs_gen_veh_secs / gen_fleet_veh_secs) * 100.0 if gen_fleet_veh_secs > 0 else 0.0
    syb_fleet_cov_pct = (obs_syb_veh_secs / syb_fleet_veh_secs) * 100.0 if syb_fleet_veh_secs > 0 else 0.0

    obs_vehs = set(df_win['gt_vehicle_id'].unique())
    gen_obs_vehs = obs_vehs.intersection(gen_gt_vehs)
    syb_obs_vehs = obs_vehs.intersection(syb_gt_vehs)

    veh_obs_once_pct = (len(obs_vehs) / total_fleet_vehs) * 100.0 if total_fleet_vehs > 0 else 0.0
    gen_veh_obs_once_pct = (len(gen_obs_vehs) / len(gen_gt_vehs)) * 100.0 if len(gen_gt_vehs) > 0 else 0.0
    syb_veh_obs_once_pct = (len(syb_obs_vehs) / len(syb_gt_vehs)) * 100.0 if len(syb_gt_vehs) > 0 else 0.0

    print(f"Total Fleet Vehicles in Window:       {total_fleet_vehs} (Genuine: {len(gen_gt_vehs)}, Attacker: {len(syb_gt_vehs)})")
    print(f"Total Fleet Vehicle-Seconds:          {total_fleet_veh_secs} (Genuine: {gen_fleet_veh_secs}, Attacker: {syb_fleet_veh_secs})")
    print(f"Observed Vehicle-Seconds:             {obs_total_veh_secs} (Genuine: {obs_gen_veh_secs}, Attacker: {obs_syb_veh_secs})")
    print(f"Fleet Coverage %:                     {fleet_cov_pct:.2f}% (Genuine: {gen_fleet_cov_pct:.2f}%, Attacker: {syb_fleet_cov_pct:.2f}%)")
    print(f"Vehicles Observed >= Once:            {len(obs_vehs)}/{total_fleet_vehs} ({veh_obs_once_pct:.2f}%)")
    print(f"  - Genuine Observed >= Once:         {len(gen_obs_vehs)}/{len(gen_gt_vehs)} ({gen_veh_obs_once_pct:.2f}%)")
    print(f"  - Attacker Observed >= Once:        {len(syb_obs_vehs)}/{len(syb_gt_vehs)} ({syb_veh_obs_once_pct:.2f}%)")
    
    # ---------------------------------------------------------
    # 2. OBSERVATION BIAS CLUSTER BOOTSTRAP (Resampling Whole Vehicles)
    # ---------------------------------------------------------
    print("\n--- 2. OBSERVATION BIAS CLUSTER BOOTSTRAP (B=2,000 Resamples) ---")
    veh_stats = []
    for vid, group in gt_win_unique.groupby('gt_vehicle_id'):
        total_s = len(group)
        label = group['label'].iloc[0]
        obs_s = len(obs_win_unique[obs_win_unique['gt_vehicle_id'] == vid])
        veh_stats.append({
            'vehicle_id': vid,
            'label': label,
            'total_secs': total_s,
            'obs_secs': obs_s,
            'rate': obs_s / total_s if total_s > 0 else 0.0
        })
    df_vstats = pd.DataFrame(veh_stats)
    
    np.random.seed(42)
    B = 2000
    gen_list = df_vstats[df_vstats['label'] == 'Genuine'].to_dict('records')
    syb_list = df_vstats[df_vstats['label'] == 'Sybil'].to_dict('records')
    
    boot_diffs = []
    for _ in range(B):
        sample_gen = [gen_list[i] for i in np.random.randint(0, len(gen_list), size=len(gen_list))]
        sample_syb = [syb_list[i] for i in np.random.randint(0, len(syb_list), size=len(syb_list))]
        
        gen_obs = sum(x['obs_secs'] for x in sample_gen)
        gen_tot = sum(x['total_secs'] for x in sample_gen)
        syb_obs = sum(x['obs_secs'] for x in sample_syb)
        syb_tot = sum(x['total_secs'] for x in sample_syb)
        
        r_gen = gen_obs / gen_tot if gen_tot > 0 else 0.0
        r_syb = syb_obs / syb_tot if syb_tot > 0 else 0.0
        boot_diffs.append(r_gen - r_syb)
    
    ci_low = np.percentile(boot_diffs, 2.5)
    ci_high = np.percentile(boot_diffs, 97.5)
    mean_diff = np.mean(boot_diffs)
    includes_zero = (ci_low <= 0.0 <= ci_high)

    print(f"Genuine Pooled Obs Rate:              {gen_fleet_cov_pct:.2f}%")
    print(f"Attacker Pooled Obs Rate:             {syb_fleet_cov_pct:.2f}%")
    print(f"Difference (Genuine - Attacker):      {mean_diff * 100.0:+.2f}%")
    print(f"95% Bootstrap CI of Difference:       [{ci_low * 100.0:+.2f}%, {ci_high * 100.0:+.2f}%]")
    print(f"CI Includes 0:                        {includes_zero} -> {'PASS (No observation bias)' if includes_zero else 'FAIL'}")

    # ---------------------------------------------------------
    # 3. ATTACKERS OBSERVED PER PROFILE
    # ---------------------------------------------------------
    print("\n--- 3. ATTACKERS OBSERVED PER PROFILE (from Dataset) ---")
    syb_obs_df = df_win[df_win['label'] == 'Sybil']
    profiles = gt_win[gt_win['label'] == 'Sybil'].groupby('gt_vehicle_id')['gt_attack_profile'].first()
    gt_prof_counts = profiles.value_counts()
    
    obs_profiles = syb_obs_df.groupby('gt_vehicle_id')['gt_attack_profile'].first().value_counts()
    for prof in sorted(gt_prof_counts.index):
        total_p = gt_prof_counts.get(prof, 0)
        obs_p = obs_profiles.get(prof, 0)
        print(f"  {prof:<22}: {obs_p}/{total_p} observed ({obs_p/total_p*100.0:.1f}%)")

    # ---------------------------------------------------------
    # 4. NAKAGAMI LOS PDR & RSSI VS DISTANCE (SUMO Coordinates)
    # ---------------------------------------------------------
    print("\n--- 4. NAKAGAMI LOS PDR AND RSSI VS DISTANCE (SUMO Frame) ---")
    # Junction coordinates in SUMO frame: C2=(400, 400), E2=(800, 400), D4=(600, 800)
    rsu_coords = {0: (400.0, 400.0), 1: (800.0, 400.0), 2: (600.0, 800.0)}
    gen_rows = df_win[df_win['label'] == 'Genuine'].copy()
    
    los_rows = []
    for idx, row in gen_rows.iterrows():
        rx, ry = rsu_coords[int(row['rsu_id'])]
        dx = abs(row['x'] - rx)
        dy = abs(row['y'] - ry)
        if dx <= 12.0 or dy <= 12.0:
            los_rows.append(row)
    
    df_los = pd.DataFrame(los_rows)
    print(f"Identified {len(df_los)} genuine LOS observations along grid corridors.")
    
    bins = [0, 50, 100, 150, 200, 250, 300, 350, 400, 500, 700]
    df_los['dist_bin'] = pd.cut(df_los['dist_to_rsu'], bins=bins)
    los_summary = df_los.groupby('dist_bin', observed=False).agg(
        n_samples=('rssi', 'count'),
        mean_pdr=('pdr', 'mean'),
        mean_rssi=('rssi', 'mean'),
        std_rssi=('rssi', 'std')
    ).reset_index()
    print(los_summary.to_string(index=False))

    # ---------------------------------------------------------
    # 5. GPS SENSOR ERROR MODEL VERIFICATION
    # ---------------------------------------------------------
    print("\n--- 5. SENSOR ERROR MODEL VERIFICATION (AR(1) + 0.5% Multipath) ---")
    gen_pos_err = np.hypot(gen_rows['x'] - gen_rows['gt_true_x'], gen_rows['y'] - gen_rows['gt_true_y'])
    median_err = np.median(gen_pos_err)
    p95_err = np.percentile(gen_pos_err, 95)
    p99_err = np.percentile(gen_pos_err, 99)
    max_err = np.max(gen_pos_err)
    print(f"Median Genuine Error:   {median_err:.2f} m (Target: 2.0 - 4.0 m)")
    print(f"p95 Genuine Error:      {p95_err:.2f} m")
    print(f"p99 Genuine Error:      {p99_err:.2f} m (Target: < 15.0 m)")
    print(f"Max Genuine Error:      {max_err:.2f} m (Includes multipath spikes)")

    # ---------------------------------------------------------
    # 6. VDF SOLVE TIME RATIO (Ta/Te) BREAKDOWN
    # ---------------------------------------------------------
    print("\n--- 6. VDF SOLVE TIME RATIO (Ta / Te) BREAKDOWN ---")
    valid_vdf = df_win[df_win['vdf_solve_time'].notna() & df_win['vdf_expected_time'].notna()].copy()
    valid_vdf['ta_te_ratio'] = valid_vdf['vdf_solve_time'] / valid_vdf['vdf_expected_time']
    print(f"Rows with Valid VDF Proof: {len(valid_vdf)} / {len(df_win)} ({len(valid_vdf)/len(df_win)*100.0:.1f}%)")
    
    if not valid_vdf.empty:
        gen_vdf = valid_vdf[valid_vdf['label'] == 'Genuine']
        syb_vdf = valid_vdf[valid_vdf['label'] == 'Sybil']
        print(f"  Genuine Mean Ta/Te:    {gen_vdf['ta_te_ratio'].mean():.4f} (std={gen_vdf['ta_te_ratio'].std():.4f}, N={len(gen_vdf)})")
        print(f"  Attacker Mean Ta/Te:   {syb_vdf['ta_te_ratio'].mean():.4f} (std={syb_vdf['ta_te_ratio'].std():.4f}, N={len(syb_vdf)})")
        
        print("\n  Mean Ta/Te by Attack Profile:")
        for prof, grp in valid_vdf.groupby('gt_attack_profile'):
            print(f"    {prof:<22}: Mean Ta/Te = {grp['ta_te_ratio'].mean():.4f} (N={len(grp)})")

    # ---------------------------------------------------------
    # 7. LAYER-1 FLAG RATE PER ATTACK PROFILE
    # ---------------------------------------------------------
    print("\n--- 7. LAYER-1 FLAG RATE PER PROFILE ---")
    for prof, grp in df_win.groupby('gt_attack_profile'):
        flag_rate = (grp['l1_flag'] == 1).mean() * 100.0
        n_flags = (grp['l1_flag'] == 1).sum()
        print(f"  {prof:<22}: {flag_rate:.2f}% flagged ({n_flags}/{len(grp)})")

    # ---------------------------------------------------------
    # 8. SPEED DISTRIBUTION (Observed vs All Fleet)
    # ---------------------------------------------------------
    print("\n--- 8. SPEED DISTRIBUTION (Observed vs All Fleet) ---")
    all_speeds = gt_win_unique['gt_true_speed'] if 'gt_true_speed' in gt_win_unique.columns else gt_win['gt_true_speed']
    obs_speeds = df_win['speed']
    
    print(f"All Fleet (GT):      Mean = {all_speeds.mean():.2f} m/s, Std = {all_speeds.std():.2f} m/s, % < 0.1 m/s = {(all_speeds < 0.1).mean()*100.0:.2f}%")
    print(f"Observed Fleet:      Mean = {obs_speeds.mean():.2f} m/s, Std = {obs_speeds.std():.2f} m/s, % < 0.1 m/s = {(obs_speeds < 0.1).mean()*100.0:.2f}%")

    # ---------------------------------------------------------
    # 9. E2E DELAY STATISTICS (Genuine vs Attacker)
    # ---------------------------------------------------------
    print("\n--- 9. E2E DELAY (ms) (Genuine vs Attacker) ---")
    gen_delay = gen_rows['e2e_delay'] * 1000.0
    syb_delay = syb_obs_df['e2e_delay'] * 1000.0
    print(f"Genuine Delay (ms):  Min = {gen_delay.min():.2f}, Median = {gen_delay.median():.2f}, p95 = {np.percentile(gen_delay, 95):.2f}, Max = {gen_delay.max():.2f}")
    print(f"Attacker Delay (ms): Min = {syb_delay.min():.2f}, Median = {syb_delay.median():.2f}, p95 = {np.percentile(syb_delay, 95):.2f}, Max = {syb_delay.max():.2f}")

    # ---------------------------------------------------------
    # 10. THRESHOLD CLIPPING & WEIGHT SATURATION
    # ---------------------------------------------------------
    print("\n--- 10. SUSPICION THRESHOLD & WEIGHT SATURATION ---")
    lower_clip_share = (df_win['t_ss'] <= 0.3501).mean() * 100.0
    upper_clip_share = (df_win['t_ss'] >= 0.7499).mean() * 100.0
    sat_weights = ((df_win['w_vdf'] > 0.99) | (df_win['w_spatial'] > 0.99) | (df_win['w_temporal'] > 0.99) | (df_win['w_history'] > 0.99)).mean() * 100.0
    print(f"Rows with t_ss at lower clip (0.35): {lower_clip_share:.2f}%")
    print(f"Rows with t_ss at upper clip (0.75): {upper_clip_share:.2f}%")
    print(f"Rows with weight saturation (>0.99): {sat_weights:.2f}%")

    # ---------------------------------------------------------
    # 11. FLEET CONCURRENCY & ROW COUNT RECONCILIATION
    # ---------------------------------------------------------
    print("\n--- 11. CONCURRENT VEHICLES OVER TIME [120, 420] ---")
    fleet_concurrent = gt_win.groupby('timestamp')['gt_vehicle_id'].nunique()
    print(f"Fleet Concurrent Vehicles (from GT): Mean = {fleet_concurrent.mean():.2f}, Min = {fleet_concurrent.min()}, Max = {fleet_concurrent.max()}")
    dev = abs(fleet_concurrent.mean() - 100.0) / 100.0 * 100.0
    print(f"Deviation from Target N=100:          {dev:.2f}% (Target: <= 5.0%)")

    # Attacker share per second
    atk_per_sec = []
    for ts, grp in gt_win.groupby('timestamp'):
        n_tot = grp['gt_vehicle_id'].nunique()
        n_atk = grp[grp['label'] == 'Sybil']['gt_vehicle_id'].nunique()
        if n_tot > 0: atk_per_sec.append(n_atk / n_tot * 100.0)
    atk_arr = np.array(atk_per_sec)
    print(f"Per-Second Attacker Share (%):        Mean = {atk_arr.mean():.2f}%, Min = {atk_arr.min():.2f}%, Max = {atk_arr.max():.2f}%")

if __name__ == '__main__':
    if len(sys.argv) < 3:
        print("Usage: python gate_b_analysis.py <dataset_csv> <gt_csv> [rsu_csv]")
        sys.exit(1)
    dataset_csv = sys.argv[1]
    gt_csv = sys.argv[2]
    rsu_csv = sys.argv[3] if len(sys.argv) > 3 else None
    analyze_gate_b(dataset_csv, gt_csv, rsu_csv)
