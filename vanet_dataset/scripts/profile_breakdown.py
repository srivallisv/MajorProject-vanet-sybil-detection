import pandas as pd
import numpy as np

df = pd.read_csv('vanet_dataset/dataset/vanet_N100_run0.csv')
gt = pd.read_csv('examples/veins/raw_logs/gt_run_0.csv')

df_win = df[(df['timestamp'] >= 120.0) & (df['timestamp'] <= 420.0)].copy()
gt_win = gt[(gt['timestamp'] >= 120.0) & (gt['timestamp'] <= 420.0)].copy()

gt_u = gt_win.drop_duplicates(subset=['timestamp', 'gt_vehicle_id'])
obs_u = df_win.drop_duplicates(subset=['timestamp', 'gt_vehicle_id'])

profiles = sorted(gt_u['gt_attack_profile'].unique())
print(f"{'Profile':<20} | {'Fleet Veh-Sec':<15} | {'Obs Veh-Sec':<15} | {'Obs Rate (%)':<12}")
print('-' * 70)
for p in profiles:
    f_cnt = len(gt_u[gt_u['gt_attack_profile'] == p])
    o_cnt = len(obs_u[obs_u['gt_attack_profile'] == p])
    rate = (o_cnt / f_cnt) * 100 if f_cnt > 0 else 0
    print(f"{p:<20} | {f_cnt:<15} | {o_cnt:<15} | {rate:<12.2f}")

print("\n--- Rows per second over time (first 10 seconds of measurement window) ---")
rps = df_win.groupby('timestamp').size()
print(rps.head(10))

print("\n--- First 40 rows at t=120s ---")
cols_to_show = ['pseudonym_id', 'timestamp', 'x', 'y', 'speed', 'edge_id', 'rsu_id', 'dist_to_rsu', 'rssi', 'pdr', 'vdf_solve_time', 'vdf_expected_time', 'suspicion_score', 'l1_flag', 'label', 'gt_attack_profile']
print(df_win[cols_to_show].head(40).to_string())

