import pandas as pd
import numpy as np

df = pd.read_csv('vanet_dataset/dataset/vanet_N100_run0.csv')
valid_vdf = df[df['vdf_solve_time'].notna() & (df['vdf_expected_time'] > 0)].copy()
valid_vdf['ratio'] = valid_vdf['vdf_solve_time'] / valid_vdf['vdf_expected_time']

print("--- VDF Ratio (Ta / Te) by Label ---")
print(valid_vdf.groupby('label')['ratio'].describe(percentiles=[0.05, 0.50, 0.90, 0.99]))

print("\n--- VDF Ratio (Ta / Te) by Attack Profile ---")
cols = ['count', 'mean', 'std', '5%', '50%', '90%', '99%', 'max']
print(valid_vdf.groupby('gt_attack_profile')['ratio'].describe(percentiles=[0.05, 0.50, 0.90, 0.99])[cols])

print("\n--- Layer-1 Flag Rate per Profile ---")
for p, grp in df.groupby('gt_attack_profile'):
    rate = grp['l1_flag'].mean() * 100
    print(f"{p:<20}: {rate:.2f}% flagged ({grp['l1_flag'].sum()}/{len(grp)})")

print("\n--- Suspicion score when vdf_solve_time is NaN ---")
nan_vdf = df[df['vdf_solve_time'].isna()]
print(f"Count of NaN VDF rows: {len(nan_vdf)}")
print("Suspicion score describe for NaN VDF rows:")
print(nan_vdf['suspicion_score'].describe())

print("\n--- vdf_difficulty_T distribution ---")
print(df['vdf_difficulty_T'].describe(percentiles=[0.05, 0.25, 0.50, 0.75, 0.95]))

print("\n--- Expected Time Check: abs(expected_time - (T*0.0006+0.004)) max deviation ---")
dev = np.abs(df['vdf_expected_time'] - (df['vdf_difficulty_T'] * 0.0006 + 0.004))
print(f"Max deviation: {dev.max():.2e}")

print("\n--- Share of rows with t_ss at lower clip (0.35) ---")
print(f"Share at 0.35: {(df['t_ss'] <= 0.35001).mean() * 100:.2f}%")
print(f"Weight saturation (> 0.99): {(df[['w_vdf', 'w_spatial', 'w_temporal', 'w_history']].max(axis=1) > 0.99).mean() * 100:.2f}%")

