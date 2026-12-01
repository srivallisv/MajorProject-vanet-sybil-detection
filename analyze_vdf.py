import pandas as pd
import numpy as np

df = pd.read_csv('vanet_dataset/dataset/vanet_N100_run0.csv')
syb = df[(df['label'] == 'Sybil') & df['vdf_solve_time'].notna()].copy()
gen = df[(df['label'] == 'Genuine') & df['vdf_solve_time'].notna()].copy()

syb['ratio'] = syb['vdf_solve_time'] / syb['vdf_expected_time']
gen['ratio'] = gen['vdf_solve_time'] / gen['vdf_expected_time']

print('=== ATTACKER Ta/Te RATIO BY PROFILE ===')
for prof, grp in syb.groupby('gt_attack_profile'):
    r = grp['ratio']
    m = grp['gt_n_concurrent']
    print(f'Profile {prof} (n={len(grp)}):')
    print(f'  Ta/Te mean={r.mean():.3f}, median={r.median():.3f}, max={r.max():.3f}, p95={r.quantile(0.95):.3f}')
    print(f'  m max={m.max()}, m mean={m.mean():.2f}')

print('\n=== GENUINE Ta/Te RATIO ===')
gr = gen['ratio']
print(f'Genuine (n={len(gen)}): mean={gr.mean():.3f}, median={gr.median():.3f}, max={gr.max():.3f}, p95={gr.quantile(0.95):.3f}')

print('\nTop 15 highest Ta/Te rows in Sybil:')
cols = ['timestamp', 'gt_vehicle_id', 'pseudonym_id', 'gt_attack_profile', 'gt_n_concurrent', 'vdf_difficulty_T', 'vdf_solve_time', 'vdf_expected_time', 'ratio']
top15 = syb.sort_values(by='ratio', ascending=False)[cols].head(15)
print(top15.to_string(index=False))

