import pandas as pd
import numpy as np

df = pd.read_csv('vanet_dataset/dataset/vanet_N100_run0.csv')
flagged = df[df['l1_flag'] == 1].copy()

flagged['vdf_contrib'] = flagged['w_vdf'] * flagged['vdf_score'].fillna(0)
flagged['spat_contrib'] = flagged['w_spatial'] * flagged['spatial_score']
flagged['temp_contrib'] = flagged['w_temporal'] * flagged['temporal_score']
flagged['hist_contrib'] = flagged['w_history'] * flagged['history_score']

flagged['primary_pusher'] = flagged[['vdf_contrib', 'spat_contrib', 'temp_contrib', 'hist_contrib']].idxmax(axis=1)

print('=== LAYER-1 FLAG PUSHER DECOMPOSITION (OVERALL) ===')
print(flagged['primary_pusher'].value_counts(normalize=True) * 100.0)

print('\n=== LAYER-1 FLAG PUSHER BY ATTACK PROFILE ===')
pusher_by_prof = pd.crosstab(flagged['gt_attack_profile'], flagged['primary_pusher'], normalize='index') * 100.0
print(pusher_by_prof.round(2))

# Investigate genuine temporal tail:
gen = df[df['label'] == 'Genuine'].copy()
gen['is_stopped'] = gen['speed'] < 1.0

print('\n=== GENUINE TEMPORAL SCORE TAIL ANALYSIS ===')
m_all = gen['temporal_score'].mean()
med_all = gen['temporal_score'].median()
print(f'Overall Genuine temporal_score: mean = {m_all:.4f}, median = {med_all:.4f}')

m_stop = gen[gen['is_stopped']]['temporal_score'].mean()
med_stop = gen[gen['is_stopped']]['temporal_score'].median()
n_stop = sum(gen['is_stopped'])
print(f'When Stopped (speed < 1 m/s, n={n_stop}): mean = {m_stop:.4f}, median = {med_stop:.4f}')

m_mov = gen[~gen['is_stopped']]['temporal_score'].mean()
med_mov = gen[~gen['is_stopped']]['temporal_score'].median()
n_mov = sum(~gen['is_stopped'])
print(f'When Moving (speed >= 1 m/s, n={n_mov}): mean = {m_mov:.4f}, median = {med_mov:.4f}')

# Low neighbor count vs high
low_n = gen[gen['neighbor_count'] < 10]['temporal_score'].mean()
high_n = gen[gen['neighbor_count'] >= 20]['temporal_score'].mean()
print(f'Low Neighbors (< 10, n={sum(gen["neighbor_count"] < 10)}): mean = {low_n:.4f}')
print(f'High Neighbors (>= 20, n={sum(gen["neighbor_count"] >= 20)}): mean = {high_n:.4f}')

# Just after rotation
first_seen_p = gen.groupby('pseudonym_id')['timestamp'].transform('min')
gen['secs_since_start'] = gen['timestamp'] - first_seen_p
m_rot = gen[gen['secs_since_start'] <= 3]['temporal_score'].mean()
m_ss = gen[gen['secs_since_start'] > 10]['temporal_score'].mean()
print(f'Just after rotation (<= 3s, n={sum(gen["secs_since_start"] <= 3)}): mean = {m_rot:.4f}')
print(f'Steady state (> 10s, n={sum(gen["secs_since_start"] > 10)}): mean = {m_ss:.4f}')

# RSSI bin correction:
print('\n=== GENUINE FLAG RATE BY RSSI BIN (CORRECTING PREVIOUS CLAIM) ===')
rssi_bins = [-105, -95, -85, -75, -60]
rssi_labels = ['[-105, -95)', '[-95, -85)', '[-85, -75)', '[-75, -60]']
gen['rssi_bin'] = pd.cut(gen['rssi'], bins=rssi_bins, labels=rssi_labels, include_lowest=True)
rssi_stats = gen.groupby('rssi_bin', observed=False)['l1_flag'].agg(count='count', flagged='sum', rate='mean').reset_index()
print(rssi_stats.to_string(index=False))

