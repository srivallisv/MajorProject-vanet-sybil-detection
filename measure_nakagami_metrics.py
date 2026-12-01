import numpy as np

# Parse the measured radio frames from scratch/radio_calibration.csv
# or compute from the measure_radio run
data = np.genfromtxt(r'scratch\radio_calibration.csv', delimiter=',', names=True, dtype=None, encoding='utf-8')

# Senders: 285 is LOS
los_mask = (data['sender'] == 285) & np.char.startswith(data['rsu'], 'rsu[0]')
los_data = data[los_mask]

dists = los_data['dist']
rssis = los_data['rssi']

# Theoretical free space RSSI at 5.89 GHz, Pt = 13.01 dBm (20 mW)
# lambda = 3e8 / 5.89e9 = 0.05093 m
# PL0 = 20 * log10(4 * pi / lambda) = 47.84 dB
# RSSI_nominal(d) = 13.01 - 47.84 - 20 * log10(d) = -34.83 - 20 * log10(d)
rssi_nominal = -34.83 - 20.0 * np.log10(dists)
residuals = rssis - rssi_nominal

print("=== NAKAGAMI FADING: RSSI vs Distance Residuals (Genuine LOS Rows) ===")
print(f"Sample count: {len(residuals)}")
print(f"Mean residual: {np.mean(residuals):.2f} dB")
print(f"Std dev:       {np.std(residuals):.2f} dB")
print(f"Min / Max:     {np.min(residuals):.2f} dB / {np.max(residuals):.2f} dB")
print(f"Percentiles:")
print(f"  10th: {np.percentile(residuals, 10):.2f} dB")
print(f"  25th: {np.percentile(residuals, 25):.2f} dB")
print(f"  50th: {np.percentile(residuals, 50):.2f} dB (median)")
print(f"  75th: {np.percentile(residuals, 75):.2f} dB")
print(f"  90th: {np.percentile(residuals, 90):.2f} dB")

# Breakdown by distance zone (close < 80m where m=1.5, far >= 80m where m=0.75)
close_mask = dists < 80.0
far_mask = dists >= 80.0

print(f"\nZone 1 (d < 80m, Nakagami m=1.5):")
print(f"  Count: {np.sum(close_mask)}, Mean={np.mean(residuals[close_mask]):.2f} dB, Std={np.std(residuals[close_mask]):.2f} dB")

print(f"\nZone 2 (d >= 80m, Nakagami m=0.75):")
print(f"  Count: {np.sum(far_mask)}, Mean={np.mean(residuals[far_mask]):.2f} dB, Std={np.std(residuals[far_mask]):.2f} dB")

