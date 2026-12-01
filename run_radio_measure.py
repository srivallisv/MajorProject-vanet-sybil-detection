import subprocess
import re
import numpy as np

cmd = [
    r'C:\VANET\omnetpp-6.0.2\tools\win32.x86_64\msys2_shell.cmd',
    '-mingw64', '-defterm', '-no-start', '-here',
    '-c', 'source /c/VANET/omnetpp-6.0.2/setenv -q && cd /c/vanet\\ sybil\\ detection/examples/veins && opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins -u Cmdenv -c UrbanGrid -r 0 --sim-time-limit=80s urban_grid.ini'
]

print("Running Veins simulation to measure radio characteristics...")
res = subprocess.run(cmd, capture_output=True, text=True)
print("Return code:", res.returncode)

# Parse stdout for [MEASURED_RADIO]
lines = res.stdout.splitlines()
measurements = []
pattern = re.compile(r'\[MEASURED_RADIO\] RSU=(\S+) sender=(\d+) dist=([\d\.]+) rssi=([-\d\.]+) t=([\d\.]+)')

for l in lines:
    m = pattern.search(l)
    if m:
        rsu, sender, dist, rssi, t = m.groups()
        measurements.append((rsu, int(sender), float(dist), float(rssi), float(t)))

print(f"Total measured radio receptions: {len(measurements)}")

# Save to scratch/radio_measurements.csv
import os
os.makedirs('scratch', exist_ok=True)
with open('scratch/radio_measurements.csv', 'w', encoding='utf-8') as f:
    f.write("rsu,sender,dist,rssi,t\n")
    for row in measurements:
        f.write(f"{row[0]},{row[1]},{row[2]:.2f},{row[3]:.2f},{row[4]:.2f}\n")

if measurements:
    dists = [m[2] for m in measurements]
    rssis = [m[3] for m in measurements]
    print(f"Distance range: min={min(dists):.1f}m, max={max(dists):.1f}m")
    print(f"RSSI range: min={min(rssis):.1f} dBm, max={max(rssis):.1f} dBm")
    
    # Distance bins for PDR / RSSI
    bins = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600]
    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]
        b_rssi = [rssis[j] for j in range(len(dists)) if low <= dists[j] < high]
        if b_rssi:
            print(f"Bin [{low:3d}, {high:3d}) m: count={len(b_rssi):4d}, mean_rssi={np.mean(b_rssi):.2f} dBm, min={min(b_rssi):.2f}, max={max(b_rssi):.2f}")
        else:
            print(f"Bin [{low:3d}, {high:3d}) m: count=   0 (NO FRAMES RECEIVED)")

