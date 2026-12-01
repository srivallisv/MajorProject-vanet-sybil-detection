import subprocess
import re
import numpy as np
import os

cmd = [
    r'C:\VANET\omnetpp-6.0.2\tools\win32.x86_64\msys2_shell.cmd',
    '-mingw64', '-defterm', '-no-start', '-here',
    '-c', 'source /c/VANET/omnetpp-6.0.2/setenv -q && cd /c/vanet\\ sybil\\ detection/examples/veins && opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins -u Cmdenv -c MeasureRadio -r 0 urban_grid.ini'
]

print("=== Running Veins Radio Measurement Calibration ===")
res = subprocess.run(cmd, capture_output=True, text=True)
print("Simulation return code:", res.returncode)

# Parse stdout
lines = res.stdout.splitlines()
measurements = []
# [MEASURED_RADIO] RSU=rsu[0] sender=veh_los/2 dist=45.2 rssi=-65.3 t=12.5
pattern = re.compile(r'\[MEASURED_RADIO\] RSU=(\S+) sender=(\d+) dist=([\d\.]+) rssi=([-\d\.]+) t=([\d\.]+)')

for l in lines:
    m = pattern.search(l)
    if m:
        rsu, sender, dist, rssi, t = m.groups()
        measurements.append({
            'rsu': rsu,
            'sender': int(sender),
            'dist': float(dist),
            'rssi': float(rssi),
            't': float(t)
        })

print(f"Total measured radio frames received: {len(measurements)}")

# Save to scratch/radio_calibration.csv
os.makedirs('scratch', exist_ok=True)
with open('scratch/radio_calibration.csv', 'w', encoding='utf-8') as f:
    f.write("rsu,sender,dist,rssi,t\n")
    for m in measurements:
        f.write(f"{m['rsu']},{m['sender']},{m['dist']:.2f},{m['rssi']:.2f},{m['t']:.2f}\n")

# Separate by RSU and sender
# In Veins, sender 2 is usually veh_los, sender 3 is veh_nlos (or check IDs)
senders = sorted(list(set(m['sender'] for m in measurements)))
print("Senders observed:", senders)

for s in senders:
    s_meas = [m for m in measurements if m['sender'] == s and 'rsu[0]' in m['rsu']]
    if not s_meas:
        continue
    dists = [m['dist'] for m in s_meas]
    rssis = [m['rssi'] for m in s_meas]
    print(f"\n--- Sender {s} (to RSU 0 at C2) ---")
    print(f"Count: {len(s_meas)}, Dist min={min(dists):.1f}m, max={max(dists):.1f}m")
    print(f"RSSI min={min(rssis):.2f} dBm, max={max(rssis):.2f} dBm")
    
    # Distance bins
    bins = [0, 50, 100, 150, 200, 250, 300, 350, 400, 500, 600]
    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]
        b_rssi = [rssis[j] for j in range(len(dists)) if low <= dists[j] < high]
        if b_rssi:
            print(f"Bin [{low:3d}, {high:3d}) m: count={len(b_rssi):3d}, mean_rssi={np.mean(b_rssi):.2f} dBm, range=[{min(b_rssi):.1f}, {max(b_rssi):.1f}] dBm")
        else:
            print(f"Bin [{low:3d}, {high:3d}) m: count=  0 (DROPPED / OUT OF RANGE)")

