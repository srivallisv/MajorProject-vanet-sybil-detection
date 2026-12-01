import subprocess
import re
import numpy as np

cmd = [
    r'C:\VANET\omnetpp-6.0.2\tools\win32.x86_64\msys2_shell.cmd',
    '-mingw64', '-defterm', '-no-start', '-here',
    '-c', 'source /c/VANET/omnetpp-6.0.2/setenv -q && cd /c/vanet\\ sybil\\ detection/examples/veins && opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins -u Cmdenv -c MeasureRadio -r 0 urban_grid.ini'
]

print("Running Veins and capturing TX and RX logs...")
res = subprocess.run(cmd, capture_output=True, text=True)

lines = res.stdout.splitlines()

tx_beacons = [] # (sender, x, y, t)
rx_beacons = [] # (rsu, sender, dist, rssi, t)

p_tx = re.compile(r'\[TX_BEACON\] sender=(\d+) x=([\d\.]+) y=([\d\.]+) t=([\d\.]+)')
p_rx = re.compile(r'\[MEASURED_RADIO\] RSU=(\S+) sender=(\d+) dist=([\d\.]+) rssi=([-\d\.]+) t=([\d\.]+)')

for l in lines:
    m = p_tx.search(l)
    if m:
        s, x, y, t = m.groups()
        tx_beacons.append((int(s), float(x), float(y), float(t)))
    m = p_rx.search(l)
    if m:
        rsu, s, dist, rssi, t = m.groups()
        rx_beacons.append((rsu, int(s), float(dist), float(rssi), float(t)))

print(f"Total TX Beacons: {len(tx_beacons)}")
print(f"Total RX Beacons: {len(rx_beacons)}")

# Save to scratch/radio_calibration.csv
import os
os.makedirs('scratch', exist_ok=True)
with open('scratch/radio_calibration.csv', 'w', encoding='utf-8') as f:
    f.write("rsu,sender,dist,rssi,t\n")
    for r in rx_beacons:
        f.write(f"{r[0]},{r[1]},{r[2]:.2f},{r[3]:.2f},{r[4]:.2f}\n")

# RSU 0 position in OMNeT++ coordinates is (425, 625)
# In SUMO coordinates: Junction C2 is (400, 400).
# Notice curPosition in DemoBaseApplLayer uses OMNeT++ coordinates!
# Let's verify RSU 0 OMNeT++ coord: (425, 625)
rsu0_pos = np.array([425.0, 625.0])

senders = sorted(list(set(b[0] for b in tx_beacons)))
print("Senders in TX:", senders)

# Distances from RSU 0 for each TX beacon
for s in senders:
    s_tx = [b for b in tx_beacons if b[0] == s]
    # Match with RX at rsu[0] by timestamp (within 0.05s)
    s_rx = [b for b in rx_beacons if b[1] == s and 'rsu[0]' in b[0]]
    
    rx_times = [b[4] for b in s_rx]
    
    records = []
    for tx in s_tx:
        # Distance to RSU 0
        tx_dist = np.sqrt((tx[1] - rsu0_pos[0])**2 + (tx[2] - rsu0_pos[1])**2)
        # Check if received
        matched_rx = [rx for rx in s_rx if abs(rx[4] - tx[3]) < 0.02]
        if matched_rx:
            records.append({'dist': tx_dist, 'received': 1, 'rssi': matched_rx[0][3]})
        else:
            records.append({'dist': tx_dist, 'received': 0, 'rssi': None})
            
    # Compute PDR and mean RSSI across 50m distance bins
    bins = [0, 50, 100, 150, 200, 250, 300, 350, 400, 450, 500, 600]
    label = "veh_los (corridor line-of-sight)" if s == senders[0] else "veh_nlos (obstructed by buildings)"
    print(f"\n=======================================================")
    print(f"Radio Measurement Results for {label} (Sender {s})")
    print(f"=======================================================")
    print(f"{'Bin (m)':<12} | {'TX':<5} | {'RX':<5} | {'PDR (%)':<8} | {'Mean RSSI (dBm)':<15} | {'Min RSSI':<10} | {'Max RSSI':<10}")
    print("-" * 75)
    
    for i in range(len(bins)-1):
        low, high = bins[i], bins[i+1]
        bin_recs = [r for r in records if low <= r['dist'] < high]
        n_tx = len(bin_recs)
        n_rx = sum(r['received'] for r in bin_recs)
        pdr = (n_rx / n_tx * 100.0) if n_tx > 0 else 0.0
        rssis = [r['rssi'] for r in bin_recs if r['rssi'] is not None]
        if rssis:
            m_rssi = f"{np.mean(rssis):.2f}"
            min_r = f"{min(rssis):.2f}"
            max_r = f"{max(rssis):.2f}"
        else:
            m_rssi = "N/A"
            min_r = "N/A"
            max_r = "N/A"
        print(f"[{low:3d}, {high:3d}) m   | {n_tx:<5} | {n_rx:<5} | {pdr:<8.1f} | {m_rssi:<15} | {min_r:<10} | {max_r:<10}")

