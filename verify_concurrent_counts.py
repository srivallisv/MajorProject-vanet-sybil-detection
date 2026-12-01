import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import os

densities = [50, 100, 150, 200, 250, 300, 350]
results = {}

cfg_file = r'c:\vanet sybil detection\vanet_dataset\config\urban_grid.sumo.cfg'
summary_file = r'c:\vanet sybil detection\temp_summary.xml'

print("=== Testing Concurrent Counts across all N with new demand (p=0.2) ===")

per_second_counts = {}

for N in densities:
    cmd = [
        r'C:\VANET\sumo-1.20.0\bin\sumo.exe',
        '-c', cfg_file,
        '--end', '420',
        '--max-num-vehicles', str(N),
        '--summary-output', summary_file,
        '--seed', '42'
    ]
    subprocess.run(cmd, cwd=r'c:\vanet sybil detection\vanet_dataset\config', check=True, capture_output=True)
    
    tree = ET.parse(summary_file)
    sec_counts = {}
    for step in tree.getroot().findall('step'):
        t = round(float(step.get('time')), 1)
        # Sample on integer seconds
        if abs(t - round(t)) < 1e-4:
            sec_counts[int(round(t))] = int(step.get('running'))
            
    if os.path.exists(summary_file):
        os.remove(summary_file)
        
    per_second_counts[N] = sec_counts
    
    # In window [120, 420]
    win_counts = [sec_counts[t] for t in range(120, 421) if t in sec_counts]
    mean_val = np.mean(win_counts)
    min_val = np.min(win_counts)
    max_val = np.max(win_counts)
    mean_dev = abs(mean_val - N) / N * 100.0
    min_dev = abs(min_val - N) / N * 100.0
    
    # Find t when count first reaches N
    reach_t = None
    for t in sorted(sec_counts.keys()):
        if sec_counts[t] >= N:
            reach_t = t
            break
            
    results[N] = {
        'reach_t': reach_t,
        'mean': mean_val,
        'min': min_val,
        'max': max_val,
        'mean_dev': mean_dev,
        'min_dev': min_dev,
        'pass_rule': (mean_dev <= 5.0) and (min_dev <= 10.0)
    }
    
    print(f"N={N:3d}: Reached N at t={reach_t:3d}s | Mean={mean_val:5.1f} (dev={mean_dev:4.2f}%) | "
          f"Min={min_val:3d} (dev={min_dev:4.2f}%) | Max={max_val:3d} | Pass Rule={results[N]['pass_rule']}")

# Print detailed per-second trajectory for N=300 and N=350 at 10-second intervals and key milestones
print("\n--- Per-Second Concurrent Counts for N=300 and N=350 (Sample every 20s from 0 to 420s) ---")
print(f"{'Time (s)':<10} | {'N=300 Running':<15} | {'N=350 Running':<15}")
print("-" * 45)
for t in range(0, 421, 20):
    c300 = per_second_counts[300].get(t, "N/A")
    c350 = per_second_counts[350].get(t, "N/A")
    print(f"{t:<10} | {c300:<15} | {c350:<15}")

# Save full per-second counts to scratch/concurrent_counts_300_350.csv
os.makedirs('scratch', exist_ok=True)
with open('scratch/concurrent_counts_300_350.csv', 'w') as f:
    f.write("time_s,count_N300,count_N350\n")
    for t in range(0, 421):
        f.write(f"{t},{per_second_counts[300].get(t,0)},{per_second_counts[350].get(t,0)}\n")

