import subprocess
import xml.etree.ElementTree as ET
import numpy as np
import os

densities = [50, 100, 150, 200, 250, 300, 350]
results = {}

# Real edges from net
net_tree = ET.parse(r'c:\vanet sybil detection\vanet_dataset\config\urban_grid.net.xml')
all_real_edges = set(e.get('id') for e in net_tree.getroot().findall('edge') if not e.get('id').startswith(':'))
total_edges = len(all_real_edges)

cfg_template = """<?xml version="1.0" encoding="UTF-8"?>
<configuration>
  <input>
    <net-file value="urban_grid.net.xml"/>
    <route-files value="urban_grid_routes.rou.xml"/>
    <additional-files value="urban_grid_buildings.add.xml"/>
  </input>
  <time>
    <begin value="0"/>
    <end value="420"/>
    <step-length value="0.1"/>
  </time>
  <processing>
    <max-num-vehicles value="{N}"/>
    <time-to-teleport value="-1"/>
    <ignore-route-errors value="true"/>
    <collision.check-junctions value="true"/>
  </processing>
  <report>
    <verbose value="false"/>
    <no-step-log value="true"/>
  </report>
</configuration>
"""

print("=== Starting Density Sweep for Traffic Statistics (N in 50..350) ===")

for N in densities:
    cfg_file = f'c:\\vanet sybil detection\\vanet_dataset\\config\\urban_grid_d{N}.sumo.cfg'
    summary_file = f'c:\\vanet sybil detection\\summary_d{N}.xml'
    fcd_file = f'c:\\vanet sybil detection\\fcd_d{N}.xml'
    
    with open(cfg_file, 'w') as f:
        f.write(cfg_template.format(N=N))
        
    cmd = [
        r'C:\VANET\sumo-1.20.0\bin\sumo.exe',
        '-c', cfg_file,
        '--summary-output', summary_file,
        '--fcd-output', fcd_file,
        '--device.fcd.period', '1.0',
        '--seed', '42'
    ]
    
    print(f"Running SUMO for N={N}...")
    subprocess.run(cmd, cwd=r'c:\vanet sybil detection\vanet_dataset\config', check=True, capture_output=True)
    
    # 1. Parse summary for concurrent vehicle counts in [120, 420]
    sum_tree = ET.parse(summary_file)
    concurrent_counts = []
    for step in sum_tree.getroot().findall('step'):
        t = float(step.get('time'))
        if 120.0 <= t <= 420.0:
            concurrent_counts.append(int(step.get('running')))
            
    mean_concurrent = np.mean(concurrent_counts)
    min_concurrent = np.min(concurrent_counts)
    max_concurrent = np.max(concurrent_counts)
    dev_pct = abs(mean_concurrent - N) / N * 100.0
    
    # 2. Parse FCD for speed, lane shares, edge utilization in [120, 420]
    fcd_tree = ET.parse(fcd_file)
    speeds = []
    lane0_count = 0
    lane1_count = 0
    edges_used = set()
    
    for ts in fcd_tree.getroot().findall('timestep'):
        t = float(ts.get('time'))
        if 120.0 <= t <= 420.0:
            for v in ts.findall('vehicle'):
                spd = float(v.get('speed'))
                lane = v.get('lane')
                speeds.append(spd)
                if '_' in lane:
                    e, idx = lane.rsplit('_', 1)
                    if not e.startswith(':'):
                        edges_used.add(e)
                    if idx == '0':
                        lane0_count += 1
                    elif idx == '1':
                        lane1_count += 1
                        
    speeds = np.array(speeds)
    mean_spd = np.mean(speeds)
    sd_spd = np.std(speeds)
    pct_stopped = np.mean(speeds < 0.1) * 100.0
    edge_util = len(edges_used) / total_edges * 100.0
    total_lanes = lane0_count + lane1_count
    lane0_share = (lane0_count / total_lanes * 100.0) if total_lanes > 0 else 0
    lane1_share = (lane1_count / total_lanes * 100.0) if total_lanes > 0 else 0
    
    results[N] = {
        'mean_concurrent': mean_concurrent,
        'min_concurrent': min_concurrent,
        'max_concurrent': max_concurrent,
        'dev_pct': dev_pct,
        'mean_spd': mean_spd,
        'sd_spd': sd_spd,
        'pct_stopped': pct_stopped,
        'edge_util': edge_util,
        'edges_count': len(edges_used),
        'lane0_share': lane0_share,
        'lane1_share': lane1_share
    }
    
    print(f"N={N:3d}: Concurrent Mean={mean_concurrent:.1f} (dev={dev_pct:.2f}%), Range=[{min_concurrent}, {max_concurrent}], "
          f"Speed={mean_spd:.2f}+/-{sd_spd:.2f} m/s, Stopped={pct_stopped:.2f}%, "
          f"Edges={len(edges_used)}/{total_edges} ({edge_util:.1f}%), "
          f"Lanes=[L0:{lane0_share:.1f}%, L1:{lane1_share:.1f}%]")
          
    # Clean up temp files
    if os.path.exists(summary_file): os.remove(summary_file)
    if os.path.exists(fcd_file): os.remove(fcd_file)
    if os.path.exists(cfg_file): os.remove(cfg_file)

print("\n=== All Densities Complete ===")
