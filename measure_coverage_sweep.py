import xml.etree.ElementTree as ET
import numpy as np
import subprocess
import os

# 1. Parse buildings
b_tree = ET.parse(r'c:\vanet sybil detection\vanet_dataset\config\urban_grid_buildings.add.xml')
buildings = []
for poly in b_tree.getroot().findall('poly'):
    pts = [tuple(map(float, p.split(','))) for p in poly.get('shape').split()]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    buildings.append((min(xs), max(xs), min(ys), max(ys)))

# 3 RSUs at Junctions C2, E2, D4 in SUMO coordinates:
# RSU 0: (400, 400), RSU 1: (800, 400), RSU 2: (600, 800)
rsus = [(400.0, 400.0), (800.0, 400.0), (600.0, 800.0)]
MAX_RANGE = 375.6 # Empirical measured range from Veins

def line_intersects_rect(p1, p2, rect):
    x1, y1 = p1
    x2, y2 = p2
    rx1, rx2, ry1, ry2 = rect
    
    # Quick bounding box check
    if max(x1, x2) < rx1 or min(x1, x2) > rx2 or max(y1, y2) < ry1 or min(y1, y2) > ry2:
        return False
        
    dx = x2 - x1
    dy = y2 - y1
    
    t_min = 0.0
    t_max = 1.0
    
    for p, q in [(-dx, x1 - rx1), (dx, rx2 - x1), (-dy, y1 - ry1), (dy, ry2 - y1)]:
        if p == 0:
            if q < 0: return False
        else:
            t = q / p
            if p < 0:
                if t > t_max: return False
                if t > t_min: t_min = t
            else:
                if t < t_min: return False
                if t < t_max: t_max = t
    return t_min <= t_max

def check_coverage(x, y):
    for rx, ry in rsus:
        d = np.sqrt((x - rx)**2 + (y - ry)**2)
        if d <= MAX_RANGE:
            # Check LOS against all 25 buildings
            obstructed = False
            for b in buildings:
                if line_intersects_rect((x, y), (rx, ry), b):
                    obstructed = True
                    break
            if not obstructed:
                return True
    return False

densities = [50, 100, 150, 200, 250, 300, 350]
print("=== Measuring Vehicle Coverage WITH Buildings Across All Densities ===")

results = {}

for N in densities:
    cfg_file = r'c:\vanet sybil detection\vanet_dataset\config\urban_grid.sumo.cfg'
    fcd_file = f'c:\\vanet sybil detection\\fcd_cov_d{N}.xml'
    
    cmd = [
        r'C:\VANET\sumo-1.20.0\bin\sumo.exe',
        '-c', cfg_file,
        '--end', '420',
        '--max-num-vehicles', str(N),
        '--fcd-output', fcd_file,
        '--device.fcd.period', '1.0',
        '--seed', '42'
    ]
    subprocess.run(cmd, cwd=r'c:\vanet sybil detection\vanet_dataset\config', check=True, capture_output=True)
    
    tree = ET.parse(fcd_file)
    total_veh_sec = 0
    covered_veh_sec = 0
    
    genuine_total = 0
    genuine_covered = 0
    attacker_total = 0
    attacker_covered = 0
    
    for ts in tree.getroot().findall('timestep'):
        t = float(ts.get('time'))
        if 120.0 <= t <= 420.0:
            for v in ts.findall('vehicle'):
                vid = v.get('id')
                is_attacker = (hash(vid) % 5 == 0)
                
                x = float(v.get('x'))
                y = float(v.get('y'))
                
                total_veh_sec += 1
                cov = check_coverage(x, y)
                if cov:
                    covered_veh_sec += 1
                    
                if is_attacker:
                    attacker_total += 1
                    if cov: attacker_covered += 1
                else:
                    genuine_total += 1
                    if cov: genuine_covered += 1
                    
    if os.path.exists(fcd_file): os.remove(fcd_file)
    
    overall_rate = (covered_veh_sec / total_veh_sec * 100.0) if total_veh_sec > 0 else 0.0
    genuine_rate = (genuine_covered / genuine_total * 100.0) if genuine_total > 0 else 0.0
    attacker_rate = (attacker_covered / attacker_total * 100.0) if attacker_total > 0 else 0.0
    
    results[N] = {
        'total_veh_sec': total_veh_sec,
        'overall_rate': overall_rate,
        'genuine_rate': genuine_rate,
        'attacker_rate': attacker_rate
    }
    
    print(f"N={N:3d}: Total Veh-Sec={total_veh_sec:6d} | Overall Coverage={overall_rate:5.2f}% | Genuine Obs Rate={genuine_rate:5.2f}% | Attacker Obs Rate={attacker_rate:5.2f}%", flush=True)
