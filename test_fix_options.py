import xml.etree.ElementTree as ET
import numpy as np

# Parse current buildings
b_tree = ET.parse(r'c:\vanet sybil detection\vanet_dataset\config\urban_grid_buildings.add.xml')
buildings_current = []
for poly in b_tree.getroot().findall('poly'):
    pts = [tuple(map(float, p.split(','))) for p in poly.get('shape').split()]
    xs = [p[0] for p in pts]
    ys = [p[1] for p in pts]
    buildings_current.append((min(xs), max(xs), min(ys), max(ys)))

# Subdivided / smaller building footprints (80m x 80m footprint per block)
buildings_small = []
for bx, bx2, by, by2 in buildings_current:
    cx, cy = (bx + bx2)/2, (by + by2)/2
    # 80m x 80m footprint centered in the block
    buildings_small.append((cx - 40, cx + 40, cy - 40, cy + 40))

def line_intersects_rect(p1, p2, rect):
    x1, y1 = p1
    x2, y2 = p2
    rx1, rx2, ry1, ry2 = rect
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

def evaluate_coverage(rsus, b_list, max_range):
    # Sample street grid points at 25m intervals
    pts = []
    # Horizontal streets
    for y in [0, 200, 400, 600, 800, 1000]:
        for x in range(0, 1001, 25):
            pts.append((float(x), float(y)))
    # Vertical streets
    for x in [0, 200, 400, 600, 800, 1000]:
        for y in range(0, 1001, 25):
            pts.append((float(x), float(y)))
            
    cov_count = 0
    for p in pts:
        for rx, ry in rsus:
            d = np.sqrt((p[0]-rx)**2 + (p[1]-ry)**2)
            if d <= max_range:
                if not any(line_intersects_rect(p, (rx, ry), b) for b in b_list):
                    cov_count += 1
                    break
    return (cov_count / len(pts)) * 100.0

# 1. Baseline: 3 RSUs, 160m buildings, maxRange=375.6m
cov_baseline = evaluate_coverage([(400, 400), (800, 400), (600, 800)], buildings_current, 375.6)

# 2. Fix A: 6 RSUs at major junctions with current buildings
rsus_6 = [(200, 200), (600, 200), (400, 400), (800, 400), (200, 600), (600, 800)]
cov_fix_a = evaluate_coverage(rsus_6, buildings_current, 375.6)

# 3. Fix B: 8 RSUs at major junctions with current buildings
rsus_8 = [(200, 200), (600, 200), (400, 400), (800, 400), (200, 600), (600, 600), (400, 800), (800, 800)]
cov_fix_b = evaluate_coverage(rsus_8, buildings_current, 375.6)

# 4. Fix C: 3 RSUs with realistic 80m x 80m buildings (alleys/courtyards)
cov_fix_c = evaluate_coverage([(400, 400), (800, 400), (600, 800)], buildings_small, 375.6)

# 5. Fix D: 6 RSUs + realistic 80m x 80m buildings
cov_fix_d = evaluate_coverage(rsus_6, buildings_small, 375.6)

print(f"1. Baseline (3 RSUs, 160m monolithic blocks): {cov_baseline:.2f}%")
print(f"2. Fix A (6 RSUs, 160m monolithic blocks):     {cov_fix_a:.2f}%")
print(f"3. Fix B (8 RSUs, 160m monolithic blocks):     {cov_fix_b:.2f}%")
print(f"4. Fix C (3 RSUs, 80m subdivided blocks):      {cov_fix_c:.2f}%")
print(f"5. Fix D (6 RSUs, 80m subdivided blocks):      {cov_fix_d:.2f}%")

