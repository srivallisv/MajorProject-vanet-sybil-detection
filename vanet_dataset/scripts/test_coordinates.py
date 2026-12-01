import math

def traci2omnet(x_traci, y_traci, H=1000.0, margin=25.0):
    x_omnet = x_traci + margin
    y_omnet = H - y_traci + margin
    return x_omnet, y_omnet

def omnet2traci(x_omnet, y_omnet, H=1000.0, margin=25.0):
    x_traci = x_omnet - margin
    y_traci = H - (y_omnet - margin)
    return x_traci, y_traci

# Test RSUs in SUMO coordinate frame
rsus_sumo = [
    (250.0, 300.0),
    (750.0, 300.0),
    (500.0, 750.0)
]

print("=== Coordinate Conversion Verification Test ===")
all_pass = True
for idx, (x_s, y_s) in enumerate(rsus_sumo):
    x_o, y_o = traci2omnet(x_s, y_s)
    x_back, y_back = omnet2traci(x_o, y_o)
    err = math.hypot(x_back - x_s, y_back - y_s)
    print(f"RSU {idx}: SUMO ({x_s:.2f}, {y_s:.2f}) -> OMNeT++ ({x_o:.2f}, {y_o:.2f}) -> Back ({x_back:.2f}, {y_back:.2f}) [Error: {err:.2e} m]")
    if err > 1e-6:
        all_pass = False

# Test random points and distance invariance
import random
rng = random.Random(42)
max_dist_diff = 0.0
for _ in range(100):
    vx_s = rng.uniform(0, 1000)
    vy_s = rng.uniform(0, 1000)
    vx_o, vy_o = traci2omnet(vx_s, vy_s)
    for rx_s, ry_s in rsus_sumo:
        rx_o, ry_o = traci2omnet(rx_s, ry_s)
        dist_sumo = math.hypot(vx_s - rx_s, vy_s - ry_s)
        dist_omnet = math.hypot(vx_o - rx_o, vy_o - ry_o)
        diff = abs(dist_sumo - dist_omnet)
        if diff > max_dist_diff:
            max_dist_diff = diff

print(f"Max distance difference across 300 vehicle-RSU pairs: {max_dist_diff:.2e} m")
if max_dist_diff < 1e-9 and all_pass:
    print("TEST STATUS: PASS (Coordinate transformation is exact and distance-preserving)")
else:
    print("TEST STATUS: FAIL")

