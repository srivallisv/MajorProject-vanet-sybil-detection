import re, sys
import numpy as np

with open('examples/veins/benchmark_200s_stdout.log', 'r') as f:
    lines = f.readlines()

records = []
for i, line in enumerate(lines):
    m = re.search(r'\*\* Event #(\d+)\s+t=([\d\.]+)\s+Elapsed:\s*([\-\d\.]+)s', line)
    if m:
        ev = int(m.group(1))
        t = float(m.group(2))
        elapsed = float(m.group(3))
        speed_ev_sec = 0.0
        simsec_sec = 0.0
        ev_simsec = 0.0
        if i + 1 < len(lines):
            sm = re.search(r'ev/sec=([\d\.]+)\s+simsec/sec=([\d\.]+)\s+ev/simsec=([\d\.\+eE]+)', lines[i+1])
            if sm:
                speed_ev_sec = float(sm.group(1))
                simsec_sec = float(sm.group(2))
                ev_simsec = float(sm.group(3))
        records.append({
            'event': ev, 't': t, 'elapsed': elapsed,
            'ev_sec': speed_ev_sec, 'simsec_sec': simsec_sec, 'ev_simsec': ev_simsec
        })

print(f"Total checkpoints: {len(records)}")

# Group by 10s simulated time windows: [0,10), [10,20), ..., [190, 200]
windows = list(range(0, 210, 10))
print(f"\n{'Sim Window (s)':<16} | {'Sim Time (s)':<14} | {'Events':<14} | {'Elapsed Wall (s)':<18} | {'ev/sec (Wall)':<14} | {'ev/sim-sec':<14}")
print("-" * 100)

prev_rec = records[0]
for w in range(10, 210, 10):
    # Find record closest to w
    recs_in_w = [r for r in records if r['t'] <= w]
    if recs_in_w:
        rec = recs_in_w[-1]
        delta_ev = rec['event'] - prev_rec['event']
        delta_wall = rec['elapsed'] - prev_rec['elapsed']
        delta_sim = rec['t'] - prev_rec['t']
        ev_sec_wall = delta_ev / delta_wall if delta_wall > 0 else rec['ev_sec']
        ev_simsec = delta_ev / delta_sim if delta_sim > 0 else rec['ev_simsec']
        print(f"[{w-10:3d}, {w:3d})s       | {rec['t']:<14.2f} | {rec['event']:<14d} | {rec['elapsed']:<18.2f} | {ev_sec_wall:<14.1f} | {ev_simsec:<14.1f}")
        prev_rec = rec

# Steady state analysis: t in [84, 200] (ramp up ends at ~72s, plus 12s silence = 84s)
ss_recs = [r for r in records if r['t'] >= 84.0 and r['t'] <= 200.0]
if len(ss_recs) >= 2:
    start_ss = ss_recs[0]
    end_ss = ss_recs[-1]
    total_ss_ev = end_ss['event'] - start_ss['event']
    total_ss_sim = end_ss['t'] - start_ss['t']
    
    # Calculate wall-clock elapsed in steady state:
    # Some OMNeT++ elapsed timers wrap on negative if 32-bit int overflow or wallclock elapsed is tracked
    # Let's inspect elapsed values in ss_recs
    wall_rates = [r['ev_sec'] for r in ss_recs if r['ev_sec'] > 0]
    sim_rates = [r['simsec_sec'] for r in ss_recs if r['simsec_sec'] > 0]
    ev_per_sims = [r['ev_simsec'] for r in ss_recs if r['ev_simsec'] > 0]
    
    mean_wall_rate = np.mean(wall_rates)
    std_wall_rate = np.std(wall_rates)
    median_wall_rate = np.median(wall_rates)
    
    mean_sim_rate = np.mean(sim_rates)
    median_sim_rate = np.median(sim_rates)
    
    mean_ev_per_sim = np.mean(ev_per_sims)
    
    print("\n=== STEADY-STATE BENCHMARK METRICS (t in [84, 200] s) ===")
    print(f"Number of steady-state checkpoints: {len(ss_recs)}")
    print(f"Mean Event Rate (events/wall-sec): {mean_wall_rate:.1f} ± {std_wall_rate:.1f} ev/s")
    print(f"Median Event Rate (events/wall-sec): {median_wall_rate:.1f} ev/s")
    print(f"Mean Simulation Speed: {mean_sim_rate:.4f} sim-sec / wall-sec (Median: {median_sim_rate:.4f})")
    print(f"Wall-seconds required per simulated second in steady state: {1.0/median_sim_rate:.2f} s/sim-s (Mean: {1.0/mean_sim_rate:.2f} s/sim-s)")
    print(f"Mean Events generated per simulated second: {mean_ev_per_sim:,.0f} ev/sim-s")
    
    # Extrapolation to 420s
    # Total simulated time = 420s
    # Ramp-up [0, 84]s: took measured time from start to 84s
    # Steady state remaining: [84, 420]s = 336 simulated seconds
    # Remaining wall time = 336 s * (1.0 / simsec_sec)
    
    rem_sim = 420.0 - 84.0
    wall_per_sim_med = 1.0 / median_sim_rate
    wall_per_sim_mean = 1.0 / mean_sim_rate
    wall_per_sim_p90 = 1.0 / np.percentile(sim_rates, 10) # 10th percentile speed = high wall time
    wall_per_sim_p10 = 1.0 / np.percentile(sim_rates, 90) # 90th percentile speed = low wall time
    
    # Ramp up wall time [0, 84]s
    rec_84 = [r for r in records if r['t'] <= 84.0][-1]
    ramp_wall = rec_84['elapsed']
    
    extrap_wall_med = ramp_wall + rem_sim * wall_per_sim_med
    extrap_wall_mean = ramp_wall + rem_sim * wall_per_sim_mean
    extrap_wall_low = ramp_wall + rem_sim * wall_per_sim_p10
    extrap_wall_high = ramp_wall + rem_sim * wall_per_sim_p90
    
    total_projected_events = rec_84['event'] + rem_sim * mean_ev_per_sim
    
    print("\n=== EXTRAPOLATION TO N=350 AT 420 s ===")
    print(f"Projected Total Events: {total_projected_events:,.0f} events")
    print(f"Ramp-up [0, 84]s Measured Wall Time: {ramp_wall:.1f} s ({ramp_wall/60.0:.2f} min)")
    print(f"Steady-State [84, 420]s Projected Wall Time: {rem_sim * wall_per_sim_med:.1f} s ({rem_sim * wall_per_sim_med/60.0:.2f} min)")
    print(f"Total Projected Wall Time (Median Rate): {extrap_wall_med:.1f} s = {extrap_wall_med/60.0:.2f} min ({extrap_wall_med/3600.0:.2f} hours)")
    print(f"Uncertainty Range [p10, p90]: [{extrap_wall_low/60.0:.2f} min, {extrap_wall_high/60.0:.2f} min] ([{extrap_wall_low/3600.0:.2f} h, {extrap_wall_high/3600.0:.2f} h])")

