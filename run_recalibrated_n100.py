#!/usr/bin/env python3
"""
run_recalibrated_n100.py — Executes N=100 Seed 0 with recalibrated PHY (txPower = 9mW),
joins logs into canonical (27-col) and sidecar formats, runs validator, and computes
all Step 2 and Step 3 analytical metrics.
"""

import os
import sys
import time
import datetime
import subprocess
import pandas as pd
import numpy as np

WORKSPACE = r"C:\vanet sybil detection"
OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
SIM_DIR = "/c/vanet sybil detection/examples/veins"
RAW_DIR = os.path.join(WORKSPACE, "examples", "veins", "raw_logs")
RUNS_DIR = os.path.join(WORKSPACE, "vanet_dataset", "runs")

def get_telemetry():
    res = subprocess.run(["powershell", "-Command", "Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus; (powercfg /getactivescheme)"], capture_output=True, text=True)
    lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
    battery = lines[0] if len(lines) > 0 else "Unknown"
    plan = lines[1] if len(lines) > 1 else "Unknown"
    return battery, plan

def run_simulation(run_id=0, density=100, seed=0, sim_time="420s"):
    env = os.environ.copy()
    env['MSYSTEM'] = 'MINGW64'
    env['RUN_ID'] = str(run_id)
    env['DENSITY'] = str(density)
    env['SYBIL_SEED'] = str(seed)
    env['SYBIL_DENSITY'] = str(density)

    cmd = (
        f"export MSYSTEM=MINGW64 && . /etc/profile && "
        f"cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && "
        f"cd '{SIM_DIR}' && "
        f"opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins "
        f"-u Cmdenv "
        f"-c UrbanGrid_100 "
        f"-r 0 "
        f"--seed-set={seed} "
        f"--sim-time-limit={sim_time} "
        f"urban_grid.ini"
    )

    t0 = time.perf_counter()
    res = subprocess.run([BASH_PATH, "-l", "-c", cmd], env=env, capture_output=True, text=True)
    t1 = time.perf_counter()
    return res.returncode, t1 - t0, res.stdout, res.stderr

def main():
    os.makedirs(RUNS_DIR, exist_ok=True)
    bat_start, plan = get_telemetry()
    start_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print("=================================================================")
    print("    RUNNING N=100 SEED 0 SIMULATION WITH RECALIBRATED PHY (9mW)  ")
    print("=================================================================")
    print(f"Start: {start_utc} | BatteryStatus: {bat_start} | Plan: {plan}")

    code, wall_s, stdout, stderr = run_simulation(run_id=0, density=100, seed=0, sim_time="420s")
    end_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    bat_end, _ = get_telemetry()
    print(f"Completed in {wall_s:.2f} s ({wall_s/60:.2f} min) | Exit code: {code}")
    print(f"End: {end_utc} | BatteryStatus: {bat_end}")

    if code != 0:
        print("SIMULATION FAILED!")
        print("STDERR tail:\n", stderr[-1000:])
        sys.exit(code)

    # Join logs
    fog_file = os.path.join(RAW_DIR, "fog_run_0.csv")
    gt_file = os.path.join(RAW_DIR, "gt_run_0.csv")
    out_full = os.path.join(RUNS_DIR, "vanet_N100_run0_recalibrated.csv")

    join_cmd = [sys.executable, os.path.join(WORKSPACE, "vanet_dataset", "scripts", "join_logs.py"), fog_file, gt_file, out_full]
    join_res = subprocess.run(join_cmd, capture_output=True, text=True)
    print("\n--- JOIN OUTPUT ---")
    print(join_res.stdout)
    if join_res.stderr:
        print("Join STDERR:\n", join_res.stderr)

    # Canonical and Sidecar files
    canon_file = os.path.join(RUNS_DIR, "vanet_N100_run0_recalibrated_canonical.csv")
    sidecar_file = os.path.join(RUNS_DIR, "vanet_N100_run0_recalibrated_sidecar_groundtruth_diagnostics.csv")

    # Run validation on canonical file
    rsu_raw = os.path.join(RAW_DIR, "rsu_receptions_run_0.csv")
    val_cmd = [sys.executable, os.path.join(WORKSPACE, "vanet_dataset", "scripts", "validate_dataset.py"), canon_file, rsu_raw, "100", gt_file]
    val_res = subprocess.run(val_cmd, capture_output=True, text=True)
    print("\n--- VALIDATION REPORT ON CANONICAL FILE ---")
    print(val_res.stdout)
    if val_res.stderr:
        print("Validation STDERR:\n", val_res.stderr)

    # PDR Analysis
    df = pd.read_csv(out_full)
    gen = df[df['label'] == 'Genuine'].copy()
    print("\n=================================================================")
    print("                RECALIBRATED PDR vs DISTANCE CURVE               ")
    print("=================================================================")
    print(f"Total rows: {len(df)} (Genuine: {len(gen)}, Sybil: {len(df)-len(gen)})")
    over_300 = (gen['dist_to_rsu'] > 300).sum()
    print(f"Genuine rows with dist_to_rsu > 300m: {over_300} ({over_300/len(gen)*100:.2f}%) [was 24.41%]")
    print(f"Max dist_to_rsu: {gen['dist_to_rsu'].max():.2f} m [was 613.88 m]")

    bins = np.arange(0, 650, 50)
    gen['dist_bin'] = pd.cut(gen['dist_to_rsu'], bins=bins)
    grouped = gen.groupby('dist_bin', observed=False).agg(
        count=('pdr', 'count'),
        mean_pdr=('pdr', 'mean'),
        median_pdr=('pdr', 'median'),
        mean_rssi=('rssi', 'mean')
    ).reset_index()
    print(grouped.to_string(index=False))

    # Mean neighbor count
    print(f"\nMean neighbor_count: {df['neighbor_count'].mean():.2f} (Genuine: {gen['neighbor_count'].mean():.2f})")

if __name__ == '__main__':
    main()

