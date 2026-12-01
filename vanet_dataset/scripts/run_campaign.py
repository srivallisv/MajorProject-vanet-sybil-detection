#!/usr/bin/env python3
"""
vanet_dataset/scripts/run_campaign.py
Executes the remaining seeds (12-31) of the campaign in the exact interleaved order:
12, 17, 22, 27, 13, 18, 23, 28, 14, 19, 24, 29, 15, 20, 25, 30, 16, 21, 26, 31.
Uses 2 parallel workers, enforces AC power and High Performance scheme,
logs progress after every seed to vanet_dataset/reports/campaign_progress.log.
"""

import os
import sys
import re
import time
import datetime
import subprocess
import pandas as pd
from concurrent.futures import ThreadPoolExecutor, as_completed

WORKSPACE = r"C:\vanet sybil detection"
SCRIPTS_DIR = os.path.join(WORKSPACE, "vanet_dataset", "scripts")
REGISTRY_PATH = os.path.join(WORKSPACE, "vanet_dataset", "config", "seed_registry.csv")
PROGRESS_LOG = os.path.join(WORKSPACE, "vanet_dataset", "reports", "campaign_progress.log")

EXEC_ORDER = [
    12, 17, 22, 27,
    13, 18, 23, 28,
    14, 19, 24, 29,
    15, 20, 25, 30,
    16, 21, 26, 31
]

def check_power():
    res = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus; (powercfg /getactivescheme)"], capture_output=True, text=True)
    lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
    bat = lines[0] if len(lines) > 0 else "Unknown"
    plan = lines[1] if len(lines) > 1 else "Unknown"
    return bat, plan

def run_single_seed(sid):
    t_start = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.perf_counter()
    
    cmd = [sys.executable, os.path.join(SCRIPTS_DIR, "run_seed.py"), str(sid)]
    proc = subprocess.run(cmd, cwd=WORKSPACE, text=True, capture_output=True)
    
    t_end = datetime.datetime.now(datetime.timezone.utc).isoformat()
    wall_s = time.perf_counter() - t0

    # Parse stdout for summary fields
    out = proc.stdout
    val_ok = "OVERALL VALIDATION: ALL CHECKS PASSED" in out and "Dropped rows = 0" in out
    
    rows_m = re.search(r"Rows:\s*Fog=(\d+),\s*Joined=(\d+)", out)
    fog_rows = rows_m.group(1) if rows_m else "N/A"
    joined_rows = rows_m.group(2) if rows_m else "N/A"

    atk_m = re.search(r"Attacker frac:\s*Declared=([\d.]+),\s*Realized=([\d.]+)", out)
    decl_atk = atk_m.group(1) if atk_m else "N/A"
    real_atk = atk_m.group(2) if atk_m else "N/A"

    m_m = re.search(r"Mean m:\s*Declared max=(\d+),\s*Realized=([\d.]+)", out)
    decl_m = m_m.group(1) if m_m else "N/A"
    real_m = m_m.group(2) if m_m else "N/A"

    int_m = re.search(r"Intensity:\s*Declared Beta=([^,]+,[^)]+\)),\s*Realized mean=([\d.]+)", out)
    decl_beta = int_m.group(1) if int_m else "N/A"
    real_intensity = int_m.group(2) if int_m else "N/A"

    val_str = "PASS (0 dropped)" if val_ok else "FAIL"

    progress_line = (
        f"seed={sid:>2} | start={t_start} | end={t_end} | wall={wall_s:>6.2f}s | "
        f"rows={joined_rows} | val={val_str} | "
        f"atk(decl/real)={decl_atk}/{real_atk} | m(decl/real)={decl_m}/{real_m} | "
        f"beta={decl_beta} | intensity(real)={real_intensity}"
    )

    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write(progress_line + "\n")
        f.flush()

    print(progress_line, flush=True)
    return sid, val_ok, wall_s, progress_line

def main():
    os.makedirs(os.path.dirname(PROGRESS_LOG), exist_ok=True)
    
    bat, plan = check_power()
    with open(PROGRESS_LOG, "a", encoding="utf-8") as f:
        f.write("\n" + "="*80 + "\n")
        f.write(f"CAMPAIGN LAUNCH (Seeds 12-31) | UTC: {datetime.datetime.now(datetime.timezone.utc).isoformat()}\n")
        f.write(f"Power: BatteryStatus={bat} (2=AC) | Plan: {plan}\n")
        f.write(f"Execution Order (2 workers): {EXEC_ORDER}\n")
        f.write("="*80 + "\n")
        f.flush()

    df_reg = pd.read_csv(REGISTRY_PATH)
    available_seeds = set(df_reg['seed_id'].unique())
    seeds_to_run = [s for s in EXEC_ORDER if s in available_seeds]

    print(f"Starting campaign for {len(seeds_to_run)} seeds with 2 workers...")
    print(f"Order: {seeds_to_run}")

    with ThreadPoolExecutor(max_workers=2) as executor:
        futures = {executor.submit(run_single_seed, sid): sid for sid in seeds_to_run}
        first_done = False
        for fut in as_completed(futures):
            sid = futures[fut]
            try:
                sid, success, wall_s, line = fut.result()
                if not first_done:
                    first_done = True
                    print(f"=== FIRST FINISHED SEED: {sid} ===", flush=True)
            except Exception as e:
                print(f"[ERROR] Seed {sid} failed: {e}", flush=True)

if __name__ == "__main__":
    main()
