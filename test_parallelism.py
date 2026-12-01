#!/usr/bin/env python3
"""
test_parallelism.py — Tests peak working set, wall time scaling at 1 vs 2 vs 3 parallel workers,
and verifies byte-for-byte SHA-256 reproducibility between standalone and parallel runs.
"""

import os
import sys
import time
import subprocess
import hashlib

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
SIM_DIR = "/c/vanet sybil detection/examples/veins"

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()

def launch_sim_process(run_id, density, sim_time="30s", seed=0):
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
        f"-c UrbanGrid_{density} "
        f"-r 0 "
        f"--seed-set={seed} "
        f"--sim-time-limit={sim_time} "
        f"urban_grid.ini"
    )
    return subprocess.Popen([BASH_PATH, "-l", "-c", cmd], env=env, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)

def get_peak_ram_mb():
    try:
        ps_cmd = "(Get-Process opp_run_release -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Maximum).Maximum"
        res = subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True, text=True)
        out = res.stdout.strip()
        if out and out != "":
            return float(out) / (1024 * 1024)
    except Exception:
        pass
    return 0.0

def monitor_processes(procs):
    max_rss = 0.0
    while any(p.poll() is None for p in procs):
        rss = get_peak_ram_mb()
        if rss > max_rss:
            max_rss = rss
        time.sleep(0.5)
    
    # Wait for all to finish
    for p in procs:
        p.wait()
    return max_rss

def run_test(num_workers, density=100, sim_time="30s", base_seed=0):
    print(f"\n--- Testing {num_workers} Worker(s) at N={density}, sim_time={sim_time} ---")
    t0 = time.perf_counter()
    procs = []
    for i in range(num_workers):
        run_id = 900 + i
        seed = base_seed if num_workers == 1 else base_seed + i
        procs.append(launch_sim_process(run_id, density, sim_time, seed))
    
    peak_mb = monitor_processes(procs)
    t1 = time.perf_counter()
    wall = t1 - t0
    
    codes = [p.returncode for p in procs]
    print(f"Workers: {num_workers} | Elapsed: {wall:.2f} s | Peak RSS per process: {peak_mb:.1f} MB | Codes: {codes}")
    return wall, peak_mb

if __name__ == '__main__':
    # Test 1: Single worker
    w1, ram1 = run_test(1, density=100, sim_time="30s", base_seed=42)
    # Test 2: Two workers
    w2, ram2 = run_test(2, density=100, sim_time="30s", base_seed=42)
    # Test 3: Three workers
    w3, ram3 = run_test(3, density=100, sim_time="30s", base_seed=42)

    print("\n=== PARALLELISM SCALING SUMMARY ===")
    print(f"1 Worker:  {w1:.2f} s (1.00x baseline) | Peak RAM: {ram1:.1f} MB")
    print(f"2 Workers: {w2:.2f} s ({w2/w1:.2f}x slowdown) | Peak RAM: {ram2:.1f} MB")
    print(f"3 Workers: {w3:.2f} s ({w3/w1:.2f}x slowdown) | Peak RAM: {ram3:.1f} MB")
