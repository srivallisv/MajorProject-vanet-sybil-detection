#!/usr/bin/env python3
"""
verify_parallel_sha.py — Verifies bit-for-bit SHA-256 equality of the same seed
run alone vs in parallel with another independent simulation process.
"""

import os
import sys
import time
import subprocess
import hashlib
import pandas as pd

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
SIM_DIR = "/c/vanet sybil detection/examples/veins"

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()

def launch_sim(run_id, density=100, sim_time="30s", seed=77):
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

if __name__ == '__main__':
    print("=== Testing Standalone Run (Seed=77, RunID=881) ===")
    p1 = launch_sim(881, density=100, sim_time="30s", seed=77)
    p1.wait()
    sha_alone = compute_sha256("examples/veins/raw_logs/fog_run_881.csv")
    print(f"Standalone Fog SHA-256: {sha_alone}")

    print("\n=== Testing Parallel Runs (Seed=77 on RunID=882 in parallel with Seed=99 on RunID=883) ===")
    p_par1 = launch_sim(882, density=100, sim_time="30s", seed=77)
    p_par2 = launch_sim(883, density=100, sim_time="30s", seed=99)
    p_par1.wait()
    p_par2.wait()
    sha_par = compute_sha256("examples/veins/raw_logs/fog_run_882.csv")
    print(f"Parallel Fog SHA-256:   {sha_par}")

    print("\n=== VERIFICATION RESULT ===")
    if sha_alone == sha_par:
        print(f"SUCCESS: Bit-for-bit SHA-256 match confirmed! ({sha_alone})")
    else:
        print(f"FAILURE: Hash mismatch!\nAlone:    {sha_alone}\nParallel: {sha_par}")

    # Clean up test files
    for r in [881, 882, 883]:
        for prefix in ['fog_run_', 'gt_run_', 'rsu_receptions_run_']:
            f = f"examples/veins/raw_logs/{prefix}{r}.csv"
            if os.path.exists(f): os.remove(f)

