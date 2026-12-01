#!/usr/bin/env python3
"""
run_repro_check.py — Executes N=100 Seed 0 twice under identical conditions
and verifies bit-for-bit identical SHA-256 hashes across both runs.
"""

import os
import sys
import time
import shutil
import hashlib
import datetime
import subprocess

WORKSPACE = r"C:\vanet sybil detection"
OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
SIM_DIR = "/c/vanet sybil detection/examples/veins"
RAW_DIR = os.path.join(WORKSPACE, "examples", "veins", "raw_logs")
REPRO_DIR = os.path.join(WORKSPACE, "repro_check")

def get_telemetry():
    res = subprocess.run(["powershell", "-Command", "Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus; (powercfg /getactivescheme)"], capture_output=True, text=True)
    lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
    battery = lines[0] if len(lines) > 0 else "Unknown"
    plan = lines[1] if len(lines) > 1 else "Unknown"
    return battery, plan

def compute_sha256(filepath):
    h = hashlib.sha256()
    with open(filepath, 'rb') as f:
        while chunk := f.read(65536):
            h.update(chunk)
    return h.hexdigest().upper()

def run_sim(run_id=0, density=100, seed=0, sim_time="420s"):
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

    t0 = time.time()
    res = subprocess.run([BASH_PATH, "-l", "-c", cmd], env=env, capture_output=True, text=True)
    t1 = time.time()
    return res.returncode, t1 - t0, res.stdout, res.stderr

def join_logs(fog_path, gt_path, out_path):
    cmd = [sys.executable, os.path.join(WORKSPACE, "vanet_dataset", "scripts", "join_logs.py"), fog_path, gt_path, out_path]
    res = subprocess.run(cmd, capture_output=True, text=True)
    print(res.stdout)
    if res.stderr:
        print("Join STDERR:", res.stderr)
    return res.returncode == 0

def main():
    os.makedirs(REPRO_DIR, exist_ok=True)
    runs_dir = os.path.join(WORKSPACE, "vanet_dataset", "runs")
    os.makedirs(runs_dir, exist_ok=True)

    print("=================================================================")
    print("         N=100 SEED 0 DETERMINISTIC REPRODUCIBILITY CHECK        ")
    print("=================================================================")

    # Run A
    bat_a, plan_a = get_telemetry()
    start_a = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"\n[RUN A] Starting at {start_a} | BatteryStatus={bat_a} | Plan={plan_a}")
    code_a, elapsed_a, out_a, err_a = run_sim(run_id=0, density=100, seed=0, sim_time="420s")
    end_a = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"[RUN A] Completed in {elapsed_a:.2f} s | Exit code: {code_a}")

    fog_src = os.path.join(RAW_DIR, "fog_run_0.csv")
    gt_src = os.path.join(RAW_DIR, "gt_run_0.csv")

    fog_a = os.path.join(REPRO_DIR, "runA_fog.csv")
    gt_a = os.path.join(REPRO_DIR, "runA_gt.csv")
    shutil.copy2(fog_src, fog_a)
    shutil.copy2(gt_src, gt_a)

    vanet_a = os.path.join(REPRO_DIR, "runA_vanet_N100_seed0.csv")
    join_logs(fog_a, gt_a, vanet_a)

    # Copy Run A as official vanet_N100_run0.csv
    shutil.copy2(vanet_a, os.path.join(runs_dir, "vanet_N100_run0.csv"))

    # Clean raw logs before Run B
    if os.path.exists(fog_src): os.remove(fog_src)
    if os.path.exists(gt_src): os.remove(gt_src)

    # Run B
    bat_b, plan_b = get_telemetry()
    start_b = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"\n[RUN B] Starting at {start_b} | BatteryStatus={bat_b} | Plan={plan_b}")
    code_b, elapsed_b, out_b, err_b = run_sim(run_id=0, density=100, seed=0, sim_time="420s")
    end_b = datetime.datetime.now(datetime.timezone.utc).isoformat()
    print(f"[RUN B] Completed in {elapsed_b:.2f} s | Exit code: {code_b}")

    fog_b = os.path.join(REPRO_DIR, "runB_fog.csv")
    gt_b = os.path.join(REPRO_DIR, "runB_gt.csv")
    shutil.copy2(fog_src, fog_b)
    shutil.copy2(gt_src, gt_b)

    vanet_b = os.path.join(REPRO_DIR, "runB_vanet_N100_seed0.csv")
    join_logs(fog_b, gt_b, vanet_b)

    # SHA-256 verification
    sha_fog_a = compute_sha256(fog_a)
    sha_fog_b = compute_sha256(fog_b)

    sha_gt_a = compute_sha256(gt_a)
    sha_gt_b = compute_sha256(gt_b)

    sha_vanet_a = compute_sha256(vanet_a)
    sha_vanet_b = compute_sha256(vanet_b)

    print("\n=================================================================")
    print("                    SHA-256 COMPARISON SUMMARY                   ")
    print("=================================================================")
    print(f"Fog Log Run A:   {sha_fog_a}")
    print(f"Fog Log Run B:   {sha_fog_b}")
    print(f"Fog Match:       {'PASS (IDENTICAL)' if sha_fog_a == sha_fog_b else 'FAIL'}")
    print("-----------------------------------------------------------------")
    print(f"GT Log Run A:    {sha_gt_a}")
    print(f"GT Log Run B:    {sha_gt_b}")
    print(f"GT Match:        {'PASS (IDENTICAL)' if sha_gt_a == sha_gt_b else 'FAIL'}")
    print("-----------------------------------------------------------------")
    print(f"Dataset Run A:   {sha_vanet_a}")
    print(f"Dataset Run B:   {sha_vanet_b}")
    print(f"Dataset Match:   {'PASS (IDENTICAL)' if sha_vanet_a == sha_vanet_b else 'FAIL'}")
    print("=================================================================")

if __name__ == '__main__':
    main()

