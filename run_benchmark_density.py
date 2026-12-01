#!/usr/bin/env python3
"""
run_benchmark_density.py — Runs a 120s benchmark for any specified density N on UrbanGrid_{N}.
Logs BatteryStatus, Power Plan, Start/End wall time, total events, and event rate.
"""

import os
import sys
import time
import subprocess
import re
from datetime import datetime

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
SIM_DIR = "/c/vanet sybil detection/examples/veins"

def get_telemetry():
    t = {}
    try:
        ps_cmd = "Get-CimInstance -ClassName Win32_Battery | Select-Object EstimatedChargeRemaining, BatteryStatus | ConvertTo-Json"
        res = subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True, text=True)
        import json
        data = json.loads(res.stdout)
        t['pct'] = data.get('EstimatedChargeRemaining', 'N/A')
        st = data.get('BatteryStatus', 'N/A')
        t['status'] = f"{st} ({'Battery (DC)' if st == 1 else 'AC Mains' if st == 2 else 'Other'})"
    except Exception as e:
        t['pct'] = 'N/A'; t['status'] = f"Err: {e}"
    try:
        res = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
        t['plan'] = res.stdout.strip()
    except Exception as e:
        t['plan'] = f"Err: {e}"
    return t

def benchmark(density=250, sim_time="120s", seed=0):
    env = os.environ.copy()
    env['MSYSTEM'] = 'MINGW64'
    env['RUN_ID'] = f"bench_{density}"
    env['DENSITY'] = str(density)
    env['SYBIL_SEED'] = str(seed)
    env['SYBIL_DENSITY'] = str(density)

    tel = get_telemetry()
    start_dt = datetime.now()
    print("=" * 70)
    print(f"BENCHMARK HEADER: Density N={density}, Seed={seed}, SimTime={sim_time}")
    print(f"Start Time:     {start_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Battery Status: {tel['status']} ({tel['pct']}%)")
    print(f"Power Plan:     {tel['plan']}")
    print("=" * 70)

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

    t0 = time.perf_counter()
    res = subprocess.run([BASH_PATH, "-l", "-c", cmd], env=env, capture_output=True, text=True)
    t1 = time.perf_counter()
    wall = t1 - t0

    # Extract event count
    events = None
    ev_matches = re.findall(r"Event #(\d+)", res.stdout)
    if ev_matches:
        events = int(ev_matches[-1])

    end_dt = datetime.now()
    print("-" * 70)
    print(f"BENCHMARK FOOTER: Density N={density}")
    print(f"End Time:       {end_dt.strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"Wall Clock:     {wall:.2f} s ({wall/60:.2f} min)")
    print(f"Total Events:   {events:,d}" if events else "Total Events: N/A")
    if events and wall > 0:
        print(f"Throughput:     {events/wall:,.1f} events/s")
    print(f"Exit Code:      {res.returncode}")
    print("-" * 70)

    # Clean up bench raw logs
    for pfx in ['fog_run_', 'gt_run_', 'rsu_receptions_run_']:
        f = f"examples/veins/raw_logs/{pfx}bench_{density}.csv"
        if os.path.exists(f): os.remove(f)

    return wall, events, res.returncode

if __name__ == '__main__':
    d = int(sys.argv[1]) if len(sys.argv) > 1 else 250
    st = sys.argv[2] if len(sys.argv) > 2 else "120s"
    wall, events, code = benchmark(d, st)
    sys.exit(code)

