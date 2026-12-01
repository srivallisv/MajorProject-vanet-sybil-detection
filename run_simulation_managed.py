#!/usr/bin/env python3
"""
run_simulation_managed.py — Managed execution for VANET simulation runs.
Logs BatteryStatus, Power Plan, Start/End wall time in every run header.
"""

import os
import sys
import time
import subprocess
from datetime import datetime

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
WORKSPACE_DIR = r"C:\vanet sybil detection"

def get_system_telemetry():
    telemetry = {}
    try:
        ps_cmd = "Get-CimInstance -ClassName Win32_Battery | Select-Object EstimatedChargeRemaining, BatteryStatus | ConvertTo-Json"
        res = subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True, text=True)
        import json
        data = json.loads(res.stdout)
        telemetry['battery_pct'] = data.get('EstimatedChargeRemaining', 'N/A')
        b_status = data.get('BatteryStatus', 'N/A')
        # 1 = Discharging (Battery), 2 = AC / Charging
        telemetry['battery_status'] = f"{b_status} ({'Battery (DC)' if b_status == 1 else 'AC Mains (Plugged in)' if b_status == 2 else 'Other'})"
    except Exception as e:
        telemetry['battery_pct'] = 'N/A'
        telemetry['battery_status'] = f"Error: {e}"

    try:
        res = subprocess.run(["powercfg", "/getactivescheme"], capture_output=True, text=True)
        telemetry['power_plan'] = res.stdout.strip()
    except Exception as e:
        telemetry['power_plan'] = f"Error: {e}"

    return telemetry

def run_simulation(run_id=0, density=100, sim_time="420s", seed=0, config="UrbanGrid"):
    env = os.environ.copy()
    env['MSYSTEM'] = 'MINGW64'
    env['RUN_ID'] = str(run_id)
    env['DENSITY'] = str(density)
    env['SYBIL_SEED'] = str(seed)
    env['SYBIL_DENSITY'] = str(density)

    telemetry = get_system_telemetry()
    start_dt = datetime.now()
    start_time_str = start_dt.strftime("%Y-%m-%d %H:%M:%S")

    print("=" * 70)
    print(f"RUN HEADER: Density N={density}, Seed={seed}, RunID={run_id}, Time={sim_time}")
    print(f"Start Wall Time: {start_time_str}")
    print(f"Battery Status:  {telemetry['battery_status']} ({telemetry['battery_pct']}%)")
    print(f"Active Power:    {telemetry['power_plan']}")
    print("=" * 70)

    sim_dir = "/c/vanet sybil detection/examples/veins"
    cmd = (
        f"export MSYSTEM=MINGW64 && . /etc/profile && "
        f"cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && "
        f"cd '{sim_dir}' && "
        f"opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins "
        f"-u Cmdenv "
        f"-c {config} "
        f"-r 0 "
        f"--seed-set={seed} "
        f"--sim-time-limit={sim_time} "
        f"urban_grid.ini"
    )

    t0 = time.perf_counter()
    res = subprocess.run([BASH_PATH, "-l", "-c", cmd], env=env, capture_output=True, text=True)
    t1 = time.perf_counter()
    wall_clock = t1 - t0

    end_dt = datetime.now()
    end_time_str = end_dt.strftime("%Y-%m-%d %H:%M:%S")

    print("-" * 70)
    print(f"RUN FOOTER: RunID={run_id}, Density N={density}, Seed={seed}")
    print(f"End Wall Time:   {end_time_str}")
    print(f"Elapsed Time:    {wall_clock:.2f} s ({wall_clock/60:.2f} min)")
    print(f"Exit Code:       {res.returncode}")
    print("-" * 70)
    if res.returncode != 0:
        print("ERROR TAIL:")
        print(res.stderr[-1000:] if res.stderr else res.stdout[-1000:])
    return res.returncode, wall_clock

if __name__ == '__main__':
    run_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    density = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    sim_time = sys.argv[3] if len(sys.argv) > 3 else "420s"
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    config = sys.argv[5] if len(sys.argv) > 5 else "UrbanGrid"
    code, _ = run_simulation(run_id, density, sim_time, seed, config)
    sys.exit(code)

