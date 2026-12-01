#!/usr/bin/env python3
"""
run_benchmarks_120s.py — Runs 120 s benchmarks for N=250 and N=300,
logging telemetry, wall clock, event counts, event rates, and peak working set.
"""

import os
import sys
import time
import re
import datetime
import subprocess

WORKSPACE = r"C:\vanet sybil detection"
OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
SIM_DIR = "/c/vanet sybil detection/examples/veins"

def get_telemetry():
    res = subprocess.run(["powershell", "-Command", "Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus; (powercfg /getactivescheme)"], capture_output=True, text=True)
    lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
    battery = lines[0] if len(lines) > 0 else "Unknown"
    plan = lines[1] if len(lines) > 1 else "Unknown"
    return battery, plan

def run_bench(density, sim_time="120s", run_id=9999):
    env = os.environ.copy()
    env['MSYSTEM'] = 'MINGW64'
    env['RUN_ID'] = str(run_id)
    env['DENSITY'] = str(density)
    env['SYBIL_SEED'] = "0"
    env['SYBIL_DENSITY'] = str(density)

    cmd = (
        f"export MSYSTEM=MINGW64 && . /etc/profile && "
        f"cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && "
        f"cd '{SIM_DIR}' && "
        f"opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins "
        f"-u Cmdenv "
        f"-c UrbanGrid_{density} "
        f"-r 0 "
        f"--seed-set=0 "
        f"--sim-time-limit={sim_time} "
        f"urban_grid.ini"
    )

    bat_start, plan = get_telemetry()
    start_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.perf_counter()

    log_file = f"scratch/bench_{density}_{run_id}.log"
    os.makedirs("scratch", exist_ok=True)
    with open(log_file, "w") as lf:
        proc = subprocess.Popen([BASH_PATH, "-l", "-c", cmd], env=env, stdout=lf, stderr=lf, text=True)
        
        max_rss = 0.0
        while proc.poll() is None:
            try:
                ps_cmd = "(Get-Process opp_run_release -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Maximum).Maximum"
                ps_res = subprocess.run(["powershell", "-Command", ps_cmd], capture_output=True, text=True)
                out = ps_res.stdout.strip()
                if out:
                    rss = float(out) / (1024 * 1024)
                    if rss > max_rss:
                        max_rss = rss
            except Exception:
                pass
            time.sleep(1.0)

    t1 = time.perf_counter()
    end_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    bat_end, _ = get_telemetry()
    wall = t1 - t0

    with open(log_file, "r") as lf:
        stdout = lf.read()

    # Parse total events
    total_events = 0
    match = re.search(r"Simulation time limit reached -- at t=120s, event #(\d+)", stdout)
    if not match:
        match = re.search(r"event #(\d+)", stdout)
    if match:
        total_events = int(match.group(1))

    # Parse 10s intervals
    intervals = []
    for line in stdout.splitlines():
        if "** Event #" in line and "Elapsed:" in line:
            m = re.search(r"\*\* Event #(\d+)\s+t=(\d+)\s+Elapsed:\s*([\d\.]+)s", line)
            if m:
                intervals.append((int(m.group(2)), int(m.group(1)), float(m.group(3))))

    return {
        'density': density,
        'sim_time': sim_time,
        'wall_s': wall,
        'events': total_events,
        'ev_per_s': total_events / wall if wall > 0 else 0,
        'peak_rss_mb': max_rss,
        'bat_start': bat_start,
        'bat_end': bat_end,
        'plan': plan,
        'start_utc': start_utc,
        'end_utc': end_utc,
        'intervals': intervals,
        'stdout_tail': stdout[-800:] if len(stdout) > 800 else stdout
    }

if __name__ == '__main__':
    import json
    all_res = []
    for n in [250, 300]:
        print(f"\n=======================================================")
        print(f"       BENCHMARK RUN: N={n}, 120s SIMULATION TIME      ")
        print(f"=======================================================")
        res = run_bench(n, sim_time="120s", run_id=9000+n)
        all_res.append(res)
        print(f"Start: {res['start_utc']} | End: {res['end_utc']}")
        print(f"Battery: Start={res['bat_start']}, End={res['bat_end']} | Plan: {res['plan']}")
        print(f"Wall time: {res['wall_s']:.2f} s ({res['wall_s']/60:.2f} min)")
        print(f"Total events: {res['events']:,}")
        print(f"Throughput: {res['ev_per_s']:,.1f} events/wall-s")
        print(f"Peak Working Set (RSS): {res['peak_rss_mb']:.1f} MB")
        print("Intervals (t, event, elapsed):", res['intervals'])

    out_json = os.path.join(WORKSPACE, "vanet_dataset", "reports", "benchmarks_120s.json")
    os.makedirs(os.path.dirname(out_json), exist_ok=True)
    with open(out_json, "w") as f:
        json.dump(all_res, f, indent=2)
    print(f"Saved benchmark results to {out_json}")

