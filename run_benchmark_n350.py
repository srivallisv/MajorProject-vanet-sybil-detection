#!/usr/bin/env python3
"""
run_benchmark_n350.py — Executes N=350 benchmark for 120s and precisely measures wall-clock time,
event count, and steady-state event rate.
"""

import os
import sys
import time
import subprocess
import re

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
WORKSPACE_DIR = r"C:\vanet sybil detection"

def run_benchmark(sim_time="120s", seed=0):
    env = os.environ.copy()
    env['MSYSTEM'] = 'MINGW64'
    env['RUN_ID'] = "999"
    env['DENSITY'] = "350"
    env['SYBIL_SEED'] = str(seed)
    env['SYBIL_DENSITY'] = "350"

    sim_dir = "/c/vanet sybil detection/examples/veins"
    cmd = (
        f"export MSYSTEM=MINGW64 && . /etc/profile && "
        f"cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && "
        f"cd '{sim_dir}' && "
        f"opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins "
        f"-u Cmdenv "
        f"-c Benchmark_N350_200s "
        f"-r 0 "
        f"--seed-set={seed} "
        f"--sim-time-limit={sim_time} "
        f"urban_grid.ini"
    )

    print(f"=== Starting N=350 Benchmark (sim_time={sim_time}, seed={seed}) ===")
    t0 = time.perf_counter()
    res = subprocess.run([BASH_PATH, "-l", "-c", cmd], env=env, capture_output=True, text=True)
    t1 = time.perf_counter()
    wall_clock = t1 - t0

    # Parse events from output
    events = None
    ev_match = re.findall(r"Event #(\d+)\s+t=120", res.stdout)
    if not ev_match:
        ev_match = re.findall(r"Event #(\d+)", res.stdout)
        if ev_match:
            events = int(ev_match[-1])
    else:
        events = int(ev_match[-1])

    print(f"Benchmark finished in {wall_clock:.2f} s wall-clock.")
    print(f"Total events simulated: {events}")
    if events and wall_clock > 0:
        print(f"Overall event rate: {events / wall_clock:.1f} events/s")
    print("STDOUT tail (last 5 lines):")
    for line in res.stdout.strip().splitlines()[-5:]:
        print("  ", line)

    return wall_clock, events, res.returncode

if __name__ == '__main__':
    sim_time = sys.argv[1] if len(sys.argv) > 1 else "120s"
    wall_clock, events, code = run_benchmark(sim_time)
    sys.exit(code)

