#!/usr/bin/env python3
"""
run_single_sim.py — Runs a single Veins simulation instance under MSYS2 / MINGW64.
Sets RUN_ID and DENSITY environment variables for the C++ logging modules.
"""

import sys
import os
import subprocess

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
WORKSPACE_DIR = r"C:\vanet sybil detection"

def run_simulation(run_id=0, density=100, sim_time="420s", seed=0):
    env = os.environ.copy()
    env['MSYSTEM'] = 'MINGW64'
    env['RUN_ID'] = str(run_id)
    env['DENSITY'] = str(density)
    env['SYBIL_SEED'] = str(seed)
    env['SYBIL_DENSITY'] = str(density)

    # Convert paths to MSYS2 format
    sim_dir = "/c/vanet sybil detection/examples/veins"
    cmd = (
        f"export MSYSTEM=MINGW64 && . /etc/profile && "
        f"cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && "
        f"cd '{sim_dir}' && "
        f"opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins "
        f"-u Cmdenv "
        f"-c UrbanGrid_{density} "
        f"-r 0 "
        f"--seed-set={seed} "
        f"--sim-time-limit={sim_time} "
        f"urban_grid.ini"
    )

    print(f"Launching simulation: Run={run_id}, Density={density}, Seed={seed}, Time={sim_time}...")
    res = subprocess.run([BASH_PATH, "-l", "-c", cmd], env=env, capture_output=True, text=True)
    
    print("STDOUT tail:")
    print(res.stdout[-1500:] if len(res.stdout) > 1500 else res.stdout)
    if res.stderr:
        print("STDERR tail:")
        print(res.stderr[-1500:] if len(res.stderr) > 1500 else res.stderr)
    print(f"Simulation process exited with code: {res.returncode}")
    return res.returncode

if __name__ == '__main__':
    run_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    density = int(sys.argv[2]) if len(sys.argv) > 2 else 100
    sim_time = sys.argv[3] if len(sys.argv) > 3 else "420s"
    seed = int(sys.argv[4]) if len(sys.argv) > 4 else 0
    code = run_simulation(run_id, density, sim_time, seed)
    sys.exit(code)

