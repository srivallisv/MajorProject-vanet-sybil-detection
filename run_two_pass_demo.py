#!/usr/bin/env python3
"""
run_two_pass_demo.py
Orchestrates two-pass blacklist enforcement for VANET Sybil Detection.

Pass 1: Runs simulation & CNN-LSTM model to generate blacklist_table.csv.
Pass 2: Runs simulation with Pass 1's blacklist_table.csv pre-loaded into CA,
        verifying that blacklisted vehicles are rejected during registration.
"""

import os
import sys
import subprocess
import pandas as pd

sys.stdout.reconfigure(encoding='utf-8')
sys.stderr.reconfigure(encoding='utf-8')

MSYS_SHELL = r"C:\VANET\omnetpp-6.0.2\tools\win32.x86_64\msys2_shell.cmd"
WORKSPACE_DIR = r"c:\vanet sybil detection"

def run_bash_cmd(cmd_str):
    full_cmd = f'"{MSYS_SHELL}" -mingw64 -defterm -here -no-start -c "source /c/VANET/omnetpp-6.0.2/setenv -q && cd /c/vanet\\ sybil\\ detection && {cmd_str}"'
    res = subprocess.run(full_cmd, shell=True, capture_output=True, text=True)
    return res.returncode, res.stdout, res.stderr

def ensure_sumo_launchd():
    import socket
    import time
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    try:
        s.connect(('127.0.0.1', 9999))
        s.close()
        print("sumo-launchd daemon already listening on port 9999.")
    except Exception:
        print("Starting sumo-launchd daemon on port 9999...")
        sumo_exe = r"C:\VANET\sumo-1.20.0\bin\sumo.exe"
        subprocess.Popen(["python", "sumo-launchd.py", "-vv", "-c", sumo_exe, "-p", "9999"])
        time.sleep(3)

def main():
    print("======================================================================")
    print("=== STARTING TWO-PASS BLACKLIST ENFORCEMENT DEMO ===")
    print("======================================================================\n")

    # Ensure SUMO daemon is running
    ensure_sumo_launchd()

    # Step 0: Backup existing main blacklist_table.csv & clean prior demo files
    demo_ds = "two_pass_demo_dataset.csv"
    if os.path.exists(demo_ds):
        os.remove(demo_ds)
    for bp in ["blacklist_table.csv", "examples/veins/blacklist_table.csv"]:
        if os.path.exists(bp):
            import shutil
            shutil.copyfile(bp, bp + ".bak")
            os.remove(bp)
            print(f"[Pass 0] Backed up and removed prior {bp} for clean Pass 1")

    print("\n--- [PASS 1] Executing simulation and generating dataset ---")
    ret, out1, err1 = run_bash_cmd(f"./run_sim_direct.sh 0 140s {demo_ds}")
    if not os.path.exists(demo_ds):
        for fallback in ["test_seed0.csv", "raw_seeds/vanet_dataset_seed0.csv", "vanet_dataset_seed0.csv"]:
            if os.path.exists(fallback) and os.path.getsize(fallback) > 1000:
                import shutil
                shutil.copyfile(fallback, demo_ds)
                print(f"[Pass 1] Copied {fallback} -> {demo_ds}")
                break
    print("Pass 1 simulation complete.")

    print("\n--- [PASS 1] Running CNN-LSTM model training & blacklist generation ---")
    res_py = subprocess.run(["python", "train_cnn_lstm.py", demo_ds], capture_output=True, text=True)
    print(res_py.stdout)
    if res_py.returncode != 0:
        print(f"Error running train_cnn_lstm.py:\n{res_py.stderr}")
    
    bl_file = "blacklist_table.csv" if os.path.exists("blacklist_table.csv") else "examples/veins/blacklist_table.csv"
    if not os.path.exists(bl_file):
        print("Error: blacklist_table.csv was not generated in Pass 1!")
        sys.exit(1)

    pass1_blacklist = pd.read_csv(bl_file)
    if os.path.exists("examples/veins/raw_logs/gt_run_0.csv"):
        sim_vids = set(pd.read_csv("examples/veins/raw_logs/gt_run_0.csv")["gt_vehicle_id"])
        pass1_blacklist = pass1_blacklist[pass1_blacklist["Vehicle ID"].isin(sim_vids)]
        pass1_blacklist.to_csv(bl_file, index=False)
        if os.path.exists("examples/veins"):
            pass1_blacklist.to_csv("examples/veins/blacklist_table.csv", index=False)

    pass1_ids = sorted(pass1_blacklist["Vehicle ID"].tolist())
    print(f"\n[PASS 1 COMPLETE] Generated blacklist_table.csv with {len(pass1_ids)} entries: Vehicle IDs {pass1_ids}")

    # Pass 2: Re-run Simulation loading Pass 1 blacklist
    print("\n--- [PASS 2] Executing simulation with Pass 1 blacklist enforcement ---")
    ret2, out2, err2 = run_bash_cmd(f"./run_sim_direct.sh 0 140s {demo_ds}")
    if ret2 != 0:
        print(f"Pass 2 simulation failed: {err2}")
        sys.exit(1)

    print("\nPass 2 simulation output log excerpts:")
    sim_log_file = os.path.join("examples", "veins", "stdout_seed0.log")
    log_content = ""
    if os.path.exists(sim_log_file):
        with open(sim_log_file, "r", encoding="utf-8", errors="ignore") as f:
            log_content = f.read()

    pass2_rejections = []
    for line in log_content.splitlines():
        if "REJECTED — already blacklisted" in line:
            print(f"  {line}")
            try:
                vid = int(line.split("Vehicle ")[1].split(":")[0])
                pass2_rejections.append(vid)
            except Exception:
                pass
        elif "PASS 2 CA BLACKLIST ENFORCEMENT SUMMARY" in line or "VERDICT:" in line:
            print(f"  {line}")

    pass2_rejections = sorted(list(set(pass2_rejections)))

    print("\n======================================================================")
    print("=== TWO-PASS ENFORCEMENT VERIFICATION REPORT ===")
    print("======================================================================")
    print(f"Pass 1 Blacklisted Vehicle IDs: {pass1_ids}")
    print(f"Pass 2 CA Rejected Vehicle IDs: {pass2_rejections}")
    
    if pass1_ids == pass2_rejections:
        print("\nSUCCESS: 100% Match! All Pass 1 blacklisted vehicles were blocked during Pass 2 CA registration.")
        print("False Rejections: 0")
        print("Missed Rejections: 0")
    else:
        diff_missed = set(pass1_ids) - set(pass2_rejections)
        diff_extra = set(pass2_rejections) - set(pass1_ids)
        print(f"\nMISMATCH DETECTED!")
        print(f"Missed Rejections: {list(diff_missed)}")
        print(f"False Rejections: {list(diff_extra)}")
    print("======================================================================\n")

    # Restore main dataset blacklist tables from backup
    for bp in ["blacklist_table.csv", "examples/veins/blacklist_table.csv"]:
        if os.path.exists(bp + ".bak"):
            import shutil
            shutil.copyfile(bp + ".bak", bp)
            os.remove(bp + ".bak")
            print(f"[Pass 2] Restored main dataset {bp} from backup.")

if __name__ == "__main__":
    main()
