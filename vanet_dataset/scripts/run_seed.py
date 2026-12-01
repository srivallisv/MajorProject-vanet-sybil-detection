#!/usr/bin/env python3
"""
run_seed.py — Executes a simulation for a specific seed from seed_registry.csv,
tracks telemetry (wall time, peak memory, battery, power plan),
executes join_logs.py, computes declared vs realized metrics, and runs validation.
"""

import sys
import os
import time
import datetime
import subprocess
import pandas as pd
import numpy as np

OMNET_DIR = r"C:\VANET\omnetpp-6.0.2"
BASH_PATH = os.path.join(OMNET_DIR, r"tools\win32.x86_64\usr\bin\bash.exe")
SIM_DIR = "/c/vanet sybil detection/examples/veins"
WORKSPACE_DIR = r"C:\vanet sybil detection"

def get_telemetry():
    res = subprocess.run(["powershell", "-NoProfile", "-Command", "Get-CimInstance Win32_Battery | Select-Object -ExpandProperty BatteryStatus; (powercfg /getactivescheme)"], capture_output=True, text=True)
    lines = [l.strip() for l in res.stdout.splitlines() if l.strip()]
    battery = lines[0] if len(lines) > 0 else "Unknown"
    plan = lines[1] if len(lines) > 1 else "Unknown"
    return battery, plan

def run_seed(seed_id, registry_csv="vanet_dataset/config/seed_registry.csv", sim_time="420s"):
    reg = pd.read_csv(registry_csv)
    row = reg[reg['seed_id'] == seed_id]
    if row.empty:
        raise ValueError(f"Seed ID {seed_id} not found in {registry_csv}")
    cfg = row.iloc[0].to_dict()

    density = int(cfg['density'])
    atk_frac = float(cfg['attacker_fraction'])
    m_max = int(cfg['m_max'])
    wm = float(cfg['w_multi'])
    wj = float(cfg['w_jump'])
    wi = float(cfg['w_irreg'])
    wv = float(cfg['w_vdf'])
    wf = float(cfg['w_full'])
    beta_a = float(cfg['beta_a'])
    beta_b = float(cfg['beta_b'])
    traffic_seed = int(cfg['traffic_seed'])
    veins_seed = int(cfg['veins_seed_set'])

    env = os.environ.copy()
    env['MSYSTEM'] = 'MINGW64'
    env['RUN_ID'] = str(seed_id)
    env['DENSITY'] = str(density)
    env['SYBIL_SEED'] = str(seed_id)
    env['SYBIL_DENSITY'] = str(density)
    env['ATTACKER_FRACTION'] = str(atk_frac)
    env['M_MAX'] = str(m_max)
    env['W_MULTI'] = str(wm)
    env['W_JUMP'] = str(wj)
    env['W_IRREG'] = str(wi)
    env['W_VDF'] = str(wv)
    env['W_FULL'] = str(wf)
    env['BETA_A'] = str(beta_a)
    env['BETA_B'] = str(beta_b)

    os.makedirs(os.path.join(WORKSPACE_DIR, "scratch"), exist_ok=True)
    os.makedirs(os.path.join(WORKSPACE_DIR, "vanet_dataset", "raw_logs"), exist_ok=True)
    os.makedirs(os.path.join(WORKSPACE_DIR, "vanet_dataset", "runs"), exist_ok=True)
    
    log_file = os.path.join(WORKSPACE_DIR, "scratch", f"sim_seed_{seed_id}.log")

    cmd = (
        f"export MSYSTEM=MINGW64 && . /etc/profile && "
        f"cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && "
        f"cd '{SIM_DIR}' && "
        f"opp_run_release -m -n .:../../src/veins --image-path=../../images -l ../../src/veins "
        f"-u Cmdenv "
        f"-c Seed_{seed_id} "
        f"-r 0 "
        f"--seed-set={veins_seed} "
        f"--sim-time-limit={sim_time} "
        f"urban_grid.ini"
    )

    bat_start, plan = get_telemetry()
    start_utc = datetime.datetime.now(datetime.timezone.utc).isoformat()
    t0 = time.perf_counter()

    with open(log_file, "w") as lf:
        proc = subprocess.Popen([BASH_PATH, "-l", "-c", cmd], env=env, stdout=lf, stderr=lf, text=True)
        
        max_rss = 0.0
        while proc.poll() is None:
            try:
                ps_cmd = f"(Get-Process opp_run_release -ErrorAction SilentlyContinue | Measure-Object -Property WorkingSet64 -Maximum).Maximum"
                ps_res = subprocess.run(["powershell", "-NoProfile", "-Command", ps_cmd], capture_output=True, text=True)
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
    wall_s = t1 - t0

    if proc.returncode != 0:
        with open(log_file, "r") as lf:
            err_tail = lf.read()[-1000:]
        raise RuntimeError(f"Seed {seed_id} failed with exit code {proc.returncode}:\n{err_tail}")

    # Check raw logs in examples/veins/raw_logs or vanet_dataset/raw_logs
    fog_csv = os.path.join(WORKSPACE_DIR, "examples", "veins", "raw_logs", f"fog_run_{seed_id}.csv")
    gt_csv = os.path.join(WORKSPACE_DIR, "examples", "veins", "raw_logs", f"gt_run_{seed_id}.csv")
    if not os.path.exists(fog_csv):
        fog_csv = os.path.join(WORKSPACE_DIR, "vanet_dataset", "raw_logs", f"fog_run_{seed_id}.csv")
    if not os.path.exists(gt_csv):
        gt_csv = os.path.join(WORKSPACE_DIR, "vanet_dataset", "raw_logs", f"gt_run_{seed_id}.csv")
    
    if not os.path.exists(fog_csv) or not os.path.exists(gt_csv):
        raise FileNotFoundError(f"Missing raw logs for seed {seed_id}: fog={os.path.exists(fog_csv)}, gt={os.path.exists(gt_csv)}")

    # Ensure copies are in vanet_dataset/raw_logs as well
    import shutil
    dest_fog = os.path.join(WORKSPACE_DIR, "vanet_dataset", "raw_logs", f"fog_run_{seed_id}.csv")
    dest_gt = os.path.join(WORKSPACE_DIR, "vanet_dataset", "raw_logs", f"gt_run_{seed_id}.csv")
    if os.path.abspath(fog_csv) != os.path.abspath(dest_fog):
        shutil.copy2(fog_csv, dest_fog)
    if os.path.abspath(gt_csv) != os.path.abspath(dest_gt):
        shutil.copy2(gt_csv, dest_gt)

    # Join logs
    from join_logs import join_run_logs, split_and_save_canonical_sidecar, CANONICAL_COLUMNS, SIDECAR_COLUMNS
    joined_csv = os.path.join(WORKSPACE_DIR, "vanet_dataset", "runs", f"joined_seed{seed_id}.csv")
    df_joined = join_run_logs(fog_csv, gt_csv)
    df_joined.to_csv(joined_csv, index=False)

    canon_csv, sidecar_csv = split_and_save_canonical_sidecar(df_joined, joined_csv)

    # Also save standard vanet_seed<ID>_* naming for convenience
    alt_canon = os.path.join(WORKSPACE_DIR, "vanet_dataset", "runs", f"vanet_seed{seed_id}_canonical.csv")
    alt_sidecar = os.path.join(WORKSPACE_DIR, "vanet_dataset", "runs", f"vanet_seed{seed_id}_sidecar_groundtruth_diagnostics.csv")
    df_joined[CANONICAL_COLUMNS].to_csv(alt_canon, index=False)
    df_joined[SIDECAR_COLUMNS].to_csv(alt_sidecar, index=False)

    # Compute Realized Metrics
    # Realized attacker fraction among concurrent vehicles in [120, 420]
    gt_df = pd.read_csv(gt_csv)
    gt_m = gt_df[(gt_df['timestamp'] >= 120.0) & (gt_df['timestamp'] <= 420.0)]
    
    # Non-ghost physical vehicles
    non_ghost = gt_m[gt_m['gt_is_ghost'] == 0]
    total_physical_conc = non_ghost.groupby('timestamp')['gt_vehicle_id'].nunique().mean()
    
    # Sybil physical vehicles (attacker)
    sybil_physical = non_ghost[non_ghost['gt_attack_profile'] != 'Genuine']
    sybil_conc = sybil_physical.groupby('timestamp')['gt_vehicle_id'].nunique().mean() if len(sybil_physical) > 0 else 0.0
    
    realized_atk_frac = (sybil_conc / total_physical_conc) if total_physical_conc > 0 else 0.0

    # Profile counts among attackers
    atk_vehicles = non_ghost[non_ghost['gt_attack_profile'] != 'Genuine'].drop_duplicates(subset=['gt_vehicle_id'])
    prof_counts = atk_vehicles['gt_attack_profile'].value_counts().to_dict()
    
    realized_mean_m = atk_vehicles['gt_n_concurrent'].mean() if len(atk_vehicles) > 0 else 1.0
    realized_mean_s = atk_vehicles['gt_intensity'].mean() if len(atk_vehicles) > 0 else 0.0

    # Share of empty/NaN VDF rows in joined dataset
    vdf_nan_pct = (df_joined['vdf_solve_time'].isna().mean()) * 100.0

    # Run validation
    from validate_dataset import validate
    val_ok, val_results = validate(df_joined, fog_csv, density, gt_csv, None)

    summary = {
        'seed_id': seed_id,
        'density': density,
        'wall_s': wall_s,
        'peak_rss_mb': max_rss,
        'bat_start': bat_start,
        'bat_end': bat_end,
        'plan': plan,
        'start_utc': start_utc,
        'end_utc': end_utc,
        'rows_fog': len(pd.read_csv(fog_csv)),
        'rows_gt': len(gt_df),
        'rows_joined': len(df_joined),
        'declared_atk_frac': atk_frac,
        'realized_atk_frac': realized_atk_frac,
        'declared_m_max': m_max,
        'realized_mean_m': realized_mean_m,
        'declared_beta': f"({beta_a},{beta_b})",
        'realized_mean_s': realized_mean_s,
        'declared_mix': f"{wm}/{wj}/{wi}/{wv}/{wf}",
        'profile_counts': prof_counts,
        'vdf_nan_pct': vdf_nan_pct,
        'val_ok': val_ok,
        'val_results': val_results
    }
    return summary

if __name__ == '__main__':
    seed_id = int(sys.argv[1]) if len(sys.argv) > 1 else 0
    sys.path.insert(0, os.path.join(WORKSPACE_DIR, "vanet_dataset", "scripts"))
    res = run_seed(seed_id)
    print(f"\n=== SUMMARY SEED {seed_id} ===")
    print(f"Wall time: {res['wall_s']:.2f} s | Peak RSS: {res['peak_rss_mb']:.1f} MB")
    print(f"Rows: Fog={res['rows_fog']}, Joined={res['rows_joined']}")
    print(f"Attacker frac: Declared={res['declared_atk_frac']:.2f}, Realized={res['realized_atk_frac']:.2f}")
    print(f"Mean m: Declared max={res['declared_m_max']}, Realized={res['realized_mean_m']:.2f}")
    print(f"Intensity: Declared Beta={res['declared_beta']}, Realized mean={res['realized_mean_s']:.3f}")
    print(f"Profiles: {res['profile_counts']}")
    print(f"VDF NaN: {res['vdf_nan_pct']:.2f}%")
    print(f"Validation: {'PASS' if res['val_ok'] else 'FAIL'}")
