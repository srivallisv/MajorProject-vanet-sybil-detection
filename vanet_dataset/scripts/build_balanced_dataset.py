#!/usr/bin/env python3
"""Build the paper-style dataset: 32 seeds x 2,500 rows = 80,000 rows, exactly 50% Genuine / 50% Sybil per seed.
Layer-1 scores were computed by the fog node on the FULL traffic of each seed; this script only SELECTS rows, it never edits a value.
Selection is by PHYSICAL vehicle (a Sybil attacker is taken with all its pseudonyms), so train/val/test can later be split by vehicle.
The last vehicle of each class is trimmed by dropping its latest seconds (the project pads short histories, so short tracks are allowed).
usage: python build_balanced_dataset.py joined_dir seed_registry.csv out_dir [--rows-per-seed 2500]
       joined_dir holds joined_seed<ID>.csv (the simulator's joined CSV, 46 columns)."""
import sys, os, argparse, numpy as np, pandas as pd
ap = argparse.ArgumentParser(); ap.add_argument("joined_dir"); ap.add_argument("registry"); ap.add_argument("out_dir")
ap.add_argument("--rows-per-seed", type=int, default=2500); a = ap.parse_args()
os.makedirs(a.out_dir, exist_ok=True)
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
CANON = {"pseudonym_id":"Vehicle ID","timestamp":"Timestamp","x":"X Position","y":"Y Position","speed":"Speed","acceleration":"Acceleration",
 "heading":"Direction","lane_id":"Lane ID","neighbor_count":"Neighbor Count","dist_to_rsu":"Distance to RSU","rsu_id":"Associated RSU ID",
 "vdf_solve_time":"VDF Solve Time (T_a)","vdf_expected_time":"Expected VDF Time (T_e)","rssi":"RSSI","pdr":"Packet Delivery Ratio",
 "e2e_delay":"End-to-End Delay","vdf_score":"VDF Score","spatial_score":"Spatial Score","temporal_score":"Temporal Score","history_score":"History Score",
 "w_vdf":"Dynamic Weight (alpha)","w_spatial":"Dynamic Weight (beta)","w_temporal":"Dynamic Weight (gamma)","w_history":"Dynamic Weight (delta)",
 "suspicion_score":"Suspicion Score","t_ss":"Dynamic Threshold (T_ss)","label":"Label"}
quota = a.rows_per_seed // 2
reg = pd.read_csv(a.registry).set_index("seed_id")
parts, report = [], []
for sid in sorted(reg.index):
    f = os.path.join(a.joined_dir, f"joined_seed{sid}.csv")
    if not os.path.exists(f): print("MISSING seed", sid); continue
    d = pd.read_csv(f); rng = np.random.default_rng(10_000 + sid)
    assert d.groupby("gt_vehicle_uid").label.nunique().max() == 1, "a vehicle has two labels"
    pick = []
    for lab in ("Genuine", "Sybil"):
        sub = d[d.label == lab]; vids = sub.gt_vehicle_uid.unique(); rng.shuffle(vids); got = 0
        assert sub.shape[0] >= quota, f"seed {sid}: only {sub.shape[0]} {lab} rows (< {quota})"
        for v in vids:
            r = sub[sub.gt_vehicle_uid == v].sort_values(["timestamp", "pseudonym_id"])
            take = r.iloc[:quota - got]; pick.append(take); got += len(take)
            if got == quota: break
    s = pd.concat(pick).sort_values(["label", "gt_vehicle_uid", "pseudonym_id", "timestamp"]).reset_index(drop=True)
    s.insert(0, "seed_id", sid); parts.append(s)
    report.append(dict(seed_id=sid, density=int(reg.loc[sid, "density"]), rows=len(s), genuine=int((s.label=="Genuine").sum()),
        sybil=int((s.label=="Sybil").sum()), vehicles=s.gt_vehicle_uid.nunique(), attacker_vehicles=s[s.label=="Sybil"].gt_vehicle_uid.nunique(),
        pseudonyms=s.pseudonym_id.nunique(), full_run_rows=len(d), full_run_sybil_row_share=round((d.label=="Sybil").mean(), 3)))
all_ = pd.concat(parts, ignore_index=True)
side_cols = ["seed_id", "pseudonym_id", "timestamp"] + [c for c in all_.columns if c not in CANON and c not in ("seed_id",)]
canon = all_[list(CANON)].rename(columns=CANON)
canon.to_csv(os.path.join(a.out_dir, "vanet_dataset_80k.csv"), index=False)
all_[side_cols].to_csv(os.path.join(a.out_dir, "vanet_dataset_80k_sidecar.csv"), index=False)   # same row order as the canonical file
for sid, g in all_.groupby("seed_id"): g[list(CANON)].rename(columns=CANON).to_csv(os.path.join(a.out_dir, f"vanet_dataset_seed{sid}.csv"), index=False)
rep = pd.DataFrame(report); rep = rep.merge(reg.reset_index(), on=["seed_id", "density"]); rep.to_csv(os.path.join(a.out_dir, "seed_summary.csv"), index=False)
print(rep.to_string(index=False)); print(f"\nTOTAL rows {len(canon)} | Genuine {(canon.Label=='Genuine').sum()} | Sybil {(canon.Label=='Sybil').sum()} | columns {canon.shape[1]}")
