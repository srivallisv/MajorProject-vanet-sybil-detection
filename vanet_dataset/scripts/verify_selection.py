#!/usr/bin/env python3
"""Provenance proof: every row of the balanced dataset equals, value for value, a row of the simulator's joined log.
usage: python verify_selection.py joined_dir out_dir [rows_per_seed=2500]
 joined_dir: joined_seed<ID>.csv (46 columns)   out_dir: vanet_dataset_80k.csv + vanet_dataset_80k_sidecar.csv (from build_balanced_dataset.py)"""
import sys, os, numpy as np, pandas as pd
jd, od = sys.argv[1], sys.argv[2]; per = int(sys.argv[3]) if len(sys.argv) > 3 else 2500
c = pd.read_csv(os.path.join(od, "vanet_dataset_80k.csv")); s = pd.read_csv(os.path.join(od, "vanet_dataset_80k_sidecar.csv"))
REN = {"Vehicle ID":"pseudonym_id","Timestamp":"timestamp","X Position":"x","Y Position":"y","Speed":"speed","Acceleration":"acceleration","Direction":"heading",
 "Lane ID":"lane_id","Neighbor Count":"neighbor_count","Distance to RSU":"dist_to_rsu","Associated RSU ID":"rsu_id","VDF Solve Time (T_a)":"vdf_solve_time",
 "Expected VDF Time (T_e)":"vdf_expected_time","RSSI":"rssi","Packet Delivery Ratio":"pdr","End-to-End Delay":"e2e_delay","VDF Score":"vdf_score","Spatial Score":"spatial_score",
 "Temporal Score":"temporal_score","History Score":"history_score","Dynamic Weight (alpha)":"w_vdf","Dynamic Weight (beta)":"w_spatial","Dynamic Weight (gamma)":"w_temporal",
 "Dynamic Weight (delta)":"w_history","Suspicion Score":"suspicion_score","Dynamic Threshold (T_ss)":"t_ss","Label":"label"}
ok = True; msgs = []
def check(cond, text):
    global ok; ok &= bool(cond); msgs.append(("[PASS] " if cond else "[FAIL] ") + text)
check(len(c) == len(s) and (c["Vehicle ID"].values == s.pseudonym_id.values).all() and (c.Timestamp.values == s.timestamp.values).all(), "canonical and sidecar rows align one-to-one")
check(list(c.columns) == list(REN), f"canonical has exactly the 27 project columns ({c.shape[1]})")
check(not any(x.startswith("gt_") for x in c.columns), "no gt_* column in the canonical file")
c = c.rename(columns=REN); c["seed_id"] = s.seed_id.values
check(c.duplicated(["seed_id", "pseudonym_id", "timestamp"]).sum() == 0, "no duplicate (seed, pseudonym, timestamp)")
tot_bad = 0
for sid, g in c.groupby("seed_id"):
    src = pd.read_csv(os.path.join(jd, f"joined_seed{sid}.csv"))
    m = g.merge(src[list(REN.values())], on=["pseudonym_id", "timestamp"], how="left", suffixes=("", "_src"), indicator=True)
    miss = (m._merge != "both").sum(); bad = 0
    for col in REN.values():
        if col in ("pseudonym_id", "timestamp"): continue
        a, b = m[col], m[col + "_src"]
        if not pd.api.types.is_numeric_dtype(a): same = (a == b) | (a.isna() & b.isna())
        else: same = np.isclose(a.astype(float), b.astype(float), rtol=0, atol=0, equal_nan=True)
        bad += int((~same).sum())
    gl = (g.label == "Genuine").sum(); sy = (g.label == "Sybil").sum()
    check(miss == 0 and bad == 0 and gl == per // 2 and sy == per // 2, f"seed {sid}: {len(g)} rows ({gl} Genuine / {sy} Sybil), missing in source {miss}, differing values {bad}")
    tot_bad += miss + bad
# temporal contiguity: the CNN-LSTM needs W=7 consecutive seconds of history per pseudonym
q = c.sort_values(["seed_id", "pseudonym_id", "timestamp"]); kk = q.groupby(["seed_id", "pseudonym_id"]); dtt = kk.timestamp.diff()
pre = float((dtt == 1).mean()); full7 = float(((kk.cumcount() >= 6) & (kk.timestamp.diff(6) == 6)).mean())
check(pre >= 0.90, f"{pre:.1%} of rows have a predecessor at t-1 of the same pseudonym (need >= 90%)")
check(full7 >= 0.70, f"{full7:.1%} of rows have a full 7-second contiguous history (need >= 70%)")
check(len(c) == per * c.seed_id.nunique(), f"total rows {len(c)} = {per} x {c.seed_id.nunique()} seeds; Genuine {(c.label=='Genuine').sum()}, Sybil {(c.label=='Sybil').sum()}")
check(c.vdf_solve_time.isna().sum() > 0, f"empty T_a values preserved as empty ({int(c.vdf_solve_time.isna().sum())} rows), none filled")
txt = "\n".join(msgs) + f"\n\nOVERALL: {'ALL CHECKS PASSED' if ok else 'FAILURES PRESENT'}\n"
print(txt); open(os.path.join(od, "verify_selection_report.txt"), "w").write(txt); sys.exit(0 if ok else 1)
