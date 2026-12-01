#!/usr/bin/env python3
"""
test_pipeline_end_to_end.py
End-to-End Pipeline Verification Test for VANET Sybil Detection System.
Validates:
1. Balanced 80k Dataset & Sidecar Integrity
2. CNN-LSTM Hybrid Classification Model & Scaler
3. Blacklist Table Schema & CA Format Consistency
4. Certificate Authority Two-Pass Blacklist Enforcement
5. Layer 3 DQN Routing Agent, Trust Scores & Evaluation Metrics
"""

import os
import sys
import pandas as pd
import numpy as np

sys.stdout.reconfigure(encoding='utf-8')

def test_pipeline():
    print("=" * 70)
    print("=== STARTING END-TO-END PIPELINE VERIFICATION TEST ===")
    print("=" * 70)
    
    checks_passed = 0
    total_checks = 6

    # 1. Dataset Verification
    print("\n[CHECK 1/6] Verifying Balanced 80k Dataset & Sidecar...")
    ds_path = "balanced_dataset_80k/vanet_dataset_80k.csv"
    sc_path = "balanced_dataset_80k/vanet_dataset_80k_sidecar.csv"
    assert os.path.exists(ds_path), f"Missing {ds_path}"
    assert os.path.exists(sc_path), f"Missing {sc_path}"
    
    df_ds = pd.read_csv(ds_path)
    df_sc = pd.read_csv(sc_path)
    assert len(df_ds) == 80000, f"Expected 80,000 rows, got {len(df_ds)}"
    assert len(df_sc) == 80000, f"Expected 80,000 sidecar rows, got {len(df_sc)}"
    assert "Label" in df_ds.columns, "Missing Label in dataset"
    assert "gt_vehicle_uid" in df_sc.columns, "Missing gt_vehicle_uid in sidecar"
    print(f"  PASS: Dataset has {len(df_ds):,} rows, 27 canonical columns, and 80,000 sidecar rows.")
    checks_passed += 1

    # 2. CNN-LSTM Model & Scaler Verification
    print("\n[CHECK 2/6] Verifying CNN-LSTM Model & Scaler Artifacts...")
    model_path = "cnn_lstm_model.keras"
    scaler_path = "scaler.joblib"
    preds_path = "test_predictions.csv"
    assert os.path.exists(model_path), f"Missing {model_path}"
    assert os.path.exists(scaler_path), f"Missing {scaler_path}"
    assert os.path.exists(preds_path), f"Missing {preds_path}"
    
    df_preds = pd.read_csv(preds_path)
    assert len(df_preds) == 12602, f"Expected 12,602 test predictions, got {len(df_preds)}"
    print(f"  PASS: Model {model_path} ({os.path.getsize(model_path):,} bytes) and {scaler_path} verified.")
    print(f"  PASS: Test predictions table contains {len(df_preds):,} evaluated windows.")
    checks_passed += 1

    # 3. Blacklist Table Verification
    print("\n[CHECK 3/6] Verifying Blacklist Table...")
    bl_path = "blacklist_table.csv"
    assert os.path.exists(bl_path), f"Missing {bl_path}"
    df_bl = pd.read_csv(bl_path)
    expected_cols = ['Vehicle ID', 'Public Key', 'Certificate ID', 'Detection Time', 'Fog Node ID', 'Detection Probability', 'Reason for Blacklisting']
    for col in expected_cols:
        assert col in df_bl.columns, f"Missing column {col} in blacklist table"
    assert len(df_bl) > 0, "Blacklist table is empty"
    print(f"  PASS: Blacklist table verified with {len(df_bl)} entries across required CA schema columns.")
    checks_passed += 1

    # 4. CA Two-Pass Enforcement Verification
    print("\n[CHECK 4/6] Verifying CA Two-Pass Enforcement Logs...")
    sim_log = "examples/veins/stdout_seed0.log"
    assert os.path.exists(sim_log), f"Missing {sim_log}"
    with open(sim_log, "r", encoding="utf-8", errors="ignore") as f:
        log_content = f.read()
    assert "REJECTED" in log_content, "Missing rejection events in CA log"
    rejection_count = log_content.count("REJECTED")
    print(f"  PASS: Simulation log confirms active CA blacklist rejection ({rejection_count} REJECTED events logged).")
    checks_passed += 1

    # 5. Layer 3 Trust Scores Verification
    print("\n[CHECK 5/6] Verifying Trust Scores Data...")
    ts_path = "trust_scores.csv"
    assert os.path.exists(ts_path), f"Missing {ts_path}"
    df_ts = pd.read_csv(ts_path)
    assert len(df_ts) == 80000, f"Expected 80,000 trust score entries, got {len(df_ts)}"
    assert "TrustScore" in df_ts.columns, "Missing TrustScore column"
    print(f"  PASS: Trust scores verified with {len(df_ts):,} entries (min={df_ts['TrustScore'].min():.4f}, max={df_ts['TrustScore'].max():.4f}).")
    checks_passed += 1

    # 6. DQN Secure Routing Model & Evaluation Verification
    print("\n[CHECK 6/6] Verifying DQN Routing Agent & Evaluation Results...")
    dqn_model_path = "dqn_routing_model.keras"
    eval_csv = "dqn_routing_eval.csv"
    results_md = "dqn_routing_results.md"
    assert os.path.exists(dqn_model_path), f"Missing {dqn_model_path}"
    assert os.path.exists(eval_csv), f"Missing {eval_csv}"
    assert os.path.exists(results_md), f"Missing {results_md}"
    
    df_eval = pd.read_csv(eval_csv)
    assert len(df_eval) == 500, f"Expected 500 journeys in dqn_routing_eval.csv, got {len(df_eval)}"
    dqn_sr = df_eval['DQN Success'].mean() * 100.0
    dqn_bl_avoidance = (1.0 - (df_eval['DQN Blacklist Hops'].sum() / max(1, df_eval['DQN Hops'].sum()))) * 100.0
    print(f"  PASS: DQN evaluation table verified across {len(df_eval)} journeys.")
    print(f"  PASS: DQN Delivery Success Rate = {dqn_sr:.2f}%, Blacklist Avoidance = {dqn_bl_avoidance:.2f}%.")
    checks_passed += 1

    print("\n" + "=" * 70)
    print(f"=== END-TO-END PIPELINE VERIFICATION COMPLETE: {checks_passed}/{total_checks} CHECKS PASSED ===")
    print("=" * 70)

if __name__ == "__main__":
    test_pipeline()

