# Phase 1: Deletion Report

**Date & Time:** 2026-10-31  
**Project:** VANET Sybil Detection (Dataset Generation Scope)

---

## 1. Backup Archive Verification

As mandated, a full backup archive was created **OUTSIDE** the workspace folder before any deletions took place.

- **Backup Path:** `C:\VANET\backup_vanet_workspace_20261031.zip`
- **Backup File Size:** `315.1 MB` (`330,412,215` bytes)
- **Integrity Test:** Verified via `zipfile.testzip()` (equivalent to `zip -T`).
  - Total archived entries: `1,894`
  - Corrupted files: `0` (Integrity PASS)

---

## 2. Directory Contents Audited Prior to Deletion

Before removing `final/` and `scratch/`, their complete directory listings were audited and logged:

### `final/` (29 files, 5 subdirectories)
- **Data & Models:** `final/data/vanet_dataset.csv` (24.6 MB), `train.csv`, `val.csv`, `test.csv`, `blacklist_table.csv`, `cnn_lstm_model.keras` (526 KB), `scaler.joblib`, `threshold.json`
- **Simulations:** 44 raw simulation CSV files in `final/data/raw_sims/` (`vanet_d50_s*.csv` through `vanet_d350_s*.csv`)
- **Pipelines:** `cleanup_project.py`, `evaluate_baselines.py`, `layer1_repair_and_ablation.py`, `make_all_results.py`, `run_all.bat`, `run_scalability_and_ablation.py`, `run_simulation_matrix.py`, `run_two_pass_blacklist.py`, `step0_dataset_check.py`, `train_and_eval_dqn.py`, `train_cnn_lstm.py`
- **Results & Tables:** `baseline_comparison_table.csv/.md`, `two_pass_enforcement_metrics.csv/.md`, `layer1_component_auc.csv`, `layer1_filtering_compute_savings.csv`, `per_test_seed_metrics.csv`

### `scratch/` (65 files)
- **Exploratory & Seed Scripts:** `analyze_low_density.py`, `analyze_net.py`, `check_rsu_roads.py`, `check_seeds.py`, `debug_run.py`, `detailed_beta_eval.py`, `diagnose_sim.py`, `export_blacklist_table.py`, `generate_route_pool.py`, `run_39_seeds.py`, `sweep_beta.py`, `verify_final_dataset.py`, etc.
- **Temporary Output Datasets:** `test_50veh_*.csv`, `test_d100_s0.csv` through `test_d350_express.csv`, `temp_eval_model.keras`, `pass2_output.csv`

---

## 3. Items Deleted

A total of **236 files** and **7 directories** belonging to the `DELETE` rows in Section 13 were deleted:

### Directories Removed:
1. `c:\vanet sybil detection\final`
2. `c:\vanet sybil detection\scratch`
3. `c:\vanet sybil detection\results` (all density folders `50_vehicles/` to `350_vehicles/`, graphs, videos, tables)
4. `c:\vanet sybil detection\revised_results`
5. `c:\vanet sybil detection\dryrun_data`
6. `c:\vanet sybil detection\raw_seeds`
7. `c:\vanet sybil detection\__pycache__`

### Files Removed from Workspace Root & Examples:
- **Downstream ML Code:** `train_cnn_lstm.py`, `train_dqn_routing.py`, `vanet_routing_env.py`, `cnn_lstm_model.keras`, `dqn_routing_model.keras`, `checkpoint_*.keras`, `scaler.joblib`
- **Old Synthetic/Heuristic Dataset Scripts:** `generate_scaling_data.py`, `run_two_pass_demo.py`, `run_parallel_seeds.py`, `run_seeds_*.py`, `run_scalability_pipeline.py`, `run_full_scalability_regeneration.py`, `compute_scalability_metrics.py`, `compute_trust_scores.py`, `merge_datasets.py`, `split_dataset.py`, `verify_and_fix_dataset.py`
- **Evaluations & Ablations:** `evaluate_density_models.py`, `evaluate_density_aware_thresholds.py`, `evaluate_levers.py`, `evaluate_paper_metrics.py`, `ablation_study.py`, `layer_ablation_study.py`, `generate_ablation_consolidated.py`, `run_ablation_sweep.py`, `generate_comparison_graphs.py`, `generate_real_graphs.py`, `regenerate_all_graphs.py`, `investigate_high_density_dip.py`, `vdf_coefficient_ablation.py`
- **Old Data & Blacklist Files:** `vanet_dataset.csv`, `test_dataset_*.csv`, `vanet_scalability_*.csv`, `blacklist_table.csv`, `trust_scores.csv`, `dqn_training_history*.csv`, `dqn_routing_eval*.csv`, `ca_registry*.csv`, `sybil_assignments*.csv`, all old CSV/MD/PNG artifacts in root and `examples/veins/`

---

## 4. Stubbed References in C++

To ensure clean isolation and allow the base simulation to build and run through Layer-1 Suspicion Scoring without downstream dependencies:
1. **`CertificateAuthority.cc`:**
   - Stubbed `CertificateAuthority::loadBlacklist(const std::string& csvPath)` to a safe no-op.
   - Removed the runtime `ENABLE_BLACKLIST` automatic file loading from the constructor.
   - Guaranteed `isBlacklisted()` always returns `false` since `blacklistMap` remains empty.

---

## 5. Build and Simulation Verification

- **Compilation:**
  Executed `make MODE=release -j8` in MSYS2 MINGW64 environment.
  Shared library `libveins.dll` successfully built with **Exit Code 0**.
- **Execution Test:**
  Launched Veins with OMNeT++ 6.0.2 in `Cmdenv` with TraCI connection to SUMO 1.20.0 via `sumo-launchd` daemon.
  Simulation executed 5 seconds of active vehicular traffic, CA registration, ECC session key establishment, and VDF exchange without errors.
  Process terminated normally with **Exit Code 0**.

---

*Phase 1 is complete. Ready to proceed with Phase 2.*

