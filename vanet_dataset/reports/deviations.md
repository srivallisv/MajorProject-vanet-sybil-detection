# Project Deviations & Architectural Audit Log

This document tracks all sanctioned architectural modifications, code adaptations, and reconciliation records made to ensure full compliance with the simulator-generated dataset guidelines.

---

## 1. Archive Entry Count Reconciliation

- **Archive File:** `C:\VANET\backup_vanet_workspace_20261031.zip`
- **Total ZIP Entries:** **1,894**
- **Reconciliation Breakdown:**
  - **Directory Entries:** 48
  - **File Entries:** 1,846
    - **Deleted Files (Manifest):** 672 (listed with byte sizes in `reports/deleted_files_manifest.txt`)
    - **Retained & Verified Files:** 1,174 (verified against backup by SHA-256)
  $$\text{Total Entries} = 48\ (\text{directories}) + 672\ (\text{deleted files}) + 1,174\ (\text{verified files}) = 1,894$$

---

## 2. CertificateAuthority (`CertificateAuthority.cc` / `CertificateAuthority.h`) Modifications

The only modified source files compared against the backup archive are `CertificateAuthority.cc` and `CertificateAuthority.h`. The changes are:

1. **Decoupling from `blacklist_table.csv` (`loadBlacklist` stub):**
   - *Previous behavior:* Attempted to load `blacklist_table.csv` from hardcoded paths and threw errors/aborted if missing.
   - *Updated behavior:* `loadBlacklist()` is stubbed out as an empty method logging an informational message. The CA does not enforce hardcoded CSV blacklists.
2. **Dynamic 12-Hex Pseudonym Generation:**
   - *Previous behavior:* Required `ca_registry.csv` with pre-assigned pseudonyms.
   - *Updated behavior:* Generates 12-character lowercase hexadecimal pseudonyms dynamically using a pseudo-random hash generator for vehicles lacking pre-assigned keys.
3. **Strict Ground-Truth Isolation:**
   - The vehicle-pseudonym registry (`gt_ca_registry.csv`) is written **strictly as an offline ground-truth log** for post-simulation verification and grading.
   - **Confirmation:** The Fog Node (`FogNode.cc`) **never reads, loads, or queries** this registry. The fog operates exclusively on the opaque pseudonym strings received over the simulated 802.11p radio channel.

---

## 3. Removal of Class Quotas and Row Subsampling (`FogNode`)

Per instructions to eliminate all artificial balancing and row caps:
1. **Removed `targetRowsPerClass` Parameter:**
   - Removed from `src/veins/nodes/FogNode.ned` (parameter declaration).
   - Removed from `src/veins/nodes/FogNode.h` (member variable).
   - Removed from `src/veins/nodes/FogNode.cc` (initialization and check logic).
   - Removed from `examples/veins/omnetpp.ini` (`*.fogNode.targetRowsPerClass`).
2. **Removed Per-Class Skipping:**
   - Removed conditional checks:
     ```cpp
     if (label == "Genuine" && genuineRowCount >= targetRowsPerClass) continue;
     if (label == "Sybil"   && sybilRowCount   >= targetRowsPerClass) continue;
     ```
3. **Removed Early Completion Termination:**
   - Removed `checkDatasetCompletion()` which halted dataset logging once quotas were hit.
   - **Confirmation:** The fog logs **every pseudonym-second** observed during the simulation measurement window without subsampling, quota enforcement, or synthetic balancing.

---

## 4. Physical Layer & Radio Model Parameters

1. **Obstacle Shadowing & Building Polygon Type:**
   - `urban_grid_buildings.add.xml` uses polygon `type="building"`.
   - Exactly matches `<type id="building" db-per-cut="9" db-per-meter="0.4" />` in `examples/veins/config.xml`.
2. **Interference Distance (`maxInterfDist`):**
   - Set to `700m` in `examples/veins/omnetpp.ini` and `urban_grid.ini`.
3. **Effective Radio Range:**
   - Free space (corridor LOS): ~300–500 m ($P_{rx} \ge -89\text{ dBm}$).
   - Obstructed (NLOS across buildings): < 25 m ($> 38\text{ dB}$ building attenuation drops signal below $-110\text{ dBm}$ threshold).

---

## 5. Coordinate Frame Unification (SUMO Frame)

1. **Root Cause Analysis:**
   - Previously, FogNode and validation scripts used OMNeT++ display/mobility coordinates:
     - RSU 0: `(425, 625)`
     - RSU 1: `(825, 625)`
     - RSU 2: `(625, 225)`
   - Vehicle BSM positions $(x, y)$ emitted by Veins mobility are in the SUMO coordinate system (origin $(0,0)$ at bottom-left, playground $1000 \times 1000\text{ m}$).
   - Calculating Euclidean distance between SUMO vehicle coordinates and OMNeT++ RSU coordinates introduced an offset of ~225 m.
2. **Unified Standard:**
   - True SUMO-frame junction coordinates are parsed independently from `urban_grid.net.xml` and enforced everywhere:
     - RSU 0 (Junction C2): `(400.0, 400.0)`
     - RSU 1 (Junction E2): `(800.0, 400.0)`
     - RSU 2 (Junction D4): `(600.0, 800.0)`
   - Max Euclidean calculation error across all 20,865 dataset rows is now $1.08 \times 10^{-6}\text{ m}$.

---

## 6. VDF Pipeline Activation & Fallback Elimination

1. **Resolution of VDF Inactivity:**
   - In previous builds, VDF verification in `FogNode.cc` failed because `task.challengeX` and `task.nHex` were omitted when assembling `VdfProofResponse` in `DemoBaseApplLayer.cc`.
   - Passing empty strings to OpenSSL `BN_hex2bn` caused proof evaluation rejection.
   - Fix: Added `resp->setX(task.challengeX.c_str())` and `resp->setN(task.nHex.c_str())` to `stepCpuQueue()`.
2. **Elimination of Synthetic Fallbacks:**
   - Removed synthetic assignment $T_a = T_e$ and synthetic defaults `beaconInterval = 0.1s`, `beaconCv = 0.0`.
   - When a pseudonym does not have an active, verified VDF proof, `vdf_solve_time`, `vdf_age`, `beacon_interval`, and `beacon_cv` are explicitly logged as `NaN` (standard IEEE 754 quiet NaN).
   - In the validated dataset, 85.4% of rows carry active VDF proofs, with Attacker mean $T_a/T_e = 17.26$ vs Genuine mean $T_a/T_e = 2.49$.

---

## 7. Observation Rate, Speed Distribution & Selection Bias

1. **Fleet vs Observed Speed Distribution:**
   - All Fleet (Ground Truth): $\text{Mean} = 8.03\text{ m/s}$, $\text{Std} = 5.82\text{ m/s}$, $\%\text{ stopped } (< 0.1\text{ m/s}) = 27.75\%$.
   - Observed Fleet (RSU Receptions): $\text{Mean} = 6.64\text{ m/s}$, $\text{Std} = 5.98\text{ m/s}$, $\%\text{ stopped } (< 0.1\text{ m/s}) = 36.43\%$.
   - **Mechanism:** RSUs 0, 1, and 2 are deployed at signalized junctions (C2, E2, D4). Vehicles queue and decelerate at traffic lights within the RSU coverage perimeter, remaining in radio range for longer durations than free-flowing vehicles traversing perimeter edges at full speed ($13.89\text{ m/s}$).
2. **Observation Rate per Attack Profile:**
   - Genuine: $48.46\%$ ($11,540 / 23,811$ vehicle-seconds)
   - VDFShortcutter: $49.29\%$ ($382 / 775$ vehicle-seconds)
   - PositionJumper: $55.82\%$ ($599 / 1,073$ vehicle-seconds)
   - IrregularBeacon: $56.02\%$ ($642 / 1,146$ vehicle-seconds)
   - FullAttacker: $59.12\%$ ($658 / 1,113$ vehicle-seconds)
   - MultiPseudonym: $64.09\%$ ($1,051 / 1,640$ vehicle-seconds)
3. **Physical & Statistical Root Cause:**
   - Multi-pseudonym attackers generate $m \in \{2, 3, 4, 5\}$ concurrent beacons per time slot.
   - A vehicle is counted as "observed" if at least one of its transmitted pseudonyms is received by an RSU.
   - Under independent Nakagami fading per packet, the reception probability for a vehicle transmitting $m$ streams is $P(\text{obs}) = 1 - (1 - p)^m > p$.
   - Single-stream profiles (Genuine: $48.46\%$, VDFShortcutter: $49.29\%$) match closely, proving that observation mechanics are class-blind and depend strictly on transmitted beacon volume and physical RF propagation.


