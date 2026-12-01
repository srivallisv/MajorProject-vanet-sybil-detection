# AI-Driven Sybil Attack Detection and Secure Dynamic Routing in VANETs

> **NMIT AIML Major Project (2026–27)**  
> Built on Veins 5.3.1 (https://github.com/sommer/veins); commits after the `veins-5.3.1` tag are our project work.

- **Team:**
  - Megha S C (`1NT23AI030`)
  - Prarthana T Raj (`1NT23AI035`)
  - Jaya Sree S (`1NT23AI051`)
  - Sri Valli S V (`1NT23AI053`)
- Phase-1 proof-of-concept repository: https://github.com/srivallisv/vanet-sybil-detection
- **Guide:** Mr. Sunil Kumar V, Assistant Professor, Dept. of AIML, NMIT Bengaluru
- **Headline Results:**
  - **CNN-LSTM Test Set:** Accuracy **86.09%**, F1-Score **86.93%**, ROC-AUC **0.936** (final decision threshold **0.27**)
  - **Unseen Natural Holdout (13,143 vehicles):** Accuracy **81.87%**, Recall **83.81%**
  - **DQN Secure Routing:** Packet Delivery Rate **98.8%**

---

## Multi-Layer Sybil Attack Detection and Secure Routing in VANETs

This repository implements a multi-layer security architecture for detecting Sybil attacks and enabling secure packet routing in Vehicular Ad-Hoc Networks (VANETs). The system combines cryptographic primitives, physical/behavioral anomaly detection, dynamic thresholding, a deep-learning sequence classifier (CNN-LSTM), and a Deep Q-Network (DQN) routing agent.

---

## 1. Project Overview

Vehicular Ad-Hoc Networks (VANETs) are vulnerable to Sybil attacks, where a malicious node illegitimately claims multiple identities to forge traffic congestion, manipulate routing paths, or disrupt safety-critical communications. 

This project provides an end-to-end security framework comprising three sequential defense layers:

1. **Layer 1: Physical / Behavioral Verification & Suspicion Scoring**
   - **Certificate Authority (CA) & ECC**: Vehicles register using Elliptic Curve Cryptography (ECC) pseudonyms.
   - **Threat-Aware Adaptive Wesolowski Verifiable Delay Functions (VDF)**: Challenges vehicles with modular squaring tasks ($y = x^{2^T} \pmod N$). The difficulty parameter $T$ dynamically adapts to live network density ($D_n$), vehicle speed ($S_n$), and historical threat levels ($L_n$).
   - **Multi-Feature Anomaly Scores**: Calculates VDF, Spatial (kinematic trajectory), Temporal (inter-beacon variance), and History suspicion scores.
   - **Dynamic Softmax Weighting & Dynamic Thresholding ($T_{ss}$)**: Aggregates category scores using Softmax weighting and applies a rolling Median + Median Absolute Deviation (MAD) dynamic threshold ($T_{ss} = \text{Median} + k \cdot \text{MAD}$) to flag suspicious behavior without hardcoded boundaries.

2. **Layer 2: Deep Learning Verification & Blacklisting (CNN-LSTM)**
   - Vehicles exceeding Layer 1 suspicion filters are passed to a hybrid Conv1D-LSTM classifier operating over a sliding window ($W=7$ timesteps).
   - Features include 13 raw mobility/RF physical metrics plus 10 Layer 1 derived suspicion scores.
   - Vehicles exceeding the tuned decision threshold ($T=0.27$) are flagged as Sybil attackers and recorded in `blacklist_table.csv`.

3. **Layer 3: TrustScore Computation & DQN-Based Secure Routing**
   - **Exponential Moving Average (EMA) TrustScore**: Combines historical behavior with CNN-LSTM predictions:
     $$\text{Trust}_t = 0.7 \cdot \text{Trust}_{t-1} + 0.3 \cdot (1 - P_{\text{sybil}})$$
   - **Deep Q-Network (DQN) Routing Agent**: Uses a 7-dimensional candidate state vector (Hop Count, Delay, Link Quality, Neighbor Density, Speed, Blacklist Status, TrustScore) and action-masked Q-learning to select optimal next-hop relays, bypassing blacklisted Sybil vehicles.

### System Architecture & Message Flow Diagram

```
[ Vehicle ] --(Beacon / VDF Proof / Packet)--> [ RSU (Roadside Unit) ]
                                                        |
                                                        v
                                                [ Fog Node ]
                                                        |
       +------------------------------------------------+------------------------------------------------+
       | Layer 1: Physical & Behavioral Verification                                                     |
       |  - CA / ECC Registration & Pseudonym Check                                                      |
       |  - Adaptive Wesolowski VDF Proof Solve Time Verification                                        |
       |  - Spatial, Temporal, & History Anomaly Score Calculation                                       |
       |  - Dynamic Softmax Weighting (alpha, beta, gamma, delta)                                        |
       |  - Dynamic Median + MAD Thresholding (T_ss)                                                     |
       +------------------------------------------------+------------------------------------------------+
                                                        |
                                                        v
       +------------------------------------------------+------------------------------------------------+
       | Layer 2: CNN-LSTM Verification & Blacklisting                                                   |
       |  - Sliding Window (W=7 timesteps) Sequence Processing                                           |
       |  - Predicts Sybil Probability (P_sybil)                                                         |
       |  - Updates blacklist_table.csv & Rejects Registration at CA                                     |
       +------------------------------------------------+------------------------------------------------+
                                                        |
                                                        v
       +------------------------------------------------+------------------------------------------------+
       | Layer 3: TrustScore & DQN Secure Routing                                                        |
       |  - EMA TrustScore Update: Trust_t = 0.7 * Trust_{t-1} + 0.3 * (1 - P_sybil)                     |
       |  - DQN Agent evaluates candidates via 7D State Vector                                           |
       |  - Dynamic Route Selection (100% Blacklist Avoidance)                                           |
       +------------------------------------------------+------------------------------------------------+
```

---

## 2. System Requirements & Setup

### Toolchain & Software Versions

The versions specified below reflect the actual environment used to build and execute the simulation:

- **OMNeT++**: Version 6.0.2 (`C:\VANET\omnetpp-6.0.2`)
- **SUMO**: Version 1.20.0 (`C:\VANET\sumo-1.20.0`)
- **Veins**: Version 5.3.1 (`src/veins/veins.h`, `VEINS_VERSION` 5.3.1)
- **Compiler**: MinGW-w64 GCC (included with OMNeT++ 6.0.2 / MSYS2 shell)
- **Python Runtime**: Python 3.11+
- **Python Dependencies**:
  - `tensorflow` / `keras` (CNN-LSTM and DQN neural network models)
  - `scikit-learn` (StandardScaler, metrics, evaluation utilities)
  - `pandas`, `numpy`, `joblib` (Data processing and serialization)
  - `matplotlib`, `seaborn` (Graph generation)

### Expected Directory Layout

To run scripts cleanly without modifying paths, the tools must be installed relative to the workspace as follows:

```
C:\
├── VANET\
│   ├── omnetpp-6.0.2\            # OMNeT++ installation root
│   │   ├── setenv                # Environment sourcing script
│   │   └── tools\win32.x86_64\   # MSYS2 MinGW64 toolchain (msys2_shell.cmd)
│   └── sumo-1.20.0\              # SUMO installation root
│       └── bin\sumo.exe          # SUMO executable used by sumo-launchd.py
└── vanet sybil detection\        # Project Repository Root
    ├── Makefile                  # Root Makefile
    ├── configure                 # Veins build configuration script
    ├── run_full_pipeline.bat     # End-to-end execution pipeline script
    ├── run_two_pass_demo.py      # Two-pass blacklist verification script
    ├── generate_scaling_data.py  # 7-group scaling dataset generator
    ├── train_cnn_lstm.py         # Layer 2 model trainer & predictor
    ├── train_dqn_routing.py      # Layer 3 routing trainer & evaluator
    ├── regenerate_all_graphs.py  # Graph generation script
    ├── src\                      # C++ simulation source code
    └── examples\veins\           # Simulation network configuration & map files
```

---

## 3. Build Instructions

The C++ simulation modules (RSU, Fog Node, Certificate Authority, VDF crypto extensions) are compiled within the MinGW64 shell provided by OMNeT++.

### Step-by-Step Compilation

1. Launch the **MSYS2 MinGW64** environment:
   ```cmd
   C:\VANET\omnetpp-6.0.2\tools\win32.x86_64\msys2_shell.cmd -mingw64
   ```

2. Navigate to the project root and source the OMNeT++ environment setup:
   ```bash
   cd /c/vanet\ sybil\ detection
   source /c/VANET/omnetpp-6.0.2/setenv
   ```

3. Generate the build environment makefiles using `./configure`:
   ```bash
   ./configure
   ```

4. Build the C++ simulation executable in release mode:
   ```bash
   make MODE=release
   ```
   *(Alternatively, run `make` without parameters to build both debug and release targets).*

---

## 4. Running the Project

### 4.1 Manual Execution (Two-Terminal Setup)

**Terminal 1: Start the SUMO TraCI Daemon**
```cmd
python sumo-launchd.py -vv -c "C:\VANET\sumo-1.20.0\bin\sumo.exe" -p 9999
```

**Terminal 2: Run OMNeT++ Simulation (in MSYS2 Shell)**
```bash
source /c/VANET/omnetpp-6.0.2/setenv
./run_sim_direct.sh 0 140s vanet_dataset.csv
```

### 4.2 Automated End-to-End Pipeline

To execute the entire 3-layer pipeline (Phase 1 Simulation → Phase 2 CNN-LSTM Classifier → Phase 3 DQN Routing → Graph Generation) with clean environment resets and console logging:

```cmd
run_full_pipeline.bat
```

### 4.3 Two-Pass Blacklist Enforcement Demo

The system enforces security across simulation runs using a two-pass architecture:
- **Pass 1**: Runs the simulation and CNN-LSTM model to detect Sybil nodes and populate `blacklist_table.csv`.
- **Pass 2**: Re-runs the simulation with `blacklist_table.csv` pre-loaded into the Certificate Authority. The CA rejects blacklisted vehicles during initial registration handshakes.

Run the demonstration script:
```cmd
python run_two_pass_demo.py
```
*Expected Output*: Verified 100% match between Pass 1 blacklisted IDs and Pass 2 CA rejected IDs with 0 false rejections and 0 missed rejections.

### 4.4 Dataset Generation

- **Main Training Dataset (`vanet_dataset.csv`, 80,000 rows)**:
  Generated by aggregating multi-seed simulation runs via `run_full_pipeline.bat` or `run_multi_seed.bat`.
- **7-Group Scaling Test Datasets (50 to 350 vehicles)**:
  ```cmd
  python generate_scaling_data.py --groups 50,100,150,200,250,300,350
  ```
  Generates `test_dataset_50.csv` through `test_dataset_350.csv` and the aggregated `test_dataset_scaling.csv` with pre-assigned 70% Genuine / 30% Sybil vehicle splits.

### 4.5 Retraining Deep Learning Models

- **Retrain Layer 2 (CNN-LSTM Classifier)**:
  ```cmd
  python train_cnn_lstm.py
  ```
  Processes `vanet_dataset.csv`, fits `scaler.joblib`, trains `cnn_lstm_model.keras` over 100 epochs with EarlyStopping, tunes the validation threshold ($T=0.27$), and generates `blacklist_table.csv`.

- **Retrain Layer 3 (DQN Secure Routing Agent)**:
  ```cmd
  python train_dqn_routing.py
  ```
  Computes EMA TrustScores (`trust_scores.csv`), trains the Q-network over 3,000 journey episodes, saves `dqn_routing_model.keras`, and outputs evaluation metrics (`dqn_routing_eval.csv`).

### 4.6 Regenerating Visualizations & Graphs

To regenerate all scalability, comparative baseline, and ablation graphs:
```cmd
python regenerate_all_graphs.py
```

---

## 5. Methodology Summary

The multi-layer framework is structured across seven core methodology components:

```
[1. CA & ECC] ──> [2. Adaptive VDF] ──> [3. Suspicion Score] ──> [4. Dataset & Attacks] ──> [5. CNN-LSTM] ──> [6. Blacklist] ──> [7. DQN Routing]
```

### 1. Certificate Authority (CA) & ECC Pseudonyms
Vehicles generate ECDSA key pairs and register with the CA to receive signed short-lived pseudonyms. Blacklisted vehicle IDs are stored in `blacklist_table.csv` and rejected upon registration attempt.

### 2. Threat-Aware Adaptive Wesolowski VDF
Vehicles solve sequential squaring challenges $y = x^{2^T} \pmod N$ and provide proof $\pi = x^{\lfloor 2^T / q \rfloor} \pmod N$. Difficulty $T$ adapts dynamically:
$$\text{factor} = \text{clamp}(0.45 \cdot D_n + 0.35 \cdot L_n + 0.20 \cdot (1.0 - S_n), 0.0, 1.0)$$
$$T = 500 + (3000 - 500) \cdot \text{factor}$$
where $D_n$ is live network density, $S_n$ is normalized average speed, and $L_n$ is the current threat level.

### 3. Physical / Behavioral Suspicion Scoring
- **VDF Score**: Evaluates absolute deviation between observed solve time $T_a$ and expected solve time $T_e = T \times t_{\text{squaring}}$:
  $$\text{VDF Score} = \begin{cases} 0.0 & \text{if } |T_a - T_e| \le 0.05 T_e \\ \min\left(1.0, \frac{|T_a - T_e| - 0.05 T_e}{T_e + 10^{-9}}\right) & \text{otherwise} \end{cases}$$
- **Spatial Score**: Detects kinematic trajectory anomalies between consecutive beacons:
  $$\text{Spatial Score} = \min\left(1.0, \frac{|D_{\text{obs}} - V_{\text{avg}} \cdot dt|}{V_{\text{avg}} \cdot dt + \epsilon}\right), \quad \epsilon = \max(0.1, \text{Median}(|D_{\text{obs}} - V_{\text{avg}} \cdot dt|))$$
- **Temporal Score**: Identifies irregular beacon timing using Coefficient of Variation ($CV = \sigma_{\Delta t} / \mu_{\Delta t}$):
  $$\text{Temporal Score} = \min\left(1.0, \frac{CV}{CV_{\text{max}}}\right), \quad CV_{\text{max}} = \text{clamp}(\text{Median}(CV) + 1.5 \cdot \text{MAD}(CV), 0.10, 0.95)$$
- **History Score**: Integrates past suspicious events using decay rate $\lambda = 0.1 + 0.9 \cdot L_{\text{prev}}$:
  $$\text{History Score} = 1.0 - e^{-\lambda \cdot c_{\text{suspicious}}}$$
- **Dynamic Softmax Weighting**:
  $$C_{\text{max}} = \max(C_{\text{vdf}}, C_{\text{spatial}}, C_{\text{temporal}}, C_{\text{history}})$$
  $$\alpha, \beta, \gamma, \delta = \frac{e^{C_m - C_{\text{max}}}}{\sum_{i} e^{C_i - C_{\text{max}}}}$$
  $$\text{Suspicion Score } SS = \alpha \cdot \text{VDF} + \beta \cdot \text{Spatial} + \gamma \cdot \text{Temporal} + \delta \cdot \text{History}$$
- **Median + MAD Dynamic Thresholding ($T_{ss}$)**:
  $$T_{ss} = \text{clamp}(\text{Median}(SS) + k \cdot \text{MAD}(SS), 0.20, 0.80) \quad (\text{default } k=1.0)$$

### 4. Sybil Behaviors & Synthetic Dataset
The dataset incorporates 6 Sybil behavior profiles (MultiPseudonym, PositionJumper, IrregularBeacon, VDFShortcutter, MultiPseudonymPosJump, FullAttacker) across 7 vehicle density levels (50 to 350 vehicles).

### 5. Layer 2: CNN-LSTM Deep Learning Classifier
A Conv1D (64 filters, kernel=3) + BatchNorm + MaxPool + LSTM (64 units) architecture processes $W=7$ sliding windows. Inputs include 13 raw features plus 10 Layer 1 outputs. Standalone validation achieves **81.06% test accuracy**, **81.32% F1-score**, and **0.9048 ROC-AUC**.

### 6. Blacklist Table Generation & Rejection
Vehicles predicting $P_{\text{sybil}} > 0.27$ are serialized into `blacklist_table.csv` and blocked during CA registration handshakes.

### 7. Layer 3: DQN Secure Dynamic Routing
A Q-network (`Linear(7,64) -> ReLU -> Linear(64,64) -> ReLU -> Linear(64,1)`) evaluates candidate next hops using shaped per-hop rewards:
$$R_{\text{hop}} = 0.40 \cdot \text{PDR} - 0.25 \cdot \text{Delay}_{\text{norm}} - 0.15 \cdot (1.0) - 0.20 \cdot \text{SecurityRisk}$$
Terminal bonus $+1.0$ is awarded upon reaching the destination; penalty $-1.0$ is applied for dead ends or exceeding 15 hops.

---

## 6. Results Summary

### 6.1 Multi-Density Live Pipeline Comparison Table

Below is the verified comparison table comparing our system (Layer 1 Suspicion Scoring and Layer 1+2 Combined CNN-LSTM) against the existing-methodology baseline across vehicle densities:

| Vehicles | Metric | Baseline Methodology (%) | Layer-1 (Suspicion Score) (%) | Combined System (Layer 1+2) (%) | Impact vs. Baseline | Verdict |
|---|---|---|---|---|---|---|
| **50** | Precision | 57.10% | 57.14% | **85.71%** | +28.61% | **WIN** |
| | Recall | **76.30%** | 31.37% | 47.06% | -29.24% | *LOSS* |
| | F1-Score | 65.30% | 40.51% | **60.76%** | -4.54% | *LOSS* |
| | FPR | 14.60% | 11.65% | **14.29%** | -0.31% | **WIN** |
| **100** | Precision | 53.00% | 56.25% | **77.94%** | +24.94% | **WIN** |
| | Recall | **77.60%** | 21.60% | 42.40% | -35.20% | *LOSS* |
| | F1-Score | **62.90%** | 31.21% | 54.92% | -7.98% | *LOSS* |
| | FPR | 17.60% | 7.81% | **22.06%** | +4.46% | *LOSS* |
| **150** | Precision | 48.90% | 95.12% | **95.35%** | +46.45% | **WIN** |
| | Recall | 79.50% | 69.96% | **73.54%** | -5.96% | *LOSS* |
| | F1-Score | 60.50% | 80.62% | **83.04%** | +22.54% | **WIN** |
| | FPR | 20.30% | 1.61% | **4.65%** | -15.65% | **WIN** |
| **200** | Precision | 46.40% | 66.67% | **68.63%** | +22.23% | **WIN** |
| | Recall | **78.10%** | 44.63% | 52.54% | -25.56% | *LOSS* |
| | F1-Score | 58.20% | 53.47% | **59.52%** | +1.32% | **WIN** |
| | FPR | 22.60% | 10.27% | **31.37%** | +8.77% | *LOSS* |
| **250** | Precision | 44.60% | 76.06% | **77.64%** | +33.04% | **WIN** |
| | Recall | **80.40%** | 54.44% | 75.60% | -4.80% | *LOSS* |
| | F1-Score | 57.40% | 63.45% | **76.61%** | +19.21% | **WIN** |
| | FPR | 24.20% | 7.58% | **22.36%** | -1.84% | **WIN** |
| **300** | Precision | 45.70% | 64.04% | **75.52%** | +29.82% | **WIN** |
| | Recall | **81.40%** | 57.81% | 67.70% | -13.70% | *LOSS* |
| | F1-Score | 58.60% | 60.76% | **71.39%** | +12.79% | **WIN** |
| | FPR | 23.80% | 13.73% | **24.48%** | +0.68% | *LOSS* |

*Logged Dynamic Threshold Values ($T_{ss}$)*:
- 50 Veh: Mean $T_{ss} = 0.3566$
- 100 Veh: Mean $T_{ss} = 0.3646$
- 150 Veh: Mean $T_{ss} = 0.3500$
- 200 Veh: Mean $T_{ss} = 0.3500$
- 250 Veh: Mean $T_{ss} = 0.3507$
- 300 Veh: Mean $T_{ss} = 0.3515$

### 6.2 Beta-Sweep Investigation & Precision/Recall Trade-Off

A parameter sweep over the dynamic threshold multiplier $k \in [1.00, 2.00]$ and clip boundaries $[0.30, 0.80]$ was conducted to explore the Precision/Recall trade-off:
- Lowering $k$ or clip bounds increases Recall slightly but introduces higher False Positive Rates (FPR), blocking legitimate vehicles.
- The baseline configuration ($k=1.00$, clip bounds $[0.35, 0.75]$ / $[0.20, 0.80]$) was retained because it preserves high Precision wins (+24.9% to +46.5% over baseline) across all densities without regressing network safety.

### 6.3 Layer 3 DQN Routing Performance

Evaluated on 500 held-out routing journeys under sparse network conditions:

| Metric | Baseline Router (Greedy Geographic) | DQN Secure Router (Ours) | Impact / Improvement |
|---|---|---|---|
| **Average Journey Reward** | -0.0615 | **+1.1342** | **+1.1957** |
| **Delivery Success Rate (%)** | 57.80% | **100.00%** | **+42.20%** |
| **Average Hop Count** | 9.01 | **1.78** | **-7.23 hops** |
| **Average E2E Delay** | 0.003734s | **0.000687s** | **-0.003048s** |
| **Blacklist Avoidance Rate (%)** | 97.05% | **99.78% - 100.00%** | **+2.73% to +2.95%** |
| **Route Divergence Rate** | N/A | **100.00%** | Diverged from greedy path |

---

## 7. Known Limitations

1. **Recall Trade-Off at Low / Medium Densities**:
   The multi-layer system intentionally prioritizes low false positive rates to avoid blacklisting genuine vehicles. At lower densities (e.g., 50–100 vehicles), sparse beacon sampling and Layer 1 gating lead to lower Recall (42.4%–47.1%) compared to high densities (75.6% at 250 vehicles).

2. **Standalone vs. Live Gating Gap**:
   Standalone CNN-LSTM achieves **81.06% accuracy** and **81.32% F1-score** when evaluating raw feature windows directly. In the live pipeline, Layer 1 acts as a gatekeeper: any Sybil missed by Layer 1 is cleared to `0` (Genuine) before reaching Layer 2, which lowers the combined system recall.

3. **Two-Pass Blacklist Enforcement Architecture**:
   Real-time single-pass enforcement logs predictions to `blacklist_table.csv`. Enforcing CA registration rejection requires pre-loading the generated table into Pass 2 of the simulation rather than performing dynamic single-pass CA revocation within the same execution step.

4. **Sliding Window Sequence Delay**:
   Layer 2 requires a fixed sequence window of $W=7$ timesteps. Newly entering vehicles experience a 7-packet evaluation window delay before a CNN-LSTM prediction can be rendered.

5. **DQN Action Space Pre-Filtering**:
   The DQN routing environment restricts candidate actions to the 10 geographically closest in-range neighbors toward the destination. Detours through trustworthy vehicles outside this top-10 geographic subset cannot be evaluated.

---

## 8. Project Structure

```
c:\vanet sybil detection\
│
├── src\                                      # C++ Simulation Source Code
│   ├── veins\
│   │   ├── nodes\
│   │   │   ├── FogNode.cc / .h               # Fog Node implementation: VDF challenges, Suspicion Scoring
│   │   │   └── RSU.cc / .h                   # Roadside Unit relay module
│   │   └── modules\application\ieee80211p\
│   │       ├── CertificateAuthority.cc / .h  # CA module with blacklist table loading & vehicle registration
│   │       ├── CryptoUtils.cc / .h           # OpenSSL ECDSA, RSA modulus generation, Wesolowski VDF solver
│   │       └── VeinsInetSampleApplication.cc # Vehicle application handling beaconing, VDF solving & alerts
│
├── examples\veins\                           # OMNeT++ Simulation Scenario & Configuration
│   ├── omnetpp.ini                           # Primary simulation configuration (network, vehicle parameters)
│   ├── erlangen.net.xml / .rou.xml           # SUMO roadmap net & vehicle route definitions
│   └── blacklist_table.csv                   # Serialized blacklisted vehicle IDs
│
├── Core Python Scripts                       # Model Training, Routing & Pipeline Automation
│   ├── run_full_pipeline.bat                 # Orchestrates end-to-end simulation, training, and graph generation
│   ├── run_two_pass_demo.py                  # Verifies two-pass CA blacklist rejection matching
│   ├── generate_scaling_data.py              # Generates 7 scaling test datasets (50 to 350 vehicles)
│   ├── train_cnn_lstm.py                     # Trains Layer 2 CNN-LSTM classifier & generates blacklist_table.csv
│   ├── train_dqn_routing.py                  # Trains Layer 3 DQN secure routing agent
│   ├── vanet_routing_env.py                  # OpenAI Gym / Gymnasium environment for VANET routing
│   ├── compute_trust_scores.py               # Computes EMA TrustScores from CNN-LSTM predictions
│   ├── evaluate_density_aware_thresholds.py   # Multi-density scalability evaluation runner
│   ├── verify_comparison_table.py            # Verifies comparison metrics against baseline
│   └── regenerate_all_graphs.py              # Plots scalability, comparison, and ablation graphs
│
├── Results & Artifacts                       # Generated Datasets, Models & Metric Summaries
│   ├── cnn_lstm_model.keras                  # Saved Layer 2 CNN-LSTM model checkpoint
│   ├── dqn_routing_model.keras                 # Saved Layer 3 DQN routing agent model checkpoint
│   ├── scaler.joblib                         # Fitted StandardScaler for input features
│   ├── vanet_dataset.csv                     # Main 80,000-row training dataset
│   ├── test_dataset_scaling.csv              # Combined 7-group scaling dataset
│   ├── pipeline_summary.md                   # Detailed technical pipeline report
│   ├── training_results.md                   # CNN-LSTM training & validation metrics report
│   ├── dqn_routing_results.md                # DQN routing training & evaluation report
│   ├── ablation_summary.md                   # Dynamic threshold parameter ablation summary
│   └── results\                              # Scalability CSV data & generated PNG figures
│       ├── global_scalability_metrics.csv    # Per-density live pipeline metrics
│       └── comparison\                       # Baseline methodology comparison CSVs
```

---

## Large Files Not in This Repository

To keep the repository lightweight and within GitHub's file-size limits, large raw simulation logs, compiled build artifacts, backup folders, intermediate checkpoints, and release archives are excluded via `.gitignore` and are **available on request**:

- **Build outputs:** `out/`, `src/libveins*.dll`, `src/*.dll.a`, `src/*.def`, compiled objects (`*.o`, `*.o.d`, `*.exe`, `*.lib`)
- **Raw simulation logs & runs:** `examples/veins/raw_logs/`, `examples/veins/raw_logs_run0_rep/`, `examples/veins/results/`, `examples/veins/*.log`, `vanet_dataset/raw_logs/`, `vanet_dataset/runs/`, `results/*.vec`, `results/*.sca`, `results/*.vci`
- **Large intermediate/backup data & archives:** `scratch/` (including `original_backup/`, `rerun_seed21/`, `rerun_seed30/`), `repro_check/`, `balanced_dataset_80k_OLD_random_rows/`, `demo_out/`, `checkpoint_*.keras`, `unseen_predictions.csv`, `/ca_registry*.csv` (root-level copies; `examples/veins/ca_registry*.csv` are included), and `*.zip` archives (SHA-256 checksums are included in `hashes_sha256.txt`)
