# Demonstration Commands: Seed 10 ($N=100$)

This document provides verified commands and execution instructions for running Seed 10 ($N=100$) in an isolated environment on this machine.

> **Safety Assurance:**  
> All demo simulation outputs are directed to the isolated folder `demo_out\` using **Run ID `9010`**. No files listed in `FINAL_FREEZE.zip` are altered or overwritten.

---

## 1. Verified Scenario and Topology Specifications

The following scenario parameters are verified directly against the simulation source files ([`examples/veins/RSUExampleScenario.ned`](file:///c:/vanet%20sybil%20detection/examples/veins/RSUExampleScenario.ned) and [`examples/veins/urban_grid.ini`](file:///c:/vanet%20sybil%20detection/examples/veins/urban_grid.ini)):

- **Simulation Grid:** $1000\text{ m} \times 1000\text{ m}$ Manhattan grid with 5 horizontal and 5 vertical arterial roadways.
- **Buildings:** 25 obstacle blocks ($160\text{ m} \times 160\text{ m}$ each) causing shadowing and multipath fading.
- **RSU Infrastructure:** Exactly **3 RSUs** exist (defined as `rsu[3]: RSU;` in `RSUExampleScenario.ned`). Their verified coordinates in `urban_grid.ini` are:
  - `rsu[0]`: $(x = 425\text{ m}, y = 625\text{ m})$
  - `rsu[1]`: $(x = 825\text{ m}, y = 625\text{ m})$
  - `rsu[2]`: $(x = 625\text{ m}, y = 225\text{ m})$  
  *(These coordinates match the Distance-to-RSU values recorded across all dataset logs).*
- **Fog Node:** Located at $(x = 450\text{ m}, y = 50\text{ m})$.
- **Seed 10 Parameters** (from `vanet_dataset/config/seed_registry.csv`):
  - Density: $N = 100$ concurrent vehicles
  - Attack profile: `pseudonym_heavy` (50% multi-pseudonym, 10% trajectory jump, 10% frequency irregularity, 10% VDF delay, 20% full spoof)
  - Attacker intensity: `strong` ($\text{Beta}(3.0, 2.0)$)
  - Attacker fraction: $0.15$ (15% malicious nodes)
  - Maximum pseudonyms per attacker: $M_{\max} = 4$

---

## 2. Terminal 1: Start `sumo-launchd`

Open **Terminal 1** (PowerShell or Git Bash).

### Note on SUMO-GUI vs Headless SUMO:
- In the research campaign across all 32 seeds, simulations ran reliably in headless mode using `C:\VANET\sumo-1.20.0\bin\sumo.exe`.
- When invoking `sumo-gui.exe`, SUMO starts in paused mode by default. If `veins_launchd` does not pass the `--start` flag, SUMO waits for manual GUI interaction while OMNeT++ waits synchronously on the TraCI socket, resulting in OMNeT++ hanging at $t=0.0\text{ s}$ ("Next: connect") with "Not Responding".
- To run SUMO-GUI without the handshake stall, `--start` must be passed so SUMO begins processing steps immediately upon TraCI connection.

### Command (PowerShell):
```powershell
cd "C:\vanet sybil detection"

# Clear any previous process listening on port 9999
$old = Get-Process -Id (Get-NetTCPConnection -LocalPort 9999 -ErrorAction SilentlyContinue).OwningProcess -ErrorAction SilentlyContinue
if ($old) { Stop-Process -Id $old.Id -Force }

# Launch sumo-launchd proxying to SUMO-GUI with auto-start enabled
python bin/veins_launchd -vv -s -c "C:\VANET\sumo-1.20.0\bin\sumo-gui.exe --start {}"
```

*(For headless mode as used in dataset generation, replace the command with: `python bin/veins_launchd -vv -c C:\VANET\sumo-1.20.0\bin\sumo.exe`)*

---

## 3. Terminal 2: Configure Environment and Launch OMNeT++

Open **Terminal 2** (PowerShell or Git Bash).

### Step 3.1: Export Environment Variables for Seed 10
```powershell
$env:MSYSTEM = "MINGW64"
$env:RUN_ID = "9010"
$env:DENSITY = "100"
$env:SYBIL_SEED = "10"
$env:SYBIL_DENSITY = "100"
$env:ATTACKER_FRACTION = "0.15"
$env:M_MAX = "4"
$env:W_MULTI = "50.0"
$env:W_JUMP = "10.0"
$env:W_IRREG = "10.0"
$env:W_VDF = "10.0"
$env:W_FULL = "20.0"
$env:BETA_A = "3.0"
$env:BETA_B = "2.0"
```

### Step 3.2: Execute OMNeT++ Simulation into Isolated `demo_out\` Directory
```powershell
cd "C:\vanet sybil detection"
New-Item -ItemType Directory -Force -Path "demo_out\raw_logs"

& "C:\VANET\omnetpp-6.0.2\tools\win32.x86_64\usr\bin\bash.exe" -l -c 'export MSYSTEM=MINGW64 && . /etc/profile && cd /c/VANET/omnetpp-6.0.2 && . ./setenv -q && cd /c/vanet\ sybil\ detection/demo_out && export RUN_ID=9010 && export DENSITY=100 && export SYBIL_SEED=10 && export SYBIL_DENSITY=100 && export ATTACKER_FRACTION=0.15 && export M_MAX=4 && export W_MULTI=50.0 && export W_JUMP=10.0 && export W_IRREG=10.0 && export W_VDF=10.0 && export W_FULL=20.0 && export BETA_A=3.0 && export BETA_B=2.0 && opp_run_release -m -n ../examples/veins:../src/veins --image-path=../images -l ../src/veins -u Cmdenv -c Seed_10 -r 0 --seed-set=10 --sim-time-limit=420s -f ../examples/veins/urban_grid.ini'
```

*(Note: To launch the OMNeT++ Qt visual interface instead of Cmdenv, replace `-u Cmdenv` with `-u Qtenv`)*

---

## 4. Verification of Output Artifacts

Upon simulation completion, all generated logs are placed inside `demo_out\raw_logs\`:
- `fog_run_9010.csv`: Fog layer beacon processing log, suspicion scores, and Layer-1 classifications.
- `gt_run_9010.csv`: Ground truth vehicle states, trajectories, and true Sybil / Genuine identities.
- `rsu_receptions_run_9010.csv`: Multi-RSU reception events across the 3 physical RSUs.
- `ca_registry.csv`: Identity registry mapping pseudonyms to vehicles for run 9010.

No frozen dataset files or models in the root repository or `balanced_dataset_80k/` are modified.
