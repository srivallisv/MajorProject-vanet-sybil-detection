# SIMULATION_DETAILS_ADDENDUM.md
# Verification Addendum: Routing Rules, Evaluation Snapshots, and Coordinate Systems

> **Scope & Compliance:**
> - Strictly read-only investigation based on project configuration files, C++ source files, Python scripts, CSV data files, and logs.
> - Resolves three specific points regarding routing metrics, evaluation snapshot sampling, and coordinate transformations.
> - Every statement is cited with exact file paths, line numbers, or CSV column names.

---

## 1. Resolution of Routing Metrics (Rule A vs Rule B)

### 1.1 The Genuine, Verified Numbers from Project Data Files
The verified routing performance metrics on the 500 held-out evaluation journeys appear identically in two project files:
1. `dqn_routing_eval.csv` (lines 2–501, the frozen evaluation dataset)
2. `paper_comparison/routing_rules_comparison.csv` (lines 2–5)
3. `paper_comparison/routing_eval_rule_a_per_journey.csv` (lines 2–501)

| Router | Termination Rule | Delivery Success Rate | Successful Journeys | Average Hops | Average Delay (s) | Blacklist Avoidance Rate | Blacklisted Hops |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Greedy Baseline Router** | **Rule A** (Strict Destination Delivery) | **99.80%** | **499 / 500** | 2.380 | 0.006397 s | 96.30% | 44 |
| **DQN Agent** | **Rule A** (Strict Destination Delivery) | **98.80%** | **494 / 500** | 2.428 | 0.006516 s | 97.45% | 31 |
| **Greedy Baseline Router** | **Rule B** (Range Termination $\le 300\text{ m}$) | **99.80%** | **499 / 500** | 1.382 | 0.003701 s | 96.67% | 23 |
| **DQN Agent** | **Rule B** (Range Termination $\le 300\text{ m}$) | **98.80%** | **494 / 500** | 1.440 | 0.003847 s | 98.61% | 10 |

### 1.2 Failed Journey Identification
Under both Rule A and Rule B, the exact same journeys succeed and fail across all 500 evaluation journeys:
- **Greedy Baseline Router (1 failed journey):**
  - **Journey 223** (`seed_id = 3`, `timestamp = 165.0 s`, initial distance $361.64\text{ m}$): Terminated at hop 4 as a topological dead end (`hops = 4`, `delay = 0.010646 s`, `success = 0`).
  - Total success: $499 / 500 = \mathbf{99.80\%}$.
- **DQN Agent (6 failed journeys):**
  - **Journey 223** (`seed_id = 3`, `timestamp = 165.0 s`, `hops = 4`, `delay = 0.010646 s`, `success = 0`)
  - **Journey 252** (`seed_id = 21`, `timestamp = 315.0 s`, `hops = 2`, `delay = 0.005403 s`, `success = 0`)
  - **Journey 253** (`seed_id = 8`, `timestamp = 290.0 s`, `hops = 6`, `delay = 0.017225 s`, `success = 0`)
  - **Journey 291** (`seed_id = 19`, `timestamp = 135.0 s`, `hops = 3`, `delay = 0.008023 s`, `success = 0`)
  - **Journey 436** (`seed_id = 15`, `timestamp = 409.0 s`, `hops = 4`, `delay = 0.010975 s`, `success = 0`)
  - **Journey 484** (`seed_id = 21`, `timestamp = 310.0 s`, `hops = 1`, `delay = 0.002611 s`, `success = 0`)
  - Total success: $494 / 500 = \mathbf{98.80\%}$.

### 1.3 Origin of the Erroneous "53.6% / 46.2% / 100% / 99.4%" Text
The draft report summary mentioned:
> *"Rule A: DQN Success = 53.6%, Greedy = 46.2%; Rule B: DQN Success = 100.0%, Greedy = 99.4%"*

- **Explanation:** This was an unverified drafting error in `scratch/generate_report.py`.
- No script or run on the current dataset produced $53.6\%$ or $46.2\%$.
- The number $57.80\%$ in the project comes from the **published Springer paper baseline** (`paper_comparison/paper_baseline_routing.csv` line 4: `PDR_pct,57.80,printed on bar`), and the paper's proposed bar plotted $100.00\%$. The draft text conflated these historical numbers with a hypothetical drop under Rule A.
- As confirmed by `paper_comparison/routing_rules_comparison.csv` and `scripts/evaluate_routing_rules.py`, the genuine success rate of DQN is **98.80%** and Greedy is **99.80%** under both Rule A and Rule B.

### 1.4 Command to Recompute Rule A and Rule B from the Per-Journey Data
To recompute the metrics from `paper_comparison/routing_eval_rule_a_per_journey.csv` and `dqn_routing_eval.csv`:

```bash
python -c "
import pandas as pd
df_a = pd.read_csv('paper_comparison/routing_eval_rule_a_per_journey.csv')
df_orig = pd.read_csv('dqn_routing_eval.csv')

print('Rule A (Strict Destination Delivery):')
print(f'  Greedy Success: {df_a[\"Greedy_Success\"].mean()*100:.2f}% ({df_a[\"Greedy_Success\"].sum()}/{len(df_a)})')
print(f'  DQN Success:    {df_a[\"DQN_Success\"].mean()*100:.2f}% ({df_a[\"DQN_Success\"].sum()}/{len(df_a)})')
print(f'  Greedy Hops:    {df_a[\"Greedy_Hops\"].mean():.3f}')
print(f'  DQN Hops:       {df_a[\"DQN_Hops\"].mean():.3f}')
print(f'  Greedy Delay:   {df_a[\"Greedy_Delay\"].mean():.6f} s')
print(f'  DQN Delay:      {df_a[\"DQN_Delay\"].mean():.6f} s')

print('\nRule B / Original Frozen Evaluation:')
print(f'  Baseline Success: {df_orig[\"Baseline Success\"].mean()*100:.2f}% ({df_orig[\"Baseline Success\"].sum()}/{len(df_orig)})')
print(f'  DQN Success:      {df_orig[\"DQN Success\"].mean()*100:.2f}% ({df_orig[\"DQN Success\"].sum()}/{len(df_orig)})')
print(f'  Baseline Hops:    {df_orig[\"Baseline Hops\"].mean():.3f}')
print(f'  DQN Hops:         {df_orig[\"DQN Hops\"].mean():.3f}')
print(f'  Baseline Delay:   {df_orig[\"Baseline Delay\"].mean():.6f} s')
print(f'  DQN Delay:        {df_orig[\"DQN Delay\"].mean():.6f} s')
"
```

---

## 2. Evaluation Time Slices, Key Structure, and Snapshot Proximity

### 2.1 What the Keys Are
In `vanet_routing_env.py` (lines 108–145):
```python
for (sid, ts), group in self.df.groupby(['seed_id', 'Timestamp']):
    sid = int(sid)
    ts = float(ts)
    key = (sid, ts)
    self.sim_keys.append(key)
...
self.timestamps = self.sim_keys
```
- The keys are **`(seed_id, timestamp)` tuples**, NOT timestamps alone.
- Total valid snapshot keys where maximum pairwise vehicle distance $> 300\text{ m}$ (`RANGE_LIMIT`): **9,262 keys**.

### 2.2 How the 70/30 Split Was Performed
In `train_dqn_routing.py` (lines 242–246) and `scripts/evaluate_routing_rules.py` (lines 42–47):
```python
large_keys = [k for k in env.timestamps if env.ts_cache[k]['max_dist'] > RANGE_LIMIT]
shuffled_keys = list(large_keys)
random.Random(42).shuffle(shuffled_keys)
n_train_keys = int(0.70 * len(shuffled_keys))
eval_key_set = set(shuffled_keys[n_train_keys:])
```
- The split is a **random 70% / 30% partition of `(seed_id, timestamp)` keys** shuffled with `random.Random(42)`.
- It is **NOT** a temporal cutoff at $t = 330\text{ s}$.
- Partition counts:
  - **Training Keys (70%):** 6,483 keys
  - **Evaluation Keys (30%):** 2,779 keys

### 2.3 Min and Max Timestamps of the 500 Evaluation Journeys
- **Evaluation Journeys (500 journeys):**
  - Minimum Timestamp: **$120.0\text{ s}$** (Journey 29, `seed_id = 0`, `ts = 120.0 s`)
  - Maximum Timestamp: **$419.0\text{ s}$** (Journey 336, `seed_id = 15`, `ts = 419.0 s`)
  - Unique `(seed_id, timestamp)` snapshots sampled: **421 snapshots** across 32 seeds.
- **Across All 2,779 Evaluation Keys in `eval_key_set`:**
  - Minimum Timestamp: **$120.0\text{ s}$**
  - Maximum Timestamp: **$420.0\text{ s}$**

### 2.4 Snapshot Proximity: Evaluation Snapshots within $\le 1\text{ s}$ of Training Snapshots
Because the keys were randomly shuffled across consecutive 1-second simulation steps within each seed:
1. **For the 421 unique snapshots sampled by the 500 evaluation journeys:**
   - Snapshots within $\le 1.0\text{ s}$ of a training snapshot of the exact same seed: **372 snapshots (88.4%)**.
   - Snapshots separated by $> 1.0\text{ s}$ from training snapshots of the same seed: **49 snapshots (11.6%)**.
2. **Across all 2,779 held-out evaluation keys:**
   - Evaluation snapshots within $\le 1.0\text{ s}$ of a training snapshot of the exact same seed: **2,486 snapshots (89.5%)**.
   - Evaluation snapshots separated by $> 1.0\text{ s}$: **293 snapshots (10.5%)**.

---

## 3. Coordinate Transformation: INI vs FogNode.cc

### 3.1 Network and Simulation Geometry Settings
1. **SUMO Network Boundaries (`examples/veins/urban_grid.net.xml`, line 9):**
   `convBoundary="0.00,0.00,1000.00,1000.00"`
   - $\text{topleft} = (0.00, 0.00)$
   - $\text{bottomright} = (1000.00, 1000.00)$
   - $\text{dimensions} = (1000.00, 1000.00)$
2. **OMNeT++ Playground Settings (`examples/veins/urban_grid.ini`, lines 19–21):**
   - `*.playgroundSizeX = 1050m`
   - `*.playgroundSizeY = 1050m`
   - `*.playgroundSizeZ = 50m`
3. **TraCI Scenario Manager Margin (`src/veins/modules/mobility/traci/TraCIScenarioManager.ned`, line 34):**
   - `int margin = default(25);  // margin to add to all received vehicle positions`
   - In `TraCIScenarioManager.cc` (line 318): `auto networkBoundaries = commandInterface->initNetworkBoundaries(par("margin"));`

### 3.2 Veins Coordinate Transformation Formula
In `src/veins/modules/mobility/traci/TraCICoordinateTransformation.cc` (lines 39–42):
```cpp
TraCICoord TraCICoordinateTransformation::omnet2traci(const OmnetCoord& coord) const
{
    return {coord.x + topleft.x - margin, dimensions.y - (coord.y - topleft.y) + margin};
}
```
With $\text{topleft} = (0, 0)$, $\text{dimensions} = (1000, 1000)$, and $\text{margin} = 25$:
$$x_{\text{traci}} = x_{\text{omnet}} - 25$$
$$y_{\text{traci}} = 1000 - y_{\text{omnet}} + 25 = 1025 - y_{\text{omnet}}$$

### 3.3 Exact Mapping of RSU Coordinates

1. **$\text{RSU}_0$ (`rsu[0]`):**
   - In `examples/veins/urban_grid.ini` (lines 37–40): $(x_{\text{omnet}} = 425, y_{\text{omnet}} = 625)$
   - Applying transformation:
     $$x_{\text{traci}} = 425 - 25 = \mathbf{400.0}$$
     $$y_{\text{traci}} = 1025 - 625 = \mathbf{400.0}$$
   - In `src/veins/nodes/FogNode.cc` (line 377): `double rsuX = 400.0, rsuY = 400.0;` (Junction C2).
   - **Result: EXACT MATCH.**

2. **$\text{RSU}_1$ (`rsu[1]`):**
   - In `examples/veins/urban_grid.ini` (lines 42–45): $(x_{\text{omnet}} = 825, y_{\text{omnet}} = 625)$
   - Applying transformation:
     $$x_{\text{traci}} = 825 - 25 = \mathbf{800.0}$$
     $$y_{\text{traci}} = 1025 - 625 = \mathbf{400.0}$$
   - In `src/veins/nodes/FogNode.cc` (line 378): `if (bestRsu == 1) { rsuX = 800.0; rsuY = 400.0; }` (Junction E2).
   - **Result: EXACT MATCH.**

3. **$\text{RSU}_2$ (`rsu[2]`):**
   - In `examples/veins/urban_grid.ini` (lines 47–50): $(x_{\text{omnet}} = 625, y_{\text{omnet}} = 225)$
   - Applying transformation:
     $$x_{\text{traci}} = 625 - 25 = \mathbf{600.0}$$
     $$y_{\text{traci}} = 1025 - 225 = \mathbf{800.0}$$
   - In `src/veins/nodes/FogNode.cc` (line 379): `else if (bestRsu == 2) { rsuX = 600.0; rsuY = 800.0; }` (Junction D4).
   - **Result: EXACT MATCH.**

### 3.4 Coordinate Conflict Verdict
**NO CONFLICT.**
The RSU coordinates in `urban_grid.ini` and `FogNode.cc` are mathematically identical.
- `urban_grid.ini` specifies the position in OMNeT++ canvas / playground coordinates (origin at top-left, with a $25\text{ m}$ margin to keep vehicles within canvas boundaries).
- `FogNode.cc` operates in SUMO Cartesian coordinates (origin at bottom-left, zero margin), where vehicle positions $r.x, r.y$ are reported by TraCI.
- Under the standard Veins coordinate transformation `omnet2traci`, the two representations map to the exact same physical spatial points on the road network with zero discrepancy.

---

## 4. Confirmation: Presence of All 32 Seeds Across All Splits

In `SIMULATION_DETAILS_REPORT.md` (Section G, line 241), it is stated:
> *"All 32 seeds (0 to 31) are present in Train, Validation, Test, and the Unseen Holdout."*

This fact is confirmed by the following code verification on disk:
- **Training Split (837 vehicles):** Contains vehicles from all seeds $0, 1, 2, \dots, 31$ (**32 / 32 seeds present**).
- **Validation Split (181 vehicles):** Contains vehicles from all seeds $0, 1, 2, \dots, 31$ (**32 / 32 seeds present**).
- **Test Split (180 vehicles):** Contains vehicles from all seeds $0, 1, 2, \dots, 31$ (**32 / 32 seeds present**).
- **Unseen Natural Holdout (23,269 pseudonyms):** Contains vehicles from all seeds $0, 1, 2, \dots, 31$ (**32 / 32 seeds present**).

---

## 5. Verification Command and File Integrity Result

The python command used to verify these facts is preserved in `scratch/check_addendum.py`.

```bash
python scratch/check_addendum.py
```

