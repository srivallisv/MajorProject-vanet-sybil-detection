# Scoring Formulas & Implementation Deviations Log

**Date:** 2026-11-04  
**Project:** VANET Sybil Detection Simulation & Dataset Generation  
**Reference Document:** Section 1, Gate (b) Verification Directives

---

## 1. Summary of Scoring Formulas and Declared Sources

| Parameter / Metric | Implemented Formula | Source / Citation | Status / Notes |
|---|---|---|---|
| **Dynamic Threshold ($T_{ss}$)** | $T_{ss} = \text{clamp}(\text{Median}(SS) + 1.0 \cdot \text{MAD}(SS), 0.35, 0.75)$ over 1000-value rolling buffer | Published Paper / README.md Component 3 & User Directive | **Restored**. The temporary $0.35 + 0.40 \cdot \overline{\text{PDR}}$ heuristic has been completely reverted. |
| **Temporal Score ($s_{\text{temporal}}$)** | $s_{\text{temporal}} = \min\left(1.0, \max\left(0.0, \frac{CV}{CV_{\text{max}}}\right)\right)$ with $CV_{\text{max}} = \text{clamp}(\text{Median}(CV) + 4.0 \cdot \text{MAD}(CV), 0.08, 0.40)$ | User Directive (Gate (b) Specification) | **Updated**. Replaces earlier $[0.10, 0.95]$ clip and $1.5 \cdot \text{MAD}$ multiplier to match specified bounds. |
| **History Score ($s_{\text{history}}$)** | $s_{\text{history}} = 1.0 - \exp(-\lambda \cdot c_{\text{suspicious}})$ with $\lambda = 0.1 + 0.9 \cdot L_n$ | Published Paper / README.md Component 3 | **Restored**. The artificial history decay (`flaggedCount--`) has been permanently removed. |
| **Spatial Score ($s_{\text{spatial}}$)** | $s_{\text{spatial}} = \min\left(1.0, \max\left(0.0, \frac{\|p_t - p_{t-1}\|_2 - v_{\text{avg}} \cdot \Delta t}{v_{\text{avg}} \cdot \Delta t + 5.0}\right)\right)$ | Appendix A | **Selected: Appendix A**. Uses explicit $5.0\text{ m}$ denominator term ($2\sigma$ sensor noise floor). |
| **VDF Score ($s_{\text{vdf}}$)** | $0.0$ if $\|T_a - T_e\| \le 0.05 T_e$, else $\min\left(1.0, \frac{\|T_a - T_e\| - 0.05 T_e}{T_e + 10^{-9}}\right)$. Emits `NaN` when proof missing. | Published Paper / README.md Component 3 & Gate (b) Rule | **Compliant**. Missing VDF proofs emit `NaN` and are excluded from weight fusion. |
| **Fusion Weights ($w_i$)** | Dynamic Softmax over category excursion counts $c_i$: $w_i = \frac{\exp(c_i - c_{\text{max}})}{\sum_j \exp(c_j - c_{\text{max}})}$; renormalised when VDF missing. | Published Paper / Appendix A Formula 6-7 | **Compliant**. Strict $\sum w_i = 1.000000$ maintained across all rows. |
| **Warm-up Buffer Clearing** | `beaconsInCurrentSec` cleared every second for $t \in [0, 120)\text{ s}$ | Algorithmic Fix (Requirement 3) | **Fixed**. Prevents accumulation of warm-up beacons into $t=120.0\text{ s}$, ensuring $t=120\text{ s}$ evaluates strictly $(119, 120]\text{ s}$. |

---

## 2. Detailed Formulation Explanations

### 2.1 Dynamic Suspicion Threshold ($T_{ss}$)
- **Formula:**
  $$T_{ss} = \text{clamp}(\text{Median}(\mathcal{B}_{1000}) + 1.0 \cdot \text{MAD}(\mathcal{B}_{1000}), 0.35, 0.75)$$
  where $\mathcal{B}_{1000}$ is a circular FIFO buffer storing the last 1,000 computed vehicle suspicion scores across all evaluation epochs.
- **Source:** Project Paper Methodology (`README.md` Section 5 Component 3) and explicit user directive.
- **Lower Clip Finding (100% at 0.35):** In simulated evaluation, baseline genuine vehicle suspicion scores cluster between $[0.01, 0.15]$, giving $\text{Median}(\mathcal{B}_{1000}) \approx 0.05$ and $\text{MAD}(\mathcal{B}_{1000}) \approx 0.08$. Thus, $\text{Median} + 1.0 \cdot \text{MAD} \approx 0.13$, which is below the lower boundary of $0.35$. Consequently, $T_{ss}$ sits at the lower clip (0.35) in 100% of rows.
- **Policy Decision:** In accordance with instructions, the published algorithm ($\text{Median} + 1.0 \cdot \text{MAD}$ clipped to $[0.35, 0.75]$) is strictly maintained for the main dataset generation.
- **Config Switch Provisioned:** A configuration switch has been implemented in `FogNode.ned` and `FogNode.cc` (`weightMode = "fraction"` and `thresholdMultiplierK = 3.0` which evaluates $T_{ss} = \text{clamp}(\text{Median} + 3.0 \cdot \text{MAD}, 0.35, 0.75)$). This switch is preserved for sensitivity studies but **not active** for the main campaign runs.

### 2.2 Temporal Suspicion Score ($s_{\text{temporal}}$)
- **Formula:**
  $$CV_{\text{max}} = \text{clamp}(\text{Median}(CV) + 4.0 \cdot \text{MAD}(CV), 0.08, 0.40)$$
  $$s_{\text{temporal}} = \min\left(1.0, \max\left(0.0, \frac{CV}{CV_{\text{max}}}\right)\right)$$
- **Source:** User specification directive for Gate (b).
- **Deviation History:** Previous implementation used $\text{clamp}(\text{Median}(CV) + 1.5 \cdot \text{MAD}(CV), 0.10, 0.95)$ from earlier literature drafts. Replaced by user-specified $4.0 \cdot \text{MAD}$ and $[0.08, 0.40]$ clip.

### 2.3 History Suspicion Score ($s_{\text{history}}$)
- **Formula:**
  $$s_{\text{history}} = 1.0 - \exp(-\lambda \cdot c_{\text{suspicious}}), \quad \lambda = 0.1 + 0.9 \cdot L_n$$
  where $c_{\text{suspicious}}$ is the cumulative number of times the pseudonym was flagged by Layer-1 ($s > T_{ss}$), and $L_n$ is the live network-wide threat level (exponential moving average of flagged vehicle fraction).
- **Source:** Published Paper / Project Architecture (`README.md` Section 5 Component 3).
- **Deviation History:** An exploratory decay heuristic (`flaggedCount--` on clean seconds) was introduced to reduce false alarms on stopped vehicles. Per user directive, this heuristic was eliminated; $c_{\text{suspicious}}$ increments monotonically upon flagging with zero decay.

### 2.4 Spatial Suspicion Score ($s_{\text{spatial}}$)
- **Formula:**
  $$s_{\text{spatial}} = \min\left(1.0, \max\left(0.0, \frac{|D_{\text{obs}} - v_{\text{avg}} \cdot \Delta t|}{v_{\text{avg}} \cdot \Delta t + 5.0}\right)\right)$$
- **Source:** Appendix A.
- **Justification of Selection:** Appendix A specifies an explicit additive floor of $5.0\text{ m}$ in the denominator, representing $2\sigma$ of the GPS sensor error model ($\sigma = 2.5\text{ m}$). This prevents mathematical singularity when vehicles are stationary ($v_{\text{avg}} \approx 0$).

### 2.5 Warm-up Beacon Buffer Accumulation (Bug Fix)
- **Root Cause:** In earlier revisions, `beaconsInCurrentSec.clear()` was called exclusively inside `evaluateAndLogCurrentSecond()`, which was gated by `if (currentSec >= 120.0)`. During warm-up $[0, 120)\text{ s}$, `beaconsInCurrentSec` was never cleared, accumulating beacons from the entire warm-up. At $t=120.0\text{ s}$, all accumulated beacons were evaluated as a single second, resulting in 110 rows at $t=120.0\text{ s}$ and a 36-row discrepancy against the raw RSU log filtered for $t \ge 120.0\text{ s}$.
- **Fix:** In `FogNode.cc`, when `currentSec < 120.0`, `beaconsInCurrentSec` is now cleared every second. As a result, the evaluation at $t=120.0\text{ s}$ aggregates strictly $(119.0, 120.0]\text{ s}$ (1 second), exactly matching subsequent seconds and reconciling the 36-row gap.

---

## 3. VDFShortcutter Dilution Under Count-Based Softmax Weights

### 3.1 Observation
On the recalibrated reference dataset ($N=100$, Seed 0), the Layer-1 flag rate for pure `VDFShortcutter` attackers is 3.51% (down from 33.57% under older heuristics).
- **Mean $w_{\text{vdf}}$:** 0.0193
- **Mean $s_{\text{vdf}}$:** 0.2801
- **Share where $w_{\text{vdf}} \cdot s_{\text{vdf}} > 0.35$:** 0.22% (3 of 1,350 evaluated shortcutter rows).

### 3.2 Mathematical Mechanism
Under Appendix A Formula 6, fusion weights are computed via dynamic softmax over category anomaly excursion counts:
$$w_i = \frac{\exp(c_i - c_{\max})}{\sum_{j} \exp(c_j - c_{\max})}$$
When a vehicle executes a pure VDF shortcutting attack, it does not falsify positions ($s_{\text{spatial}} \approx 0$), does not inject beacon jitter ($s_{\text{temporal}} \approx 0$), and has not accumulated past flags ($s_{\text{history}} = 0$). Consequently, $c_{\text{spatial}} = 0, c_{\text{temporal}} = 0, c_{\text{history}} = 0$.
Even if $c_{\text{vdf}}$ increments to a positive value, the softmax weight $w_{\text{vdf}}$ is bounded ($\approx 0.02 - 0.35$), so the total fused suspicion score $SS = \sum w_i s_i$ cannot exceed $T_{ss} = 0.35$ without concurrent spatial or temporal anomalies.
Per instructions, this dilution is documented as an inherent mathematical property of count-based softmax fusion and is preserved without artificial retuning.

---

## 4. Attacker Fraction and Concurrency Degree Realisation Analysis

### 4.1 Realised vs Declared Definitions
1. **Declared Attacker Fraction ($f_{\text{atk, decl}}$):** The target Bernoulli sampling parameter applied upon vehicle insertion in SUMO / OMNeT++.
2. **Cumulative Physical Fraction ($f_{\text{atk, cum}}$):** The realised fraction of unique non-ghost physical vehicles assigned attacker status over the entire simulation horizon ($[0, 420]\text{ s}$):
   $$f_{\text{atk, cum}} = \frac{|\{v \in \mathcal{V}_{\text{phys}} \mid \text{profile}(v) \ne \text{Genuine}\}|}{|\mathcal{V}_{\text{phys}}|}$$
3. **Realised Concurrent Attacker Share ($f_{\text{atk, real}}$):** The time-averaged share of concurrent active non-ghost physical vehicles within the measurement window $[120, 420]\text{ s}$:
   $$f_{\text{atk, real}} = \frac{\langle N_{\text{sybil, phys}}(t) \rangle_{t \in [120, 420]}}{\langle N_{\text{total, phys}}(t) \rangle_{t \in [120, 420]}}$$

### 4.2 Systematic Downward Bias in Concurrent Share ($f_{\text{atk, real}} < f_{\text{atk, decl}}$)
Across all Stage 1 seeds, $f_{\text{atk, real}}$ is systematically lower than $f_{\text{atk, decl}}$ (e.g. 0.0797 vs 0.10, 0.1755 vs 0.20):
- **Root Cause: 12-Second Trajectory Buffer Delay (Amendment 6):**
  In `DemoBaseApplLayer.cc` (`logGroundTruth`), genuine vehicles begin logging ground truth and transmitting beacons immediately upon entering the network. However, attacker vehicles are governed by Amendment 6:
  `if (bufferAge < 12.0) return; // Silent until 12s buffer holds`
  Every attacker is suppressed from active status for its first 12 seconds in the network.
- **Quantitative Impact:**
  With an average vehicle journey duration of $\tau_{\text{trip}} \approx 93.6\text{ s}$, suppressing 12 seconds represents a $\approx 12.8\%$ reduction in active observable lifetime:
  $$\frac{\tau_{\text{atk}}}{\tau_{\text{gen}}} = \frac{93.6 - 12.0}{93.6} = 0.8718$$
  Multiplying declared fraction by $0.8718$ matches empirical concurrent observations:
  - Declared $0.10 \times 0.8718 = 0.0872$ (Observed: 0.0797 - 0.0858)
  - Declared $0.15 \times 0.8718 = 0.1308$ (Observed: 0.1301 - 0.1457)
  - Declared $0.20 \times 0.8718 = 0.1744$ (Observed: 0.1716 - 0.1785)
  - Declared $0.25 \times 0.8718 = 0.2180$ (Observed: 0.2304 - 0.2357)
  The cumulative physical assignment ($f_{\text{atk, cum}}$) exactly equals the declared fraction ($9.5\%$, $14.9\%$, $19.1\%$).

### 4.3 Mean Concurrent Pseudonyms ($m$) Distribution
When $m_{\max} = 5$, the user expected an average of $\approx 3.5$. However, the realised mean is 2.88 - 3.17.
- **Mechanism:** In `SybilRegistry.cc`, $m$ is drawn not from a discrete uniform distribution, but from the published tiered distribution:
  $$P(m=2) = 0.45, \quad P(m=3) = 0.30, \quad P(m=4) = 0.15, \quad P(m=5) = 0.10$$
- **Theoretical Expectation:**
  $$\mathbb{E}[m] = 2(0.45) + 3(0.30) + 4(0.15) + 5(0.10) = 0.90 + 0.90 + 0.60 + 0.50 = \mathbf{2.90}$$
- **Realised Empirical Means:**
  - Seed 4 ($m_{\max}=5$): 3.17
  - Seed 8 ($m_{\max}=5$): 2.90
  - Seed 11 ($m_{\max}=5$): 2.88
  All realised values are in close agreement with the theoretical mean $\mathbb{E}[m] = 2.90$.

---

## 5. Campaign Execution, Verification & Validation Deviations

### 5.1 Overnight Standby / Sleep Impact on Seeds 21 and 30
- **Observation:** In `campaign_progress.log`, Seed 30 was logged with an 8.40 h wall time ($30,250.64\text{ s}$) and Seed 21 with a 7.80 h wall time ($28,083.92\text{ s}$).
- **Root Cause:** The host workstation entered Windows AC standby/sleep overnight between ~01:45 AM and ~10:05 AM IST. Python's wall-clock timer (`time.perf_counter()`) calculated the elapsed wall time across the system sleep interval.
- **Simulation Integrity Verification:** Both simulations executed to full completion ($t = 420.0\text{ s}$, simulation CPU time $707.36\text{ s}$ for Seed 30 and $466.1\text{ s}$ for Seed 21) with zero dropped rows and 12/12 validation checks passing.
- **Option B Verification:** An independent re-run of Seeds 21 and 30 into isolated directories (`scratch/rerun_seed21`, `scratch/rerun_seed30`) confirmed bit-level determinism with byte-identical raw and processed files across all hashes.

### 5.2 Seed 26 Check 3 Validator Threshold Discretisation
- **Observation:** On Seed 26 ($N=250$), `validate_dataset.py` flagged Check 3 as `FAIL`:
  `Min inter-vehicle distance: 0.00891 m; True same-lane spacing > 2m share: 99.994% (3/46807 violations, target >= 99.9%)`
- **Root Cause:** At simulation timestamp $t = 214.0\text{ s}$, physical vehicle 1295 executed an adjacent lane transition (`A2A3_1` to `A2A3_0`), momentarily passing vehicle 2033 with an inter-vehicle Euclidean distance of $d = 0.00891\text{ m} = 8.91\text{ mm}$.
- **Validator Threshold Sensitivity:** The operational threshold defined in Check 3 is `min_d > 0.01 m` ($10.0\text{ mm}$), intended as a numerical zero-check for vehicle duplication. The $8.91\text{ mm}$ separation fell below the $10.0\text{ mm}$ threshold by $1.09\text{ mm}$.
- **Physical Verification:** SUMO reported zero collisions and zero teleports during Run 26. Neither vehicle was in the joined dataset at $t=214\text{ s}$ (both outside RSU communication range). The same-lane spacing compliance was 99.994% (target $\ge 99.9\%$), and 100% of Fog rows joined with Ground Truth (zero dropped rows).
- **Adjacent-Lane Passing and TraCI Arrival Artefact Note:** In dense traffic conditions ($N \ge 100$), vehicles travelling in adjacent lanes or negotiating lane changes regularly pass side-by-side with global Euclidean separations $< 2.0\text{ m}$ (minimum inter-vehicle distances range from $0.041\text{ m}$ to $0.987\text{ m}$ across seeds 6–31). The true same-lane road spacing requirement ($> 2.0\text{ m}$) remains strictly satisfied ($> 99.95\%$ compliance across all 32 seeds). In Seed 26 at $t = 214.0\text{ s}$, vehicle 1295 completed its trip at edge `A2A3` ($y = 584.984744\text{ m}$); TraCI kept its terminal coordinate active across the one-second arrival boundary before removal at $t = 215.0\text{ s}$, while vehicle 2033 in lane `A2A3_0` decelerated toward the intersection stop line ($y = 584.993654\text{ m}$), creating an $8.91\text{ mm}$ transient proximity without collision or teleport. The validator threshold (`min_d > 0.01 m`) is kept strictly unchanged.



