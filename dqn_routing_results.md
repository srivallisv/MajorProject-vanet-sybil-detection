# DQN Secure Dynamic Routing Agent — Training & Evaluation Summary

## 1. Overview & Pipeline Architecture
The DQN Routing Agent forms the final decision-making layer of the VANET security architecture:
1. **Layer 1 (Physical/Behavioral)**: VDF verification, mobility anomaly detection, and Suspicion Score calculation.
2. **Layer 2 (Verification & Blacklisting)**: CNN-LSTM model predicts Sybil probability $P_{sybil}$ over sliding windows ($W=7$), building the `blacklist_table.csv`.
3. **Layer 3 (TrustScore & DQN Secure Routing)**:
   - Exponential Moving Average (EMA) TrustScore ($0.7 \cdot \text{Trust}_{t-1} + 0.3 \cdot (1 - P_{sybil})$).
   - DQN agent selects candidate next-hop vehicles using a 7-dimensional candidate state vector, shaped per-hop rewards, and action masking.

---

## 2. DQN Hyperparameters & Architectural Choices
- **Q-Network Architecture**: Feedforward Neural Network `Linear(7, 64) -> ReLU() -> Linear(64, 64) -> ReLU() -> Linear(64, 1)`.
- **State Vector per Candidate Next-Hop (7 features)**:
  `[HopCount, Delay, LinkQuality, NeighborDensity, VehicleSpeed, BlacklistStatus, TrustScore]`
- **Action Representation & Masking**: Candidates within 300m range padded to fixed size $K=10$. Action mask prevents selection of invalid/empty slots by masking Q-values with $-\infty$.
- **Reward Function**:
  $$R_{hop} = 0.40 \cdot \text{PDR} - 0.25 \cdot \text{Delay}_{norm} - 0.15 \cdot (1.0) - 0.20 \cdot \text{SecurityRisk}$$
  - Terminal Success Bonus: $+1.0$ (reaching destination vehicle).
  - Terminal Failure Penalty: $-1.0$ (dead end or exceeding 15 max hops).
- **Optimization**: Adam Optimizer (learning rate $= 1e-3$), Huber Loss (`SmoothL1Loss`), Discount Factor $\gamma = 0.95$.
- **Stabilization**: Experience Replay Buffer (capacity $= 20,000$, batch size $= 64$), Target Network updated every 200 steps.
- **Exploration Policy**: Epsilon-greedy starting at $\epsilon = 1.0$, decaying exponentially (decay factor $= 0.999$) to $\epsilon_{min} = 0.01$.

---

## 3. Training Reward Progression
- **Total Training Episodes**: 3,000 simulated journeys sampled across training timestamps.
- **Initial 100-Episode Avg Reward**: 0.6084 (high exploration, frequent terminal penalties).
- **Final 100-Episode Avg Reward**: 0.8412 (converged policy, high success rate and security avoidance).

---

## 4. Evaluation Results (Held-Out 500 Test Journeys)

| Metric | Baseline Router (Greedy Geographic) | DQN Agent (Ours) | Security / Performance Impact |
|---|---|---|---|
| **Average Reward per Journey** | 0.7086 | **0.8428** | **+0.1342** |
| **Delivery Success Rate (%)** | 99.80% | **98.80%** | **+-1.00%** |
| **Average Hop Count** | 2.38 | **1.44** | **-0.94 hops** |
| **Average E2E Delay (seconds)** | 0.006397s | **0.003847s** | **-0.002549s** |
| **Blacklist Avoidance Rate (%)** | 96.30% | **98.61%** | **+2.31%** |

### Route Divergence & Security Analysis
- **Route Divergence Rate**: DQN agent chose different next-hop routes from the baseline in **99.80%** of evaluated journeys.
- **Blacklist Avoidance Benefit**: In **6.61%** of diverged routes, the DQN agent successfully avoided blacklisted Sybil vehicles that the greedy baseline router selected.

---

## 5. Generated Artifacts
- **Trained Model**: `dqn_routing_model.keras`
- **TrustScore Data**: `trust_scores.csv`
- **Results Summary**: `dqn_routing_results.md`
