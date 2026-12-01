# VANET Routing Re-Evaluation: Rule A vs Rule B

## 1. Overview & Setup
- **Evaluation Dataset**: Exactly the same 500 multi-hop journeys as `dqn_routing_eval.csv` sampled from the held-out evaluation time slices (`seed=99`).
- **Models Evaluated**: Pre-trained DQN Agent (`dqn_routing_model.keras`) and Greedy Geographic Router.
- **Rule Definitions**:
  - **Rule A (Strict Destination Delivery)**: A packet is considered successfully delivered only when it reaches the destination node itself (`curr_vid == dest_vid`). The final transmission from the neighbor to the destination is executed, counted as a hop, and its transmission delay is included.
  - **Rule B (Range Termination <= 300 m)**: A packet is considered delivered as soon as it reaches any neighbor within transmission range (<= 300 m) of the destination. The final hop to the destination node is omitted.

## 2. Quantitative Comparison Table

| Router | Termination Rule | Delivery Success (%) | Avg Hops | Avg Delay (s) | Avg Delay (ms) | Avg Reward | Blacklist Avoidance (%) | Hop Distribution |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |
| **Greedy Router** | Rule A (Strict Destination Delivery) | **99.80%** (499/500) | 2.380 | 0.006397 | 6.397 ms | 0.7086 | **96.30%** | `2h:364; 3h:100; 4h:25; 5h:7; 6h:3; 9h:1` |
| **DQN Agent** | Rule A (Strict Destination Delivery) | **98.80%** (494/500) | 2.428 | 0.006516 | 6.516 ms | 0.7164 | **97.45%** | `1h:1; 2h:345; 3h:113; 4h:28; 5h:10; 6h:2; 10h:1` |
| **Greedy Router** | Rule B (Range Termination <= 300m) | **99.80%** (499/500) | 1.382 | 0.003701 | 3.701 ms | 0.8366 | **96.67%** | `1h:364; 2h:100; 3h:24; 4h:8; 5h:3; 8h:1` |
| **DQN Agent** | Rule B (Range Termination <= 300m) | **98.80%** (494/500) | 1.440 | 0.003847 | 3.847 ms | 0.8428 | **98.61%** | `1h:345; 2h:113; 3h:27; 4h:12; 5h:1; 6h:1; 9h:1` |

## 3. Strict Rule A Comparison: DQN Agent vs Greedy Baseline Router

- **Delivery Success Rate**: DQN achieves **98.80%** vs Greedy **99.80%** (difference: -1.00%).
- **Average End-to-End Delay**: DQN achieves **6.516 ms** vs Greedy **6.397 ms** (difference: +0.119 ms).
- **Average Hops**: DQN takes **2.428 hops** vs Greedy **2.380 hops** (difference: +0.048 hops).
- **Blacklist Avoidance Rate (BAR)**: DQN achieves **97.45%** vs Greedy **96.30%** (difference: +1.15%).
- **Blacklisted Hops**: DQN took **31 blacklisted hops** (out of 1,214 total hops) while the Greedy Router took **44 blacklisted hops** (out of 1,190 total hops), meaning the DQN took **13 fewer** blacklisted hops.

### Explanation of the 1-Hop DQN Journey Under Rule A
Under Rule A, every source starts with $\text{dist}(\text{src}, \text{dst}) > 300\text{ m}$, so successful deliveries require at least 2 hops. The single 1-hop journey observed in the DQN distribution is **Journey 484** (seed 21, timestamp 310.0 s, source vehicle 1528, destination vehicle 1483, initial distance 399.03 m):
- At hop 0, vehicle 1528 had two neighbors (1496 and 1529). DQN selected vehicle 1529.
- At hop 1 (from vehicle 1529), there were **0 unvisited candidate neighbors** (its only physical neighbor was the visited source 1528).
- The journey therefore terminated at **hop 1 as a topological dead end (failed journey, success = 0)**. It was not a 1-hop delivery.

### Plain Assessment of DQN Performance Under Rule A
Under Rule A, the DQN Agent is **worse** than the Greedy Baseline Router on the following metric(s):
- **Delivery Success Rate (98.80% vs 99.80%)**
- **Average End-to-End Delay (6.516 ms vs 6.397 ms)**
- **Average Hops (2.428 vs 2.380)**
