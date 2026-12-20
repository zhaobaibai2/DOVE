# DOVE: Diffusion with Observed-Veto Exploitation for Human-in-the-Loop Driving

Anonymous Authors · Anonymous manuscript

[Project website](https://zhaobaibai2.github.io/DOVE/) · [Driving video](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/route_overview.mp4) · [Method](#how-dove-works) · [Framework PDF](assets/images/readme/framework.pdf) · [MetaDrive](#metadrive) · [Physical UGV](#physical-ugv) · [Code and data](#code-and-data) · [Citation](#citation)

When a driver takes over, the vehicle can record two commands at the same instant. One is the correction the driver executes. The other is the autonomous action the driver rejects. **DOVE** uses both commands to train a diffusion policy. Fitting only the correction can leave the policy free to sample the rejected maneuver again.

| Evaluation | Results reported in the manuscript |
| --- | --- |
| MetaDrive | **95% success** with **4,200 human-controlled steps** out of 50,000 environment steps |
| Physical unmanned ground vehicle (UGV) | **32 of 40 trials** completed without collision or emergency takeover, compared with 16 of 40 for Positive-only |

## How DOVE works

[![Intervention collection, veto-aware repair and frozen guided execution](assets/images/readme/framework.png)](assets/images/readme/framework.pdf)

**A. Intervention collection.** At each takeover, DOVE logs the executed human action and the rejected autonomous proposal at the same state. It keeps a pair for training when the distance between the actions reaches a minimum threshold. The replay buffer also stores the transition that actually occurred.

**B. Veto-aware repair.** After pretraining the actor and warming up the critics, DOVE updates both during supervised driving.

- **Energy-Ranking (ER)** compares the two actions at the same diffusion step with the same noise. ER requires the executed action’s loss to be lower than the rejected action’s loss by a margin and penalizes any shortfall.
- **Critic Pairwise Calibration (CPCal)** trains each of two critics to assign higher proxy risk to the rejected action by a margin. Both critics also learn from executed transitions through temporal-difference updates and guide the actor at states without intervention.

**C. Frozen guided execution.** DOVE freezes the actor, critics and gate thresholds. It uses the same initial noise to generate a base action and a candidate refined within a bounded neighborhood. The gate executes the candidate only when all three checks pass.

1. The candidate’s higher critic score falls below the base action’s lower score by the required margin.
2. The estimated increase in expected noise-prediction loss stays within tolerance.
3. The two critics agree on the candidate’s proxy risk within a specified threshold.

If any check fails, the vehicle executes the base action and remains under autonomous control.

## MetaDrive

The benchmark uses 20 training maps and 10 held-out maps. Each human-in-the-loop (HIL) method receives 50,000 environment steps, including initial collection. Success requires reaching the destination without a collision.

### Main comparison

The manuscript reports three independent DOVE training runs with 20 held-out episodes per final checkpoint. Entries with uncertainty show the mean ± standard error across runs. The [released checkpoints](#code-and-data) have a separate evaluation protocol.

| Method | Human steps ↓ | Train safety cost ↓ | Return ↑ | Test cost ↓ | Success ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| HG-DAgger | 34.9K | 56.13 | 142.35 | 2.10 | 0.30 |
| IWR | 37.1K | 48.78 | 329.97 | 4.00 | 0.70 |
| PVP | 15.7K | 33.67 ± 3.46 | 338.28 ± 10.21 | 0.65 ± 0.12 | 0.80 ± 0.03 |
| H-DSAC | 14.8K | 32.12 ± 4.68 | 353.39 ± 12.34 | 0.31 ± 0.03 | 0.83 ± 0.05 |
| **DOVE** | 4.2K | 23.18 | 368.16 ± 6.88 | 0.03 ± 0.03 | 0.95 ± 0.03 |

A human controlled the vehicle for 8.4% of DOVE’s training steps. That amounts to **71.6% fewer human-controlled steps than H-DSAC** and **73.2% fewer than PVP**.

<details>
<summary>Human demonstrations and baselines with other training budgets</summary>

| Method | Human-controlled steps ↓ | Online env. steps | Train safety cost ↓ | Return ↑ | Test cost ↓ | Success ↑ |
| --- | --- | --- | --- | --- | --- | --- |
| Human Demo. | 50K | N/A | 23 | 377.52 | 0.39 | 0.97 |
| SAC | N/A | 1M | 7.94K ± 3.24K | 350.18 ± 16.21 | 1.00 ± 0.28 | 0.73 ± 0.13 |
| PPO | N/A | 1M | 45.12K ± 21.11K | 278.65 ± 35.07 | 3.92 ± 1.91 | 0.44 ± 0.14 |
| DSAC | N/A | 1M | 7.44K ± 3.59K | 349.35 ± 22.15 | 0.47 ± 0.08 | 0.77 ± 0.09 |
| CQL | 50K | N/A | N/A | 93.12 ± 16.31 | 1.45 ± 0.15 | 0.09 ± 0.05 |
| BC | 50K | N/A | N/A | 59.13 ± 8.92 | 0.12 ± 0.03 | 0.00 ± 0.00 |
| Diffusion-QL | N/A | 1M | 5,634 | 366.79 ± 16.78 | 0.11 ± 0.07 | 0.88 ± 0.03 |
| DACER | N/A | 1M | 1,092 | 369.78 ± 15.38 | 0.10 ± 0.04 | 0.89 ± 0.01 |

Return and test cost are episode averages. Training safety cost is cumulative in the manuscript comparison.

</details>

### Traffic interactions

The red vehicle is the ego vehicle. Each example shows the critical interaction on the left and the outcome on the right.

| Vehicle cut-in | Intersection conflict |
| :---: | :---: |
| [![DOVE overtakes after a cut-in. PPO continues following.](assets/images/readme/cut-in.jpg)](assets/images/readme/cut-in.jpg) | [![DOVE turns left through a gap. PPO collides with crossing traffic.](assets/images/readme/intersection.jpg)](assets/images/readme/intersection.jpg) |
| DOVE overtakes the vehicle that cut in. PPO stays behind it. | DOVE turns left through a gap in traffic. PPO collides with a crossing vehicle. |

<details>
<summary>Training curves for reward and takeover rate</summary>

| Test return | Takeover rate |
| :---: | :---: |
| [![MetaDrive test return over environment steps](assets/images/results/simulation_reward.png)](assets/images/results/simulation_reward.png) | [![MetaDrive takeover rate over environment steps](assets/images/results/simulation_takeover.png)](assets/images/results/simulation_takeover.png) |

</details>

### Actor and critic diagnostics

| Training configuration | ρ<sub>VLB</sub> ↑ | RNR<sub>0.5</sub> ↓ | Mean critic PairAcc ↑ |
| --- | ---: | ---: | ---: |
| Positive-only | 0.619 | 0.295 | 0.983 |
| ER only | **0.989** | **0.007** | 0.345 |
| CPCal only | 0.772 | 0.189 | **0.987** |
| **DOVE (ER + CPCal)** | 0.821 | 0.151 | 0.980 |

- **ρ<sub>VLB</sub>** measures how often the executed action has a higher variational lower bound than the rejected action.
- **RNR<sub>0.5</sub>** measures how often an unguided sample falls within half the pair distance of the rejected action.
- **Mean critic PairAcc** measures how often the average critic score assigns higher proxy risk to the rejected action.

ER alone gave the lowest recurrence near rejected actions, but critic ordering accuracy fell to 0.345. With both components, recurrence fell from 0.295 to 0.151 relative to Positive-only, and critic accuracy stayed near 0.98.

### Inference ablation

This experiment fixes the DOVE training configuration and compares seven execution rules across five frozen checkpoints and 500 episodes. **84.2%** is the full gate’s success rate in this comparison. The **95%** main result uses the separate final-checkpoint evaluation above.

| Inference mode | Success ↑ | Collision ↓ | Route ↑ | Return ↑ |
| --- | --- | --- | --- | --- |
| Actor only (no guidance) | 0.400 | 0.400 | 0.768 | 288.53 |
| Top-8 rerank | 0.388 | 0.500 | 0.703 | 261.45 |
| Guidance, always execute | 0.472 | 0.490 | 0.658 | 244.14 |
| Guidance, loss-only gate | 0.492 | 0.470 | 0.647 | 240.55 |
| Guidance, proxy-only gate | 0.770 | 0.230 | 0.854 | 322.30 |
| Guidance, without disagreement check | 0.838 | 0.162 | 0.874 | 330.81 |
| **Guidance, full gate** | 0.842 | 0.158 | 0.883 | 330.76 |

Collision measures the fraction of episodes with at least one collision. Route measures the mean fraction of the route completed.

## Physical UGV

[▶ Watch the Route 1 drive](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/route_overview.mp4) · [▶ Watch supervised online repair](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/online_hitl_adaptation.mp4)

| Campus route | Online repair |
| :---: | :---: |
| [![Play the campus route overview](assets/images/posters/route_overview.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/route_overview.mp4) | [![Play the supervised online repair video](assets/images/posters/online_hitl_adaptation.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/online_hitl_adaptation.mp4) |

The vehicle logs the autonomous proposal, human command and executed action at synchronized timestamps. An NVIDIA Jetson AGX Orin runs the policy and sends control commands over the CAN bus.

### Closed-loop results

After online repair on Route 1, we tested each frozen policy in 10 trials per scenario with matched starting states and scripts. A trial succeeds only if the vehicle finishes without a collision or emergency takeover.

| Curve meeting (C) | Pedestrian yielding (P) | Obstacle avoidance (O) | Straight lane keeping (S) |
| :---: | :---: | :---: | :---: |
| [![Curve meeting](assets/images/gallery/curve_meeting.jpg)](assets/images/gallery/curve_meeting.jpg) | [![Pedestrian yielding](assets/images/gallery/pedestrian_yielding.jpg)](assets/images/gallery/pedestrian_yielding.jpg) | [![Obstacle avoidance](assets/images/gallery/obstacle_avoidance.jpg)](assets/images/gallery/obstacle_avoidance.jpg) | [![Straight lane keeping](assets/images/gallery/straight_lane_keeping.jpg)](assets/images/gallery/straight_lane_keeping.jpg) |
| **8/10** | **8/10** | **7/10** | **9/10** |

| Method | Speed (m/s) | Lateral MAE (m) ↓ | Jerk (m/s³) ↓ | Success ↑ | C/P/O/S ↑ |
| --- | --- | --- | --- | --- | --- |
| Positive-only | 1.25 ± 0.52 | 1.31 ± 1.03 | 2.53 ± 0.39 | 0.40 | 3/3/3/7 |
| IWR | 1.74 ± 0.78 | 1.10 ± 0.39 | 3.06 ± 0.92 | 0.30 | 2/3/2/5 |
| PVP-style TD3 | 0.62 ± 0.26 | 0.47 ± 0.29 | 1.90 ± 1.37 | 0.20 | 1/2/2/3 |
| **DOVE** | 1.39 ± 0.75 | 0.51 ± 0.36 | 1.16 ± 0.20 | **0.80** | 8/8/7/9 |

Continuous metrics show frame-level mean ± standard deviation. C/P/O/S gives success counts out of 10 in the order shown above. Across the three interactive scenarios (C, P and O), DOVE completed **23 of 30** trials and Positive-only completed **9 of 30**.

[Success chart](assets/images/results/physical_success.svg) · [Results CSV](02_data/current_paper/website_results.csv) · [Results JSON](02_data/current_paper/website_results.json)

### Online repair and onboard execution

| Route 1 | Human takeover rate during repair |
| :---: | :---: |
| [![Route 1 and test locations](assets/images/results/route1_map.png)](assets/images/results/route1_map.png) | [![Takeover rates for DOVE and Positive-only](assets/images/readme/takeover.png)](assets/images/readme/takeover.png) |

At the end of the synchronized Route 1 sequence, the takeover rate was **0.3% for DOVE** and **20.1% for Positive-only**. A takeover transfers control to a human. A gate fallback keeps the vehicle under autonomous control using the base action.

<details>
<summary>Platform, gate decisions and Jetson AGX Orin timing</summary>

[![Physical UGV, onboard sensors and human intervention interface](assets/images/motivation/physical_platform.png)](assets/images/motivation/physical_platform.png)

The first two rows use offline replay of recorded observations with the frozen actor, critics and thresholds. The final row comes from onboard execution logs. During frozen execution the gate ran every control tick and logged one diagnostic decision every 20 ticks.

| Phase | Log rows | Sampled decisions | Acceptance | Fallback |
| --- | ---: | ---: | ---: | ---: |
| Collection | 7,514 | 375 | 0.5% | 99.5% |
| Online repair | 22,362 | 1,104 | 74.6% | 25.4% |
| Frozen execution | 2,629 | 131 | 98.5% | 1.5% |

| Component | Latency (ms) | Period (ms) | Rate (Hz) |
| --- | --- | --- | --- |
| Diffusion-only | 33.35 | 100.08 | 9.99 |
| DOVE | 154.22 | 170.12 | 5.88 |
| Vehicle interface | 0.82 | 105.48 | 9.48 |

The vehicle interface held the last accepted action between policy updates.

</details>

### Trajectories and control feedback

[![Obstacle avoidance by PVP-style TD3, IWR, Positive-only and DOVE from left to right](assets/images/results/trajectory_individual_views.png)](assets/images/results/trajectory_individual_views.pdf)

In this example, DOVE steers around the obstacle and returns toward the lane center. The figure uses **PVP** for PVP-style TD3.

<details>
<summary>Cyclist yielding and pedestrian crossing</summary>

| Cyclist yielding | Pedestrian crossing |
| :---: | :---: |
| [![Cyclist passing the stopped vehicle](assets/images/results/fig_dynamic_cyclist_yielding.png)](assets/images/results/fig_dynamic_cyclist_yielding.pdf) | [![Vehicle steering around a crossing pedestrian](assets/images/results/fig_dynamic_pedestrian_crossing.png)](assets/images/results/fig_dynamic_pedestrian_crossing.pdf) |
| The vehicle stops while a cyclist passes, then accelerates. | The vehicle slows and steers left, then steers right to recover its lane. |

[![Speed, pedal and steering-wheel feedback for both interactions](assets/images/readme/feedback.png)](assets/images/readme/feedback.png)

The solid blue trace shows the stop and hold from t₁ to t₂. The dashed red trace shows minimum speed and peak left steering at t₃, followed by rightward steering at t₄.

</details>

### Additional driving videos

Select a preview to play the corresponding video.

| Expert demonstration | Initial policy | After moving the obstacle |
| :---: | :---: | :---: |
| [![Collecting expert demonstrations](assets/images/posters/expert_demonstration.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/expert_demonstration.mp4) | [![Initial policy succeeds in the original setup](assets/images/posters/offline_success.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/offline_success.mp4) | [![Initial policy fails after the obstacle moves](assets/images/posters/distribution_shift_failure.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/demos/distribution_shift_failure.mp4) |

<details>
<summary>Additional H-DSAC and baseline footage</summary>

| Scenario | H-DSAC | Baseline failure |
| --- | :---: | :---: |
| Obstacle avoidance | [![H-DSAC – Obstacle avoidance](assets/images/posters/obstacle_policy.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/comparisons/obstacle_policy.mp4) | [![Baseline failure – Obstacle avoidance](assets/images/posters/obstacle_baseline_failure.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/comparisons/obstacle_baseline_failure.mp4) |
| Pedestrian crossing | [![H-DSAC – Pedestrian crossing](assets/images/posters/pedestrian_policy.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/comparisons/pedestrian_policy.mp4) | [![Baseline failure – Pedestrian crossing](assets/images/posters/pedestrian_baseline_failure.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/comparisons/pedestrian_baseline_failure.mp4) |
| Turning | [![H-DSAC – Turning](assets/images/posters/turning_policy.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/comparisons/turning_policy.mp4) | [![Baseline failure – Turning](assets/images/posters/turning_baseline_failure.jpg)](https://zhaobaibai2.github.io/DOVE/assets/videos/comparisons/turning_baseline_failure.mp4) |

</details>

## Code and data

[Training script](scripts/train_pvp_dacer_metadrive_off.py) · [MetaDrive evaluation](scripts/eval_dove_table01.py) · [Inference ablations](scripts/eval_table03_v2.py) · [Vehicle software](robot_real/src/) · [Dependencies](requirements.txt)

### Released checkpoint evaluation

The [three released checkpoints](02_data/models/final/simulation/DOVE/README.md) come from **one training run**. The default evaluation runs 400 episodes per checkpoint on map 104. The [archived summary](02_data/raw_data/TABLES/TAB-01/final_metrics.csv) reports **95.0% ± 4.6%** success, where the spread is the sample standard deviation across the three checkpoint means.

The manuscript’s main table above uses a different protocol and uncertainty measure. See the [evaluation notes](02_data/raw_data/TABLES/TAB-01/raw_data/DOVE/README.md) for the checkpoint mapping, return scaling and takeover accounting.

From the repository root, recalculate metrics from the archived CSV files using the Python standard library.

```bash
python 02_data/raw_data/TABLES/TAB-01/calculate.py
```

To run the simulator with the released checkpoints in a configured MetaDrive environment, use the evaluation script.

```bash
bash scripts/run_pvp.sh test
```

<details>
<summary>Preview the project website locally</summary>

```bash
python3 -m http.server 8000
```

Open [localhost:8000](http://localhost:8000/).

</details>

## Citation

```bibtex
@misc{dove,
  title  = {{DOVE}: Diffusion with Observed-Veto Exploitation for Human-in-the-Loop Driving},
  author = {{Anonymous Authors}},
  note   = {Anonymous manuscript}
}
```
