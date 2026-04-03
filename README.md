# Wildfire Drone RL Mission

This project trains and compares four reinforcement learning algorithms on a custom Gymnasium-compatible 3D mission: an autonomous wildfire-response drone must survey moving fire hotspots, protect critical assets, manage battery and suppressant reserves, choose flight altitude, and adapt to stochastic wind-driven spread.

## Project Structure

```text
project_root/
├── environment/
│   ├── custom_env.py
│   ├── rendering.py
├── training/
│   ├── dqn_training.py
│   ├── pg_training.py
├── models/
│   ├── dqn/
│   └── pg/
├── main.py
├── requirements.txt
└── README.md
```

## Environment Design

### Mission

The drone is dispatched from a base to contain wildfire hotspots before they overwhelm high-value assets such as power and communications infrastructure.

### Action Space

The environment uses 16 discrete mission actions:

1. `move_north`
2. `move_south`
3. `move_east`
4. `move_west`
5. `move_northeast`
6. `move_northwest`
7. `move_southeast`
8. `move_southwest`
9. `ascend`
10. `descend`
11. `hover`
12. `scan_3d`
13. `drop_suppressant`
14. `return_to_base`
15. `recharge_and_refill`
16. `emergency_land`

Edge cases are explicit: wasted scan attempts, wasted suppressant, and invalid replenishment away from base are penalized.

### Observation Space

The normalized continuous observation vector contains:

- drone position
- drone altitude
- terrain clearance
- battery level
- suppressant level
- wind vector
- asset positions, heights, and current risk values
- per-hotspot position, intensity, spread factor, plume height, surveyed flag, and active flag

### Reward Function

The reward is shaped to promote mission-relevant behavior:

- positive reward for scanning unsurveyed hotspots
- reward proportional to fire intensity reduction
- bonuses for fully extinguishing hotspots
- progress rewards for approaching important targets
- penalties for time, invalid actions, and resource waste
- penalties as fire intensifies
- large terminal bonuses and penalties for mission success or failure

### Start State

- drone starts at base at a safe launch altitude above terrain
- battery starts at `85`
- suppressant starts at `70`
- wind is randomized
- four hotspots spawn from randomized plausible ignition regions

### Terminal Conditions

- success: all hotspots contained
- failure: asset loss, runaway fire escalation, or battery depletion away from base
- timeout: max episode steps reached

### Why This Environment Is Non-Trivial

The agent must plan over long horizons, alternate between reconnaissance and suppression, manage consumable resources, choose altitude bands for scanning and suppression, avoid terrain collision, and respond to stochastic wind drift and fire spread. New ignitions can also appear during the mission.

## Visualization

`environment/rendering.py` provides a real-time `pygame` isometric 3D renderer with:

- terrain mesh
- base
- drone altitude and shadow
- vertical fire plumes
- 3D asset towers with risk coloring
- telemetry panel for reward, return, battery, suppressant, wind, and event state

### Random-Action Demo

```bash
python -m environment.rendering --episodes 1 --seed 7 --delay 0.08
```

## Agent Diagram

```mermaid
flowchart LR
    A["RL Agent"] -->|"action a_t"| B["WildfireDroneEnv"]
    B -->|"observation s_(t+1)"| A
    B -->|"reward r_t"| A
    B -->|"wind, spread, ignition stochasticity"| B
    A -->|"parameter update"| C["Learning Algorithm"]
    C -->|"improved policy / value function"| A
```

## Training

### DQN

```bash
python -m training.dqn_training --timesteps 40000
```

This runs 10 DQN experiments with varied:

- learning rate
- gamma
- buffer size
- batch size
- exploration fraction
- target update interval
- network architecture

### PPO, A2C, and REINFORCE

```bash
python -m training.pg_training --timesteps 40000
```

This runs 10 experiments each for PPO, A2C, and manual REINFORCE with varied:

- learning rate
- gamma
- batch size
- entropy coefficient
- rollout length
- network architecture

## Output Artifacts

Training writes artifacts under `models/dqn/` and `models/pg/`:

- trained models
- per-run metrics JSON
- per-run summary JSON
- labeled plots
- experiment CSV tables
- text analyses

Generated plots include:

- cumulative reward curves
- loss/objective curves
- entropy curves for policy methods
- convergence/evaluation curves

## Main Execution

After training:

```bash
python main.py --mode simulate --seed 123 --delay 0.08
```

`main.py` selects the best saved model across all algorithms, runs the GUI simulation, and prints verbose step-by-step logs.

## Bonus API

Start the inference API:

```bash
python main.py --mode serve-api --host 127.0.0.1 --port 8000
```

Example request:

```bash
curl -X POST http://127.0.0.1:8000/predict ^
  -H "Content-Type: application/json" ^
  -d "{\"observation\": [0.1, 0.1, 0.8, 0.7, 0.3, 0.8, 0.2, 0.1, 0.75, 0.78, 0.2, 0.4, 0.6, 0.5, 0.33, 0.5, 1.0, 1.0, 0.45, 0.72, 0.6, 0.2, 0.0, 1.0, 0.55, 0.4, 0.4, 0.3, 0.0, 1.0, 0.2, 0.8, 0.5, 0.3, 1.0], \"algorithm\": \"best\"}"
```

The endpoint returns JSON action decisions that can be integrated into a larger application pipeline.

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```


### Environment Design Justification

The wildfire drone mission was selected because it combines long-horizon planning, safety constraints, consumable resources, and uncertain external dynamics. It is substantially richer than a simple navigation or grid task and aligns with a realistic emergency-response objective.

### Algorithm Comparison

DQN provides a value-based baseline for discrete mission actions. PPO generally offers the best balance between stability and performance because clipped updates reduce catastrophic policy shifts. A2C tends to learn quickly but with higher variance. REINFORCE is useful as a transparent policy-gradient baseline but is more sensitive to return variance.

### Hyperparameter Analysis

Lower learning rates typically improve stability, while larger discount factors help prioritize long-term asset protection. Higher entropy supports early exploration and hotspot discovery, but too much entropy can delay decisive suppression.

### Visual Results Interpretation

Cumulative reward alone should not be used in isolation because dense shaping can hide weak long-term containment. Evaluation curves and entropy trends are necessary to distinguish efficient mission policies from unstable or overly exploratory ones.

### Limitations and Improvements

The current environment is fully observable and single-agent. Future work could add terrain, no-fly zones, communication delay, partial observability, recurrent policies, and multi-drone coordination.


