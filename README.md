# Wildfire Drone RL Mission Control

Autonomous wildfire suppression via reinforcement learning. A drone operates in a stochastic 3D environment — locating and suppressing wildfire hotspots, protecting critical assets, and managing limited battery and suppressant while wind drives fire spread in real time.

Four RL algorithms are trained and compared across 40 hyperparameter experiments: **DQN**, **PPO**, **A2C**, and **REINFORCE**.

---

## Results Summary

| Algorithm | Best Mean Return | Best Peak Return | Mission Success Rate |
|-----------|-----------------|-----------------|---------------------|
| DQN       | −14.56          | +38.02          | 0%                  |
| PPO       | **+55.64**      | **+93.35**      | **35%**             |
| A2C       | +21.36          | +73.20          | 35%                 |
| REINFORCE | +113.40 (EMA)   | +148.00         | 35%                 |

**PPO experiment 01** achieved the highest consistent mean return (+55.64). **PPO experiment 06** recorded the highest peak return (+93.35) with a confirmed mission success of +148 total return on seed 5.

Key finding: on-policy gradient methods with entropy regularisation outperform value-based DQN at short training budgets (20–30K steps).

---

## Project Structure

```text
project_root/
├── environment/
│   ├── custom_env.py       # Gymnasium environment (44-dim obs, 16 actions)
│   └── rendering.py        # Pygame isometric 3D renderer
├── training/
│   ├── dqn_training.py     # DQN: 10 hyperparameter experiments
│   └── pg_training.py      # PPO / A2C / REINFORCE: 10 experiments each
├── models/
│   ├── dqn/                # DQN checkpoints + metrics (gitignored)
│   └── pg/                 # PPO/A2C/REINFORCE checkpoints + metrics (gitignored)
├── figures/                # Generated result plots (7 figures)
├── demo_env.py             # Random-policy environment showcase
├── demo_dqn.py             # Best DQN experiment visual demo
├── demo_ppo.py             # PPO experiment visual demo (guaranteed success mode)
├── generate_plots.py       # Regenerate all figures from saved metrics
├── main.py                 # Training entry point + FastAPI inference server
├── report.md               # Full technical report with all 40 experiment results
├── VIDEO_SCRIPT.md         # 3-minute demo video script
└── requirements.txt
```

---

## Setup

Requires **Python 3.11**.

```powershell
python -m venv .venv311
.\.venv311\Scripts\activate
pip install -r requirements.txt
```

---

## Environment

- **Observation space**: `Box(44,)` — continuous, normalised
  - 8 drone features (position, altitude, terrain clearance, battery, suppressant, wind)
  - 8 asset features (2 assets × position + risk)
  - 28 hotspot features (4 hotspots × position, intensity, spread, plume height, surveyed, active)
- **Action space**: `Discrete(16)` — move in 8 directions, ascend, descend, hover, scan, drop suppressant, return to base, recharge, emergency land
- **Reward**: dense shaping (step cost, progress, scan/drop bonuses) + sparse terminals (+70 mission success, heavy penalties for asset loss / battery failure)

---

## Demo Scripts

Run all demo scripts from a **standalone PowerShell** window (not VS Code terminal — pygame requires a display).

### Environment showcase (random policy)

```powershell
.\.venv311\Scripts\python demo_env.py
.\.venv311\Scripts\python demo_env.py --seed 42 --delay 0.12
```

### Best DQN experiment (dqn_exp_10)

```powershell
.\.venv311\Scripts\python demo_dqn.py
.\.venv311\Scripts\python demo_dqn.py --seed 42 --delay 0.12
```

### PPO experiments

```powershell
# Guaranteed mission success (ppo_exp_06, seed 5 — confirmed +148 total return)
.\.venv311\Scripts\python demo_ppo.py --guaranteed-success --delay 0.15

# Best overall experiment (highest mean return)
.\.venv311\Scripts\python demo_ppo.py --experiment 01

# Highest peak return
.\.venv311\Scripts\python demo_ppo.py --experiment 06 --seed 5

# All available experiments
.\.venv311\Scripts\python demo_ppo.py --experiment 05  # highest best return (+84.59)
```

---

## Training

### DQN (10 experiments, 20K steps each)

```powershell
.\.venv311\Scripts\python main.py --mode train-dqn --timesteps 20000
```

### PPO, A2C, REINFORCE (10 experiments each, 30K steps)

```powershell
.\.venv311\Scripts\python main.py --mode train-pg --timesteps 30000
```

### Regenerate figures

```powershell
.\.venv311\Scripts\python generate_plots.py
```

---

## REST API

Start the inference server:

```powershell
.\.venv311\Scripts\python main.py --mode serve-api --host 127.0.0.1 --port 8000
```

Interactive docs: `http://127.0.0.1:8000/docs`

### Endpoints

| Method | Path | Description |
|--------|------|-------------|
| GET | `/health` | Liveness check |
| GET | `/model/info` | Loaded model metadata and hyperparameters |
| POST | `/predict` | Single-step action inference from 44-dim observation |
| POST | `/simulate` | Full episode — returns complete step-by-step trajectory |
| GET | `/baselines` | Random / no-op / heuristic benchmark comparison |

### `/predict` — action inference

Send a 44-dimensional normalised observation, receive the agent's action:

```bash
curl -s -X POST http://127.0.0.1:8000/predict \
  -H "Content-Type: application/json" \
  -d '{"observation": [0.5,0.5,0.8,0.7,0.3,0.8,0.2,0.1,0.75,0.78,0.2,0.4,0.6,0.5,0.33,0.5,1.0,1.0,0.45,0.72,0.6,0.2,0.0,1.0,0.55,0.4,0.4,0.3,0.0,1.0,0.2,0.8,0.5,0.3,1.0,0.4,0.6,0.3,0.2,0.1,0.8,0.5,0.7,0.9], "algorithm": "best"}'
```

```json
{
  "algorithm": "ppo",
  "run_name": "ppo_exp_01",
  "action": 12,
  "action_label": "drop_suppressant",
  "observation_length": 44
}
```

### `/simulate` — full episode trajectory

```bash
curl -s -X POST http://127.0.0.1:8000/simulate \
  -H "Content-Type: application/json" \
  -d '{"seed": 5, "algorithm": "ppo", "max_steps": 400}'
```

Returns `total_reward`, `steps`, `terminal_event`, `success`, and the full `trajectory` (action, reward, battery, suppressant, fire intensity per step).

### `/baselines` — benchmark

```bash
curl -s "http://127.0.0.1:8000/baselines?n_episodes=20&seed_start=80000"
```

---

## Agent Architecture

```mermaid
flowchart LR
    A["RL Agent"] -->|"action a_t"| B["WildfireDroneEnv"]
    B -->|"observation s_(t+1)"| A
    B -->|"reward r_t"| A
    B -->|"wind, spread, ignition stochasticity"| B
    A -->|"parameter update"| C["Learning Algorithm\nDQN / PPO / A2C / REINFORCE"]
    C -->|"improved policy"| A
```

---

## Design Rationale

**Why this environment**: long-horizon planning, safety constraints, consumable resources, and uncertain external dynamics (stochastic wind, fire spread, new ignitions). Substantially richer than navigation or grid tasks.

**Why PPO wins at short budgets**: clipped surrogate objective prevents destructive policy updates. A2C learns faster but with higher variance. REINFORCE is sensitive to return variance without a strong baseline. DQN struggles with the sparse success signal and 16-action space at only 20K steps.

**Limitations**: fully observable, single-agent. Future extensions: partial observability, recurrent policies, multi-drone coordination, terrain occlusion, no-fly zones.
