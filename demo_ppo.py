"""demo_ppo.py — Visual demo of the best PPO experiments.

Loads a PPO checkpoint, prints its full hyperparameter configuration,
then runs a live episode in the pygame 3D render window.

Usage (PowerShell):
    .\.venv311\Scripts\python demo_ppo.py                      # best (ppo_exp_01)
    .\.venv311\Scripts\python demo_ppo.py --experiment 06      # highest peak (+93.35)
    .\.venv311\Scripts\python demo_ppo.py --experiment 05      # highest best (+84.59)
    .\.venv311\Scripts\python demo_ppo.py --seed 42 --delay 0.12
    .\.venv311\Scripts\python demo_ppo.py --episodes 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import PPO

from environment.custom_env import WildfireDroneEnv

PROJECT_ROOT = Path(__file__).resolve().parent
PG_DIR       = PROJECT_ROOT / "models" / "pg"

# Seeds confirmed to produce mission_success for each experiment (tested over 50 seeds)
SUCCESS_SEEDS = {
    "01": [5, 20, 29, 30, 35],
    "02": [5, 20, 29, 30, 35],
    "03": [5, 20, 29, 30, 35],
    "05": [5, 20, 22, 29, 35],
    "06": [5, 17, 19, 20, 29],  # best — 9/50 successes
    "07": [5, 19, 20, 30, 35],
}

# Experiments with positive mean return — safe to demo
GOOD_EXPERIMENTS = {
    "01": {"note": "Best overall — highest mean return (+55.64), most consistent"},
    "02": {"note": "Conservative LR (1e-4), stable but slower convergence"},
    "03": {"note": "Larger network [256,256], long rollout=256"},
    "05": {"note": "Highest best return ever recorded (+84.59)"},
    "06": {"note": "Highest peak return (+93.35), high entropy exploration"},
    "07": {"note": "High entropy (0.04), short rollout=64"},
}


def load_experiment(exp_id: str) -> tuple[PPO, dict]:
    name = f"ppo_exp_{exp_id.zfill(2)}"
    summary_path = PG_DIR / name / "summary.json"
    model_path   = PG_DIR / name / "model.zip"

    if not summary_path.exists():
        raise FileNotFoundError(f"No summary found for {name}. Available: {sorted(d.name for d in PG_DIR.glob('ppo_exp_*'))}")
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    meta  = json.loads(summary_path.read_text())
    model = PPO.load(str(model_path))
    return model, meta


def print_banner(meta: dict, note: str) -> None:
    name = meta['name']
    print("=" * 62)
    print("  Wildfire Drone RL — PPO Experiment")
    print("=" * 62)
    print(f"  Experiment        : {name}")
    print(f"  Algorithm         : Proximal Policy Optimization (PPO)")
    print(f"  Training steps    : {meta['total_timesteps']:,}")
    print(f"  Note              : {note}")
    print()
    print("  Hyperparameters:")
    print(f"    Learning rate   : {meta['learning_rate']}")
    print(f"    Gamma           : {meta['gamma']}")
    print(f"    Rollout steps   : {meta['rollout_steps']}")
    print(f"    Batch size      : {meta['batch_size']}")
    print(f"    Entropy coef    : {meta['entropy_coef']}")
    print(f"    Network arch    : {meta['net_arch']}")
    print()
    print("  Evaluation results:")
    print(f"    Mean return     : {meta['mean_eval_return']:.2f}")
    print(f"    Best return     : {meta['best_eval_return']:.2f}")
    print(f"    Final return    : {meta['final_eval_return']:.2f}")
    print(f"    Eval std        : {meta['eval_std']:.2f}")
    print("=" * 62)
    print()
    print("  Available experiments with positive mean return:")
    for eid, info in GOOD_EXPERIMENTS.items():
        marker = " <--" if eid == meta['name'][-2:] else ""
        print(f"    ppo_exp_{eid}  {info['note']}{marker}")
    print()


def run(exp_id: str, seed: int, delay: float, episodes: int) -> None:
    model, meta = load_experiment(exp_id)
    note = GOOD_EXPERIMENTS.get(exp_id.zfill(2), {}).get("note", "")
    print_banner(meta, note)

    env = WildfireDroneEnv(render_mode="human", seed=seed)

    for ep in range(episodes):
        obs, info = env.reset(seed=seed + ep)
        terminated = truncated = False
        total_reward = 0.0
        step = 0

        print(f"  Episode {ep + 1} / {episodes}  |  seed={seed + ep}  |  "
              f"hotspots={info['active_hotspots']}  |  "
              f"fire_intensity={info['total_fire_intensity']:.1f}")
        print()

        try:
            while not (terminated or truncated):
                action, _ = model.predict(obs, deterministic=True)
                obs, reward, terminated, truncated, info = env.step(int(action))
                total_reward += reward

                print(
                    f"  step={step:03d}  {info['action_label']:<22} "
                    f"reward={reward:+7.2f}  battery={info['battery']:5.1f}  "
                    f"suppressant={info['suppressant']:5.1f}  "
                    f"intensity={info['total_fire_intensity']:6.2f}  "
                    f"event={info['event']}"
                )
                env.render()
                time.sleep(delay)
                step += 1

        except KeyboardInterrupt:
            print("\n  [Stopped by user]")
            break

        print()
        print(f"  Episode {ep + 1} done — {step} steps  |  "
              f"total return={total_reward:+.2f}  |  event={info['event']}")
        print("-" * 62)
        print()

    env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Visual demo of PPO experiments on the Wildfire Drone environment."
    )
    parser.add_argument(
        "--experiment", type=str, default="01",
        choices=list(GOOD_EXPERIMENTS.keys()),
        help="Experiment ID to run (default: 01 — best mean return)"
    )
    parser.add_argument("--seed",     type=int,   default=42,   help="Episode seed")
    parser.add_argument("--delay",    type=float, default=0.10, help="Seconds between frames")
    parser.add_argument("--episodes", type=int,   default=1,    help="Number of episodes to run")
    parser.add_argument(
        "--guaranteed-success", action="store_true",
        help="Use ppo_exp_06 + seed 5 — confirmed mission success in testing"
    )
    args = parser.parse_args()

    if args.guaranteed_success:
        print("  [guaranteed-success mode] using ppo_exp_06, seed=5")
        run(exp_id="06", seed=5, delay=args.delay, episodes=args.episodes)
    else:
        run(exp_id=args.experiment, seed=args.seed, delay=args.delay, episodes=args.episodes)
