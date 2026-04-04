"""demo_dqn.py — Visual demo of the best DQN experiment (dqn_exp_10).

Loads the best DQN checkpoint, prints its full hyperparameter configuration,
then runs a live episode in the pygame 3D render window.

Usage (PowerShell):
    .\.venv311\Scripts\python demo_dqn.py
    .\.venv311\Scripts\python demo_dqn.py --seed 42 --delay 0.12
    .\.venv311\Scripts\python demo_dqn.py --episodes 3
"""
from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
from stable_baselines3 import DQN

from environment.custom_env import WildfireDroneEnv

PROJECT_ROOT = Path(__file__).resolve().parent
DQN_DIR      = PROJECT_ROOT / "models" / "dqn"


def load_best_dqn() -> tuple[DQN, dict]:
    meta_path = DQN_DIR / "best_model.json"
    if not meta_path.exists():
        raise FileNotFoundError("models/dqn/best_model.json not found. Run dqn_training.py first.")
    meta = json.loads(meta_path.read_text())
    model_path = DQN_DIR / meta["name"] / "model.zip"
    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")
    model = DQN.load(str(model_path))
    return model, meta


def print_banner(meta: dict) -> None:
    print("=" * 62)
    print("  Wildfire Drone RL — Best DQN Experiment")
    print("=" * 62)
    print(f"  Experiment        : {meta['name']}")
    print(f"  Algorithm         : Deep Q-Network (DQN)")
    print(f"  Training steps    : {meta['total_timesteps']:,}")
    print()
    print("  Hyperparameters:")
    print(f"    Learning rate   : {meta['learning_rate']}")
    print(f"    Gamma           : {meta['gamma']}")
    print(f"    Replay buffer   : {meta['buffer_size']:,}")
    print(f"    Batch size      : {meta['batch_size']}")
    print(f"    Exploration     : e-greedy, fraction={meta['exploration_fraction']}")
    print(f"    Target update   : every {meta['target_update_interval']} steps")
    print(f"    Network arch    : {meta['net_arch']}")
    print()
    print("  Evaluation results:")
    print(f"    Mean return     : {meta['mean_eval_return']:.2f}")
    print(f"    Best return     : {meta['best_eval_return']:.2f}")
    print(f"    Eval std        : {meta['eval_std']:.2f}")
    print("=" * 62)
    print()


def run(seed: int, delay: float, episodes: int) -> None:
    model, meta = load_best_dqn()
    print_banner(meta)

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
        description="Visual demo of the best DQN experiment (dqn_exp_10)."
    )
    parser.add_argument("--seed",     type=int,   default=42,   help="Episode seed")
    parser.add_argument("--delay",    type=float, default=0.10, help="Seconds between frames")
    parser.add_argument("--episodes", type=int,   default=1,    help="Number of episodes to run")
    args = parser.parse_args()

    run(seed=args.seed, delay=args.delay, episodes=args.episodes)
