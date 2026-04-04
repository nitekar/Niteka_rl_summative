"""demo_env.py — Showcase the custom Wildfire Drone Gymnasium environment.

Runs the environment with a random policy so you can see the 3D pygame
render, observation space, action space, and reward structure in action
before any trained model is involved.

Usage (PowerShell):
    .\.venv311\Scripts\python demo_env.py
    .\.venv311\Scripts\python demo_env.py --seed 42 --delay 0.12
"""
from __future__ import annotations

import argparse
import time

import numpy as np

from environment.custom_env import WildfireDroneEnv


def print_env_info(env: WildfireDroneEnv) -> None:
    print("=" * 62)
    print("  Wildfire Drone — Custom Gymnasium Environment")
    print("=" * 62)
    print(f"  Observation space : Box({env.OBS_DIM},)  — continuous, normalised")
    print(f"  Action space      : Discrete({env.action_space.n})")
    print()
    print("  Actions:")
    for i, label in env.ACTION_LABELS.items():
        print(f"    {i:>2}  {label}")
    print()
    print("  Reward components:")
    print("    Dense  : step cost, progress shaping, scan, drop, fire growth")
    print("    Sparse : extinguish (+15), success (+70), terminal penalties")
    print("=" * 62)
    print()


def run(seed: int, delay: float, episodes: int) -> None:
    env = WildfireDroneEnv(render_mode="human", seed=seed)
    print_env_info(env)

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
                action = env.action_space.sample()          # random policy
                obs, reward, terminated, truncated, info = env.step(action)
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
        description="Show the custom Wildfire Drone environment with a random policy."
    )
    parser.add_argument("--seed",     type=int,   default=7,    help="Starting seed")
    parser.add_argument("--delay",    type=float, default=0.10, help="Seconds between frames")
    parser.add_argument("--episodes", type=int,   default=1,    help="Number of episodes to run")
    args = parser.parse_args()

    run(seed=args.seed, delay=args.delay, episodes=args.episodes)
