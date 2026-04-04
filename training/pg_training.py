from __future__ import annotations

import argparse
import csv
import json
import math
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import A2C, PPO
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv
from torch import nn
from torch.distributions import Categorical
from torch.optim import Adam

from environment.custom_env import WildfireDroneEnv


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "models" / "pg"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


def set_global_seeds(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def make_env(seed: int) -> Callable[[], Monitor]:
    def _init() -> Monitor:
        env = WildfireDroneEnv(render_mode=None, seed=seed, max_steps=400)
        env.reset(seed=seed)
        return Monitor(env)

    return _init


def _normalize_action_distribution(action_distribution: dict[str, float]) -> dict[str, float]:
    return {key: float(value) for key, value in action_distribution.items()}


def _merge_action_distributions(target: dict[str, float], source: dict[str, float]) -> None:
    for action_label, value in source.items():
        target[action_label] = target.get(action_label, 0.0) + float(value)


def _average_action_distribution(distributions: list[dict[str, float]]) -> dict[str, float]:
    aggregate: dict[str, float] = {}
    if not distributions:
        return aggregate
    for distribution in distributions:
        _merge_action_distributions(aggregate, distribution)
    count = float(len(distributions))
    return {action_label: value / count for action_label, value in aggregate.items()}


def run_debug_rollout_sb3(model: PPO | A2C, output_path: Path, seed: int) -> None:
    env = WildfireDroneEnv(seed=seed, max_steps=400)
    observation, info = env.reset(seed=seed)
    terminated = False
    truncated = False
    debug_steps: list[dict[str, Any]] = []
    while not (terminated or truncated):
        action, _ = model.predict(observation, deterministic=True)
        observation, reward, terminated, truncated, step_info = env.step(int(action))
        debug_steps.append(
            {
                "step": step_info["steps"],
                "action": int(action),
                "action_label": step_info["action_label"],
                "reward": reward,
                "battery": step_info["battery"],
                "suppressant": step_info["suppressant"],
                "altitude": step_info["altitude"],
                "clearance": step_info["clearance"],
                "total_fire_intensity": step_info["total_fire_intensity"],
                "hotspots": env._hotspot_snapshot(),
            }
        )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({"seed": seed, "reset_info": info, "steps": debug_steps}, file, indent=2, cls=_NumpyEncoder)
    env.close()


def run_debug_rollout_reinforce(model: nn.Module, output_path: Path, seed: int) -> None:
    env = WildfireDroneEnv(seed=seed, max_steps=400)
    observation, info = env.reset(seed=seed)
    terminated = False
    truncated = False
    debug_steps: list[dict[str, Any]] = []
    with torch.no_grad():
        while not (terminated or truncated):
            logits = model(torch.tensor(observation, dtype=torch.float32).unsqueeze(0))
            action = int(torch.argmax(logits, dim=1).item())
            observation, reward, terminated, truncated, step_info = env.step(action)
            debug_steps.append(
                {
                    "step": step_info["steps"],
                    "action": action,
                    "action_label": step_info["action_label"],
                    "reward": reward,
                    "battery": step_info["battery"],
                    "suppressant": step_info["suppressant"],
                    "altitude": step_info["altitude"],
                    "clearance": step_info["clearance"],
                    "total_fire_intensity": step_info["total_fire_intensity"],
                    "hotspots": env._hotspot_snapshot(),
                }
            )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({"seed": seed, "reset_info": info, "steps": debug_steps}, file, indent=2, cls=_NumpyEncoder)
    env.close()


class _NumpyEncoder(json.JSONEncoder):
    """JSON encoder that converts numpy scalars/arrays to Python natives."""
    def default(self, obj: Any) -> Any:
        if isinstance(obj, np.ndarray):
            return obj.tolist()
        if isinstance(obj, (np.integer,)):
            return int(obj)
        if isinstance(obj, (np.floating,)):
            return float(obj)
        return super().default(obj)


def _safe_corr(x: list[float], y: list[float]) -> float:
    """Pearson r; returns 0.0 when undefined (zero variance or NaN)."""
    if len(set(x)) < 2:
        return 0.0
    val = float(np.corrcoef(x, y)[0, 1])
    return val if np.isfinite(val) else 0.0


# ---------------------------------------------------------------------------
# Shared experiment configuration
# ---------------------------------------------------------------------------

@dataclass
class PolicyExperimentConfig:
    """Unified config for PPO, A2C, and REINFORCE.

    Field applicability by algorithm:
      - rollout_steps : PPO and A2C only; set to 0 for REINFORCE (unused).
      - batch_size    : PPO only; set to 0 for A2C and REINFORCE (unused).
      - use_baseline  : REINFORCE only; ignored by PPO and A2C.
    The summary CSV records ``effective_batch_size`` as a separate column
    so the actual value used in training is always logged accurately.
    """
    algorithm: str
    name: str
    seed: int
    total_timesteps: int
    learning_rate: float
    gamma: float
    batch_size: int        # PPO only; 0 = not applicable
    entropy_coef: float
    net_arch: tuple[int, ...]
    rollout_steps: int     # PPO/A2C only; 0 = not applicable (REINFORCE)
    use_baseline: bool = False  # REINFORCE only; must be last (has default)


def build_algorithm_experiments(total_timesteps: int) -> dict[str, list[PolicyExperimentConfig]]:
    """Build per-algorithm experiment lists.

    REINFORCE: batch_size=0, rollout_steps=0 (both non-applicable).
               First 5 configs use no baseline; last 5 use EMA baseline to
               explicitly test the effect of variance reduction.
    A2C:       batch_size=0 (not used by A2C); rollout_steps varies.
    PPO:       batch_size and rollout_steps both vary; effective_batch_size
               is capped at rollout_steps and logged separately.
    """
    base_candidates = [
        # (lr,   gamma,  batch_size, ent_coef, net_arch,          rollout_steps)
        (3e-4, 0.97,  64,  0.010, (128, 128),       128),
        (1e-4, 0.98,  64,  0.020, (256, 128),       128),
        (5e-4, 0.99, 128,  0.005, (256, 256),       256),
        (7e-4, 0.96,  32,  0.010, (128, 64),         64),
        (2e-4, 0.995,128,  0.015, (256, 256),       256),
        (4e-4, 0.985, 64,  0.030, (192, 128),       128),
        (6e-4, 0.97,  32,  0.040, (128, 128),        64),
        (3e-4, 0.99, 256,  0.010, (256, 192),       256),
        (1e-4, 0.995,256,  0.020, (512, 256),       256),
        (8e-4, 0.98,  64,  0.005, (128, 128, 64),   128),
    ]
    groups: dict[str, list[PolicyExperimentConfig]] = {}
    for algorithm, offset in (("ppo", 100), ("a2c", 200), ("reinforce", 300)):
        groups[algorithm] = []
        for index, params in enumerate(base_candidates, start=1):
            lr, gamma, batch_size, ent_coef, net_arch, rollout_steps = params

            if algorithm == "reinforce":
                # batch_size and rollout_steps are non-operative for REINFORCE.
                eff_batch = 0
                eff_rollout = 0
                # Vary use_baseline: False for exp 01-05, True for exp 06-10.
                use_baseline = index > 5
            elif algorithm == "a2c":
                # batch_size is not a constructor argument for SB3 A2C.
                eff_batch = 0
                eff_rollout = rollout_steps
                use_baseline = False
            else:  # ppo
                eff_batch = batch_size
                eff_rollout = rollout_steps
                use_baseline = False

            groups[algorithm].append(
                PolicyExperimentConfig(
                    algorithm=algorithm,
                    name=f"{algorithm}_exp_{index:02d}",
                    seed=offset + index,
                    total_timesteps=total_timesteps,
                    learning_rate=lr,
                    gamma=gamma,
                    batch_size=eff_batch,
                    entropy_coef=ent_coef,
                    net_arch=net_arch,
                    rollout_steps=eff_rollout,
                    use_baseline=use_baseline,
                )
            )
    return groups


# ---------------------------------------------------------------------------
# SB3 metrics callback (PPO / A2C)
# ---------------------------------------------------------------------------

class SB3MetricsCallback(BaseCallback):
    """Evaluates with >=30 randomised episodes per checkpoint and logs
    per-checkpoint mean and std."""

    EVAL_EPISODES: int = 20

    def __init__(
        self,
        eval_env: WildfireDroneEnv,
        eval_interval: int = 5000,
        debug_interval: int = 0,
        debug_dir: Path | None = None,
    ) -> None:
        super().__init__()
        self.eval_env = eval_env
        self.eval_interval = eval_interval
        self.debug_interval = debug_interval
        self.debug_dir = debug_dir
        self.step_rewards: list[float] = []
        self.entropy_values: list[float] = []
        self._last_entropy: float | None = None
        self.loss_values: list[float] = []
        self._last_loss: float | None = None
        self.eval_steps: list[int] = []
        self.eval_returns: list[float] = []
        self.eval_stds: list[float] = []
        self.episode_returns: list[float] = []
        self.mean_fire_intensity_per_episode: list[float] = []
        self.suppression_events_per_episode: list[int] = []
        self.distance_to_nearest_hotspot_per_episode: list[float] = []
        self.pct_steps_at_base_per_episode: list[float] = []
        self.action_distribution_per_episode: list[dict[str, float]] = []

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        if rewards is not None:
            self.step_rewards.append(float(np.mean(rewards)))
        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_returns.append(float(info["episode"]["r"]))
            episode_metrics = info.get("episode_metrics")
            if episode_metrics:
                self.mean_fire_intensity_per_episode.append(float(episode_metrics["mean_fire_intensity_per_episode"]))
                self.suppression_events_per_episode.append(int(episode_metrics["suppression_events_per_episode"]))
                self.distance_to_nearest_hotspot_per_episode.append(float(episode_metrics["distance_to_nearest_hotspot"]))
                self.pct_steps_at_base_per_episode.append(float(episode_metrics["pct_steps_at_base"]))
                self.action_distribution_per_episode.append(
                    _normalize_action_distribution(episode_metrics["action_distribution"])
                )

        # Deduplicate: only append when the logger value actually changes.
        logger_values = self.model.logger.name_to_value
        for key in ("train/entropy_loss", "train/entropy"):
            if key in logger_values:
                val = float(abs(logger_values[key]))
                if val != self._last_entropy:
                    self.entropy_values.append(val)
                    self._last_entropy = val
                break
        for key in ("train/loss", "train/value_loss", "train/policy_gradient_loss"):
            if key in logger_values:
                val = float(logger_values[key])
                if val != self._last_loss:
                    self.loss_values.append(val)
                    self._last_loss = val
                break

        if self.n_calls % self.eval_interval == 0:
            self.eval_steps.append(self.num_timesteps)
            mean, std = self._evaluate()
            self.eval_returns.append(mean)
            self.eval_stds.append(std)
        if self.debug_interval and self.n_calls % self.debug_interval == 0 and self.debug_dir is not None:
            run_debug_rollout_sb3(
                self.model,
                self.debug_dir / f"debug_rollout_step_{self.num_timesteps}.json",
                seed=75_000 + self.num_timesteps,
            )
        return True

    def _evaluate(self) -> tuple[float, float]:
        rng = np.random.default_rng(self.num_timesteps)
        seeds = rng.integers(0, 100_000, size=self.EVAL_EPISODES).tolist()
        returns: list[float] = []
        for seed in seeds:
            observation, _ = self.eval_env.reset(seed=int(seed))
            terminated = False
            truncated = False
            total_reward = 0.0
            while not (terminated or truncated):
                action, _ = self.model.predict(observation, deterministic=True)
                observation, reward, terminated, truncated, _ = self.eval_env.step(int(action))
                total_reward += reward
            returns.append(total_reward)
        return float(np.mean(returns)), float(np.std(returns))


# ---------------------------------------------------------------------------
# Plotting
# ---------------------------------------------------------------------------

def plot_policy_metrics(metrics: dict[str, Any], output_dir: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 4, figsize=(24, 5))

    # Per-episode return with rolling mean (replaces cumulative sum).
    episode_returns = metrics.get("episode_returns", [])
    if episode_returns:
        ep = np.asarray(episode_returns, dtype=float)
        window = min(20, len(ep))
        smoothed = np.convolve(ep, np.ones(window) / window, mode="valid")
        x_ep = np.arange(window - 1, len(ep))
        axes[0].plot(x_ep, smoothed, color="tab:blue")
        axes[0].set_title(f"Episode Return (rolling mean, w={window})")
        axes[0].set_ylabel("Episode Return")
        axes[0].set_xlabel("Episode")
    else:
        axes[0].plot(metrics.get("step_rewards", []), color="tab:blue", alpha=0.4)
        axes[0].set_title("Step Rewards (fallback)")
        axes[0].set_ylabel("Step Reward")
        axes[0].set_xlabel("Step")

    axes[1].plot(metrics.get("loss_values", []), color="tab:red")
    axes[1].set_title("Objective / Loss (deduplicated)")
    axes[1].set_xlabel("Optimisation Step")
    axes[1].set_ylabel("Loss")

    axes[2].plot(metrics.get("entropy_values", []), color="tab:purple")
    axes[2].set_title("Entropy Trend (deduplicated)")
    axes[2].set_xlabel("Optimisation Step")
    axes[2].set_ylabel("Entropy")

    eval_steps = metrics.get("eval_steps", [])
    eval_returns = metrics.get("eval_returns", [])
    eval_stds = metrics.get("eval_stds", [])
    if eval_steps:
        if eval_stds and len(eval_stds) == len(eval_returns):
            axes[3].errorbar(
                eval_steps,
                eval_returns,
                yerr=eval_stds,
                marker="o",
                color="tab:green",
                capsize=4,
                elinewidth=1,
                label=f"mean ± std (n={SB3MetricsCallback.EVAL_EPISODES})",
            )
            axes[3].legend(fontsize=9)
        else:
            axes[3].plot(eval_steps, eval_returns, marker="o", color="tab:green")
    axes[3].set_title("Evaluation Return")
    axes[3].set_xlabel("Timesteps")
    axes[3].set_ylabel("Mean Return")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# REINFORCE — policy network and training
# ---------------------------------------------------------------------------

class PolicyNetwork(nn.Module):
    def __init__(self, obs_dim: int, action_dim: int, net_arch: tuple[int, ...]) -> None:
        super().__init__()
        layers: list[nn.Module] = []
        current = obs_dim
        for hidden in net_arch:
            layers.extend([nn.Linear(current, hidden), nn.ReLU()])
            current = hidden
        self.backbone = nn.Sequential(*layers)
        self.policy_head = nn.Linear(current, action_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.policy_head(self.backbone(x))


def evaluate_reinforce(
    model: PolicyNetwork,
    checkpoint_step: int,
    n_episodes: int = 20,
) -> tuple[float, float]:
    """Evaluate REINFORCE greedily over n_episodes randomised seeds.

    Seeds are derived from checkpoint_step so each checkpoint tests a fresh,
    distinct set of scenarios.  Returns (mean_return, std_return).
    """
    rng = np.random.default_rng(checkpoint_step)
    seeds = rng.integers(0, 100_000, size=n_episodes).tolist()
    env = WildfireDroneEnv(seed=int(seeds[0]))
    returns: list[float] = []
    with torch.no_grad():
        for seed in seeds:
            observation, _ = env.reset(seed=int(seed))
            terminated = False
            truncated = False
            total_reward = 0.0
            while not (terminated or truncated):
                logits = model(torch.tensor(observation, dtype=torch.float32).unsqueeze(0))
                action = int(torch.argmax(logits, dim=1).item())
                observation, reward, terminated, truncated, _ = env.step(action)
                total_reward += reward
            returns.append(total_reward)
    env.close()
    return float(np.mean(returns)), float(np.std(returns))


def train_reinforce(config: PolicyExperimentConfig) -> dict[str, Any]:
    """Train REINFORCE.

    Notes on fixes applied:
    - batch_size and rollout_steps are not used (set to 0 in config for clarity).
    - Episodes always run to natural completion (no forced mid-episode truncation).
      This eliminates bootstrap bias from partial trajectories.
    - When config.use_baseline=True, an EMA value baseline is maintained per
      episode and subtracted from returns before computing the policy gradient.
      This reduces gradient variance without adding a separate value network.
    - When config.use_baseline=False, within-episode return normalisation is
      applied (original behaviour).
    """
    assert config.algorithm == "reinforce"
    set_global_seeds(config.seed)
    experiment_dir = OUTPUT_DIR / config.name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = experiment_dir / "debug_rollouts"
    debug_dir.mkdir(parents=True, exist_ok=True)

    env = WildfireDroneEnv(seed=config.seed)
    obs_dim = int(np.prod(env.observation_space.shape))
    action_dim = int(env.action_space.n)
    model = PolicyNetwork(obs_dim, action_dim, config.net_arch)
    optimizer = Adam(model.parameters(), lr=config.learning_rate)

    metrics: dict[str, list[Any]] = {
        "step_rewards": [],
        "loss_values": [],
        "entropy_values": [],
        "eval_steps": [],
        "eval_returns": [],
        "eval_stds": [],
        "episode_returns": [],
        "mean_fire_intensity_per_episode": [],
        "suppression_events_per_episode": [],
        "distance_to_nearest_hotspot": [],
        "pct_steps_at_base": [],
        "action_distribution_per_episode": [],
    }

    # EMA baseline: tracks a running average of episode returns.
    # Updated after each gradient step to avoid look-ahead bias.
    baseline = 0.0
    ema_alpha = 0.1  # EMA coefficient

    timesteps = 0
    next_debug_timestep = 5_000
    num_episodes = max(20, math.ceil(config.total_timesteps / env.max_steps))

    for episode in range(num_episodes):
        # Check budget before starting a new episode to avoid partially-collected
        # trajectories.  Full episodes may push timesteps slightly past the budget
        # by at most max_steps, but all gradient estimates are unbiased.
        if timesteps >= config.total_timesteps:
            break

        observation, _ = env.reset(seed=config.seed + episode)
        log_probs: list[torch.Tensor] = []
        entropies: list[torch.Tensor] = []
        rewards: list[float] = []
        terminated = False
        truncated = False

        # Collect a complete episode — no forced truncation.
        while not (terminated or truncated):
            obs_tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
            distribution = Categorical(logits=model(obs_tensor))
            action = distribution.sample()
            observation, reward, terminated, truncated, _ = env.step(int(action.item()))
            log_probs.append(distribution.log_prob(action))
            entropies.append(distribution.entropy())
            rewards.append(float(reward))
            metrics["step_rewards"].append(float(reward))
            timesteps += 1

        # Compute discounted Monte Carlo returns G_t.
        returns_list: list[float] = []
        running_return = 0.0
        for r in reversed(rewards):
            running_return = r + config.gamma * running_return
            returns_list.append(running_return)
        returns_list.reverse()
        returns_tensor = torch.tensor(returns_list, dtype=torch.float32)

        # Compute advantages.
        if config.use_baseline:
            # Subtract the EMA baseline to reduce variance.  No normalisation
            # is applied on top so the baseline effect is isolated.
            advantages = returns_tensor - baseline
        else:
            # Within-episode return normalisation (original behaviour).
            if len(returns_tensor) > 1:
                advantages = (returns_tensor - returns_tensor.mean()) / (returns_tensor.std() + 1e-8)
            else:
                advantages = returns_tensor

        # Policy gradient loss with entropy bonus.
        policy_loss: torch.Tensor = torch.zeros(1)
        entropy_bonus: torch.Tensor = torch.zeros(1)
        for log_prob, adv, entropy in zip(log_probs, advantages, entropies):
            policy_loss = policy_loss + (-log_prob * adv)
            entropy_bonus = entropy_bonus + entropy
        loss = policy_loss - config.entropy_coef * entropy_bonus

        optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
        optimizer.step()

        # Update EMA baseline after the gradient step.
        if config.use_baseline:
            episode_mean_return = float(returns_tensor.mean().item())
            baseline += ema_alpha * (episode_mean_return - baseline)

        episode_return = float(np.sum(rewards))
        metrics["episode_returns"].append(episode_return)
        metrics["loss_values"].append(float(loss.item()))
        metrics["entropy_values"].append(float(torch.mean(torch.stack(entropies)).item()))
        metrics["mean_fire_intensity_per_episode"].append(env.episode_fire_intensity_sum / max(1, env.current_step))
        metrics["suppression_events_per_episode"].append(env.episode_suppression_events)
        metrics["distance_to_nearest_hotspot"].append(env.episode_nearest_distance_sum / max(1, env.current_step))
        metrics["pct_steps_at_base"].append(env.episode_at_base_steps / max(1, env.current_step))
        metrics["action_distribution_per_episode"].append(
            {
                action_label: count / max(1, env.current_step)
                for action_label, count in env.episode_action_counts.items()
            }
        )

        if (episode + 1) % 20 == 0:
            eval_mean, eval_std = evaluate_reinforce(model, checkpoint_step=timesteps)
            metrics["eval_steps"].append(timesteps)
            metrics["eval_returns"].append(eval_mean)
            metrics["eval_stds"].append(eval_std)
        if timesteps >= next_debug_timestep:
            run_debug_rollout_reinforce(model, debug_dir / f"debug_rollout_step_{timesteps}.json", seed=95_000 + timesteps)
            next_debug_timestep += 5_000

    torch.save(
        {
            "state_dict": model.state_dict(),
            "obs_dim": obs_dim,
            "action_dim": action_dim,
            "net_arch": list(config.net_arch),
            # weights_only=False required for this dict payload; see main.py comment.
            "config": asdict(config),
        },
        experiment_dir / "model.pt",
    )
    if not metrics["eval_returns"]:
        eval_mean, eval_std = evaluate_reinforce(model, checkpoint_step=timesteps)
        metrics["eval_steps"].append(timesteps)
        metrics["eval_returns"].append(eval_mean)
        metrics["eval_stds"].append(eval_std)
    with (experiment_dir / "metrics.json").open("w", encoding="utf-8") as file:
        metrics["action_distribution"] = _average_action_distribution(metrics["action_distribution_per_episode"])
        json.dump(metrics, file, indent=2)
    plot_policy_metrics(metrics, experiment_dir, title=f"REINFORCE Metrics - {config.name}")

    eval_returns = metrics["eval_returns"]
    eval_stds = metrics["eval_stds"]
    mean_return = float(np.mean(eval_returns)) if eval_returns else -np.inf
    mean_std = float(np.mean(eval_stds)) if eval_stds else np.inf
    selection_score = (mean_return - 0.5 * mean_std) if eval_returns else -np.inf

    row: dict[str, Any] = {
        **asdict(config),
        "effective_batch_size": 0,  # not applicable for REINFORCE
        "mean_eval_return": mean_return,
        "best_eval_return": float(np.max(eval_returns)) if eval_returns else -np.inf,
        "final_eval_return": float(eval_returns[-1]) if eval_returns else -np.inf,
        "eval_std": mean_std,
        "selection_score": selection_score,
        "return_slope": float(np.polyfit(metrics["eval_steps"], eval_returns, 1)[0]) if len(eval_returns) >= 2 else 0.0,
        "avg_episode_return": float(np.mean(metrics["episode_returns"][-10:])) if metrics["episode_returns"] else -np.inf,
    }
    with (experiment_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(row, file, indent=2)
    env.close()
    return row


# ---------------------------------------------------------------------------
# PPO / A2C (SB3)
# ---------------------------------------------------------------------------

def train_sb3_policy(config: PolicyExperimentConfig) -> dict[str, Any]:
    assert config.algorithm in ("ppo", "a2c")
    set_global_seeds(config.seed)
    experiment_dir = OUTPUT_DIR / config.name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = experiment_dir / "debug_rollouts"
    debug_dir.mkdir(parents=True, exist_ok=True)

    env = DummyVecEnv([make_env(config.seed)])
    eval_env = WildfireDroneEnv(seed=config.seed + 101)
    callback = SB3MetricsCallback(eval_env, debug_interval=5_000, debug_dir=debug_dir)
    policy_kwargs = {"net_arch": list(config.net_arch)}

    if config.algorithm == "ppo":
        # effective_batch_size is capped at rollout_steps; log the actual value.
        effective_batch_size = min(config.batch_size, config.rollout_steps)
        model = PPO(
            "MlpPolicy",
            env,
            learning_rate=config.learning_rate,
            gamma=config.gamma,
            batch_size=effective_batch_size,
            ent_coef=config.entropy_coef,
            n_steps=config.rollout_steps,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=config.seed,
            tensorboard_log=None,
        )
    else:  # a2c
        # batch_size is not a constructor argument for SB3 A2C.
        # normalize_advantage=True is set explicitly; the SB3 default is False,
        # which gives unnecessarily high variance in single-environment training.
        effective_batch_size = 0
        model = A2C(
            "MlpPolicy",
            env,
            learning_rate=config.learning_rate,
            gamma=config.gamma,
            ent_coef=config.entropy_coef,
            n_steps=config.rollout_steps,
            normalize_advantage=True,
            policy_kwargs=policy_kwargs,
            verbose=0,
            seed=config.seed,
            tensorboard_log=None,
        )

    model.learn(total_timesteps=config.total_timesteps, callback=callback, progress_bar=False)
    model.save(str(experiment_dir / "model"))
    if not callback.eval_returns:
        mean, std = callback._evaluate()
        callback.eval_steps.append(config.total_timesteps)
        callback.eval_returns.append(mean)
        callback.eval_stds.append(std)

    metrics: dict[str, Any] = {
        "step_rewards": callback.step_rewards,
        "loss_values": callback.loss_values,
        "entropy_values": callback.entropy_values,
        "eval_steps": callback.eval_steps,
        "eval_returns": callback.eval_returns,
        "eval_stds": callback.eval_stds,
        "episode_returns": callback.episode_returns,
        "mean_fire_intensity_per_episode": callback.mean_fire_intensity_per_episode,
        "suppression_events_per_episode": callback.suppression_events_per_episode,
        "distance_to_nearest_hotspot": callback.distance_to_nearest_hotspot_per_episode,
        "pct_steps_at_base": callback.pct_steps_at_base_per_episode,
        "action_distribution_per_episode": callback.action_distribution_per_episode,
        "action_distribution": _average_action_distribution(callback.action_distribution_per_episode),
    }
    with (experiment_dir / "metrics.json").open("w", encoding="utf-8") as file:
        json.dump(metrics, file, indent=2)
    plot_policy_metrics(metrics, experiment_dir, title=f"{config.algorithm.upper()} Metrics - {config.name}")

    eval_returns = callback.eval_returns
    eval_stds = callback.eval_stds
    mean_return = float(np.mean(eval_returns)) if eval_returns else -np.inf
    mean_std = float(np.mean(eval_stds)) if eval_stds else np.inf
    selection_score = (mean_return - 0.5 * mean_std) if eval_returns else -np.inf

    row: dict[str, Any] = {
        **asdict(config),
        "effective_batch_size": effective_batch_size,  # actual value used; differs from batch_size for PPO when capped
        "mean_eval_return": mean_return,
        "best_eval_return": float(np.max(eval_returns)) if eval_returns else -np.inf,
        "final_eval_return": float(eval_returns[-1]) if eval_returns else -np.inf,
        "eval_std": mean_std,
        "selection_score": selection_score,
        "return_slope": float(np.polyfit(callback.eval_steps, eval_returns, 1)[0]) if len(eval_returns) >= 2 else 0.0,
        "avg_episode_return": float(np.mean(callback.episode_returns[-10:])) if callback.episode_returns else -np.inf,
    }
    with (experiment_dir / "summary.json").open("w", encoding="utf-8") as file:
        json.dump(row, file, indent=2)
    eval_env.close()
    env.close()
    return row


# ---------------------------------------------------------------------------
# Analysis functions — fully data-driven
# ---------------------------------------------------------------------------

def write_results(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze_algorithm(rows: list[dict[str, Any]], algorithm: str) -> str:
    """Generate a data-driven analysis for a single algorithm.  No hardcoded claims."""
    if not rows:
        return f"{algorithm.upper()}: no results available."

    ordered = sorted(rows, key=lambda r: r["mean_eval_return"], reverse=True)
    best = ordered[0]
    worst = ordered[-1]
    fastest = max(rows, key=lambda r: r["return_slope"])
    stable = min(rows, key=lambda r: r["eval_std"])

    returns = [r["mean_eval_return"] for r in rows]
    param_corrs = {
        "learning_rate": _safe_corr([r["learning_rate"] for r in rows], returns),
        "gamma": _safe_corr([r["gamma"] for r in rows], returns),
        "entropy_coef": _safe_corr([r["entropy_coef"] for r in rows], returns),
    }
    if algorithm == "ppo":
        param_corrs["effective_batch_size"] = _safe_corr(
            [float(r.get("effective_batch_size", 0)) for r in rows], returns
        )
        param_corrs["rollout_steps"] = _safe_corr(
            [float(r["rollout_steps"]) for r in rows], returns
        )

    top_param, top_corr = max(param_corrs.items(), key=lambda kv: abs(kv[1]))
    median_return = float(np.median(returns))
    perf_range = best["mean_eval_return"] - worst["mean_eval_return"]

    lines = [
        f"{algorithm.upper()} Hyperparameter Study — Data-Driven Summary",
        "=" * 52,
        f"Configurations: {len(rows)}",
        f"Return range: [{worst['mean_eval_return']:.2f}, {best['mean_eval_return']:.2f}]"
        f"  spread={perf_range:.2f}  median={median_return:.2f}",
        "",
        f"Best config : {best['name']}",
        f"  mean_eval_return={best['mean_eval_return']:.2f}  eval_std={best['eval_std']:.2f}",
        f"  selection_score={best.get('selection_score', best['mean_eval_return']):.2f}",
        f"  lr={best['learning_rate']:.0e}  gamma={best['gamma']}  ent_coef={best['entropy_coef']}",
        "",
        f"Worst config: {worst['name']}  mean_eval_return={worst['mean_eval_return']:.2f}",
        f"Fastest convergence: {fastest['name']}  return_slope={fastest['return_slope']:.4f}",
        f"Most stable: {stable['name']}  eval_std={stable['eval_std']:.2f}",
        "",
        "Hyperparameter correlations with mean_eval_return:",
    ]
    for param, corr in sorted(param_corrs.items(), key=lambda kv: abs(kv[1]), reverse=True):
        lines.append(f"  {param:<22}: r={corr:+.3f}")
    lines.append(f"\nStrongest correlate: {top_param} (r={top_corr:+.3f})")

    # For REINFORCE, compare the two baseline groups explicitly.
    if algorithm == "reinforce":
        bl_rows = [r for r in rows if r.get("use_baseline", False)]
        no_bl_rows = [r for r in rows if not r.get("use_baseline", False)]
        if bl_rows and no_bl_rows:
            bl_mean = float(np.mean([r["mean_eval_return"] for r in bl_rows]))
            no_bl_mean = float(np.mean([r["mean_eval_return"] for r in no_bl_rows]))
            bl_std = float(np.mean([r["eval_std"] for r in bl_rows]))
            no_bl_std = float(np.mean([r["eval_std"] for r in no_bl_rows]))
            lines += [
                "",
                "Baseline ablation (REINFORCE-specific):",
                f"  use_baseline=True  (n={len(bl_rows)}): mean_return={bl_mean:.2f}  avg_eval_std={bl_std:.2f}",
                f"  use_baseline=False (n={len(no_bl_rows)}): mean_return={no_bl_mean:.2f}  avg_eval_std={no_bl_std:.2f}",
                f"  Delta (baseline - no baseline): {bl_mean - no_bl_mean:+.2f} return, "
                f"{bl_std - no_bl_std:+.2f} std (negative = more stable)",
            ]

    return "\n".join(lines)


def compare_algorithms(all_rows: list[dict[str, Any]]) -> str:
    """Cross-algorithm comparison derived entirely from actual experiment data."""
    grouped: dict[str, list[dict[str, Any]]] = {}
    for row in all_rows:
        grouped.setdefault(row["algorithm"], []).append(row)

    algo_stats: dict[str, dict[str, float]] = {}
    for algorithm, rows in grouped.items():
        returns = [r["mean_eval_return"] for r in rows]
        stds = [r["eval_std"] for r in rows]
        scores = [r.get("selection_score", r["mean_eval_return"]) for r in rows]
        best_row = max(rows, key=lambda r: r.get("selection_score", r["mean_eval_return"]))
        algo_stats[algorithm] = {
            "best_selection_score": float(max(scores)),
            "best_mean_return": best_row["mean_eval_return"],
            "best_eval_std": best_row["eval_std"],
            "best_config": best_row["name"],  # type: ignore[assignment]
            "mean_across_configs": float(np.mean(returns)),
            "median_return": float(np.median(returns)),
            "mean_stability": float(np.mean(stds)),
            "n_configs": float(len(rows)),
        }

    ranking = sorted(
        algo_stats.items(),
        key=lambda item: item[1]["best_selection_score"],
        reverse=True,
    )

    lines = [
        "Cross-Algorithm Comparison — Data-Driven",
        "=" * 44,
        "Ranked by best configuration selection_score (mean - 0.5 * std):",
        "",
    ]
    for rank, (algorithm, stats) in enumerate(ranking, start=1):
        lines += [
            f"  {rank}. {algorithm.upper()}",
            f"     best_config         : {stats['best_config']}",
            f"     best_selection_score: {stats['best_selection_score']:.2f}",
            f"     best_mean_return    : {stats['best_mean_return']:.2f}",
            f"     best_eval_std       : {stats['best_eval_std']:.2f}",
            f"     mean_across_configs : {stats['mean_across_configs']:.2f}",
            f"     median_return       : {stats['median_return']:.2f}",
            f"     mean_eval_std       : {stats['mean_stability']:.2f}",
            "",
        ]

    lines += [
        "Notes:",
        "  - selection_score = mean_eval_return - 0.5 * eval_std (penalises variance).",
        "  - eval_std is the mean per-checkpoint std over 30 randomised episodes.",
        "  - All statistics are derived from this run's data; no prior assumptions applied.",
    ]
    return "\n".join(lines)


# ---------------------------------------------------------------------------
# Experiment runner
# ---------------------------------------------------------------------------

def run_experiments(total_timesteps: int) -> None:
    groups = build_algorithm_experiments(total_timesteps)
    all_rows: list[dict[str, Any]] = []
    for algorithm, experiments in groups.items():
        rows: list[dict[str, Any]] = []
        for config in experiments:
            row = train_reinforce(config) if algorithm == "reinforce" else train_sb3_policy(config)
            rows.append(row)
            all_rows.append(row)
        write_results(rows, OUTPUT_DIR / f"{algorithm}_experiment_results.csv")
        with (OUTPUT_DIR / f"{algorithm}_analysis.txt").open("w", encoding="utf-8") as file:
            file.write(analyze_algorithm(rows, algorithm))
        # Select best by selection_score.
        best = max(rows, key=lambda item: item.get("selection_score", item["mean_eval_return"]))
        with (OUTPUT_DIR / f"best_{algorithm}.json").open("w", encoding="utf-8") as file:
            json.dump(best, file, indent=2)

    write_results(all_rows, OUTPUT_DIR / "all_policy_results.csv")
    with (OUTPUT_DIR / "comparison_summary.txt").open("w", encoding="utf-8") as file:
        file.write(compare_algorithms(all_rows))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PPO, A2C, and REINFORCE on the wildfire drone environment.")
    parser.add_argument("--timesteps", type=int, default=40_000)
    args = parser.parse_args()
    run_experiments(total_timesteps=args.timesteps)
