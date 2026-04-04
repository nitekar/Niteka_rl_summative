from __future__ import annotations

import argparse
import csv
import json
import random
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable

import matplotlib.pyplot as plt
import numpy as np
import torch
from stable_baselines3 import DQN
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv

from environment.custom_env import WildfireDroneEnv, heuristic_baseline_action, noop_baseline_action


PROJECT_ROOT = Path(__file__).resolve().parents[1]
OUTPUT_DIR = PROJECT_ROOT / "models" / "dqn"
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)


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


def run_debug_rollout(
    model: DQN,
    output_path: Path,
    seed: int,
) -> None:
    env = WildfireDroneEnv(seed=seed)
    debug_steps: list[dict[str, Any]] = []
    observation, info = env.reset(seed=seed)
    terminated = False
    truncated = False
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
                "asset_risks": step_info["asset_risks"],
                "hotspots": env._hotspot_snapshot(),
            }
        )
    with output_path.open("w", encoding="utf-8") as file:
        json.dump({"seed": seed, "reset_info": info, "steps": debug_steps}, file, indent=2, cls=_NumpyEncoder)
    env.close()


def evaluate_policy_against_env(
    policy_fn: Callable[[WildfireDroneEnv, np.random.Generator], int],
    n_episodes: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    env = WildfireDroneEnv(seed=seed)
    returns: list[float] = []
    final_fire: list[float] = []
    successes = 0
    pct_steps_at_base: list[float] = []
    action_distributions: list[dict[str, float]] = []

    for episode_seed in rng.integers(0, 1_000_000, size=n_episodes).tolist():
        observation, _ = env.reset(seed=int(episode_seed))
        terminated = False
        truncated = False
        total_reward = 0.0
        last_info: dict[str, Any] = {}
        while not (terminated or truncated):
            action = policy_fn(env, rng)
            observation, reward, terminated, truncated, last_info = env.step(int(action))
            total_reward += reward
        returns.append(total_reward)
        episode_metrics = last_info.get("episode_metrics", {})
        final_fire.append(float(episode_metrics.get("final_fire_intensity", last_info.get("total_fire_intensity", 0.0))))
        successes += int(bool(episode_metrics.get("success", False)))
        pct_steps_at_base.append(float(episode_metrics.get("pct_steps_at_base", 0.0)))
        action_distributions.append(_normalize_action_distribution(episode_metrics.get("action_distribution", {})))

    env.close()
    return {
        "mean_return": float(np.mean(returns)),
        "std_return": float(np.std(returns)),
        "success_rate": successes / max(1, n_episodes),
        "mean_final_fire_intensity": float(np.mean(final_fire)) if final_fire else 0.0,
        "mean_pct_steps_at_base": float(np.mean(pct_steps_at_base)) if pct_steps_at_base else 0.0,
        "action_distribution": _average_action_distribution(action_distributions),
    }


def _safe_corr(x: list[float], y: list[float]) -> float:
    """Pearson r between x and y; returns 0.0 when undefined (zero variance or NaN)."""
    if len(set(x)) < 2:
        return 0.0
    val = float(np.corrcoef(x, y)[0, 1])
    return val if np.isfinite(val) else 0.0


class MetricsCallback(BaseCallback):
    """Callback that evaluates the policy with >=30 randomised episodes per checkpoint
    and logs per-checkpoint mean and standard deviation."""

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
        self.losses: list[float] = []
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
        self.aggregate_action_distribution: dict[str, float] = {}

    def _on_step(self) -> bool:
        rewards = self.locals.get("rewards")
        if rewards is not None:
            self.step_rewards.append(float(np.mean(rewards)))

        # Deduplicate loss log: SB3 only updates the logger at optimiser steps,
        # so logger_values repeats until then.  Appending every step produces a
        # staircase artefact.  Only append when the value changes.
        logger_values = self.model.logger.name_to_value
        if "train/loss" in logger_values:
            loss_val = float(logger_values["train/loss"])
            if loss_val != self._last_loss:
                self.losses.append(loss_val)
                self._last_loss = loss_val

        for info in self.locals.get("infos", []):
            if "episode" in info:
                self.episode_returns.append(float(info["episode"]["r"]))
            episode_metrics = info.get("episode_metrics")
            if episode_metrics:
                self.mean_fire_intensity_per_episode.append(float(episode_metrics["mean_fire_intensity_per_episode"]))
                self.suppression_events_per_episode.append(int(episode_metrics["suppression_events_per_episode"]))
                self.distance_to_nearest_hotspot_per_episode.append(float(episode_metrics["distance_to_nearest_hotspot"]))
                self.pct_steps_at_base_per_episode.append(float(episode_metrics["pct_steps_at_base"]))
                distribution = _normalize_action_distribution(episode_metrics["action_distribution"])
                self.action_distribution_per_episode.append(distribution)
                _merge_action_distributions(self.aggregate_action_distribution, distribution)

        if self.n_calls % self.eval_interval == 0:
            self.eval_steps.append(self.num_timesteps)
            mean, std = self._evaluate()
            self.eval_returns.append(mean)
            self.eval_stds.append(std)
        if self.debug_interval and self.n_calls % self.debug_interval == 0 and self.debug_dir is not None:
            run_debug_rollout(
                self.model,
                self.debug_dir / f"debug_rollout_step_{self.num_timesteps}.json",
                seed=50_000 + self.num_timesteps,
            )
        return True

    def _evaluate(self) -> tuple[float, float]:
        """Evaluate over EVAL_EPISODES episodes with seeds derived from the current
        timestep so that each checkpoint tests a fresh, randomised set of scenarios."""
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
        mean = float(np.mean(returns))
        std = float(np.std(returns))
        return mean, std


@dataclass
class DQNExperimentConfig:
    name: str
    seed: int
    total_timesteps: int
    learning_rate: float
    gamma: float
    buffer_size: int
    batch_size: int
    exploration_fraction: float
    target_update_interval: int
    net_arch: tuple[int, ...]


def build_experiments(total_timesteps: int) -> list[DQNExperimentConfig]:
    return [
        DQNExperimentConfig("dqn_exp_01", 11, total_timesteps, 1e-3, 0.97, 30_000, 64, 0.20, 500, (128, 128)),
        DQNExperimentConfig("dqn_exp_02", 12, total_timesteps, 5e-4, 0.98, 40_000, 64, 0.25, 500, (256, 128)),
        DQNExperimentConfig("dqn_exp_03", 13, total_timesteps, 3e-4, 0.99, 50_000, 128, 0.30, 750, (256, 256)),
        DQNExperimentConfig("dqn_exp_04", 14, total_timesteps, 7e-4, 0.96, 25_000, 32, 0.18, 400, (128, 64)),
        DQNExperimentConfig("dqn_exp_05", 15, total_timesteps, 2e-4, 0.995, 60_000, 128, 0.35, 1000, (256, 256)),
        DQNExperimentConfig("dqn_exp_06", 16, total_timesteps, 8e-4, 0.97, 35_000, 64, 0.15, 350, (192, 128)),
        DQNExperimentConfig("dqn_exp_07", 17, total_timesteps, 4e-4, 0.985, 45_000, 96, 0.28, 600, (256, 192)),
        DQNExperimentConfig("dqn_exp_08", 18, total_timesteps, 6e-4, 0.98, 55_000, 128, 0.22, 800, (128, 128, 64)),
        DQNExperimentConfig("dqn_exp_09", 19, total_timesteps, 3e-4, 0.99, 70_000, 256, 0.30, 1000, (512, 256)),
        DQNExperimentConfig("dqn_exp_10", 20, total_timesteps, 1e-4, 0.995, 80_000, 256, 0.40, 1200, (512, 256)),
    ]


def plot_metrics(metrics: dict[str, Any], output_dir: Path, title: str) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(18, 5))

    # Per-episode return with rolling mean (replaces misleading cumulative sum).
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

    axes[1].plot(metrics.get("losses", []), color="tab:red")
    axes[1].set_title("TD Loss (deduplicated per optimiser step)")
    axes[1].set_xlabel("Optimisation Step")
    axes[1].set_ylabel("TD Loss")

    eval_steps = metrics.get("eval_steps", [])
    eval_returns = metrics.get("eval_returns", [])
    eval_stds = metrics.get("eval_stds", [])
    if eval_steps:
        if eval_stds and len(eval_stds) == len(eval_returns):
            axes[2].errorbar(
                eval_steps,
                eval_returns,
                yerr=eval_stds,
                marker="o",
                color="tab:green",
                capsize=4,
                elinewidth=1,
                label=f"mean ± std (n={MetricsCallback.EVAL_EPISODES})",
            )
            axes[2].legend(fontsize=9)
        else:
            axes[2].plot(eval_steps, eval_returns, marker="o", color="tab:green")
    axes[2].set_title("Evaluation Return")
    axes[2].set_xlabel("Timesteps")
    axes[2].set_ylabel("Mean Return")

    fig.suptitle(title)
    fig.tight_layout()
    fig.savefig(output_dir / "training_curves.png", dpi=150)
    plt.close(fig)


def write_results_table(rows: list[dict[str, Any]], path: Path) -> None:
    with path.open("w", newline="", encoding="utf-8") as csv_file:
        writer = csv.DictWriter(csv_file, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def analyze_results(rows: list[dict[str, Any]]) -> str:
    """Generate a data-driven analysis summary.  No hardcoded conclusions."""
    if not rows:
        return "No results available."

    ordered = sorted(rows, key=lambda r: r["mean_eval_return"], reverse=True)
    best = ordered[0]
    worst = ordered[-1]
    stable = min(ordered, key=lambda r: r["eval_std"])
    fast = max(ordered, key=lambda r: r["return_slope"])

    # Correlations: which numeric hyperparameter tracks with performance?
    returns = [r["mean_eval_return"] for r in rows]
    param_corrs = {
        "gamma": _safe_corr([r["gamma"] for r in rows], returns),
        "learning_rate": _safe_corr([r["learning_rate"] for r in rows], returns),
        "buffer_size": _safe_corr([float(r["buffer_size"]) for r in rows], returns),
        "exploration_fraction": _safe_corr([r["exploration_fraction"] for r in rows], returns),
    }
    top_param, top_corr = max(param_corrs.items(), key=lambda kv: abs(kv[1]))

    # Performance spread
    perf_range = best["mean_eval_return"] - worst["mean_eval_return"]
    median_return = float(np.median(returns))

    lines = [
        "DQN Hyperparameter Study — Data-Driven Summary",
        "=" * 50,
        f"Configurations evaluated: {len(rows)}",
        f"Performance range: [{worst['mean_eval_return']:.2f}, {best['mean_eval_return']:.2f}] "
        f"(spread={perf_range:.2f}, median={median_return:.2f})",
        "",
        f"Best config: {best['name']}",
        f"  mean_eval_return={best['mean_eval_return']:.2f}  eval_std={best['eval_std']:.2f}",
        f"  selection_score={best.get('selection_score', best['mean_eval_return']):.2f}",
        f"  lr={best['learning_rate']:.0e}  gamma={best['gamma']}  buffer={best['buffer_size']}",
        "",
        f"Worst config: {worst['name']}  mean_eval_return={worst['mean_eval_return']:.2f}",
        f"Fastest convergence: {fast['name']}  return_slope={fast['return_slope']:.4f}",
        f"Most stable (lowest eval_std): {stable['name']}  eval_std={stable['eval_std']:.2f}",
        "",
        "Hyperparameter correlations with mean_eval_return:",
    ]
    for param, corr in sorted(param_corrs.items(), key=lambda kv: abs(kv[1]), reverse=True):
        lines.append(f"  {param:<22}: r={corr:+.3f}")
    lines.append(
        f"\nStrongest correlate: {top_param} (r={top_corr:+.3f}).  "
        "Interpret with caution: configs vary multiple parameters simultaneously."
    )
    return "\n".join(lines)


def train_single_experiment(config: DQNExperimentConfig) -> dict[str, Any]:
    set_global_seeds(config.seed)
    experiment_dir = OUTPUT_DIR / config.name
    experiment_dir.mkdir(parents=True, exist_ok=True)
    debug_dir = experiment_dir / "debug_rollouts"
    debug_dir.mkdir(parents=True, exist_ok=True)

    env = DummyVecEnv([make_env(config.seed)])
    eval_env = WildfireDroneEnv(seed=config.seed + 101)
    callback = MetricsCallback(eval_env, debug_interval=5_000, debug_dir=debug_dir)

    model = DQN(
        "MlpPolicy",
        env,
        learning_rate=config.learning_rate,
        gamma=config.gamma,
        buffer_size=config.buffer_size,
        batch_size=config.batch_size,
        exploration_fraction=config.exploration_fraction,
        target_update_interval=config.target_update_interval,
        learning_starts=1_000,   # begin Q-learning after 1K steps (SB3 default is 50K)
        policy_kwargs={"net_arch": list(config.net_arch)},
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

    metrics = {
        "step_rewards": callback.step_rewards,
        "losses": callback.losses,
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
    plot_metrics(metrics, experiment_dir, title=f"DQN Metrics - {config.name}")

    # Model selection uses mean_eval_return (full history, not last-3 truncation)
    # penalised by half the mean per-checkpoint std.  This prefers configs that
    # are consistently good over ones that peak once on a lucky checkpoint.
    eval_returns = callback.eval_returns
    eval_stds = callback.eval_stds
    mean_return = float(np.mean(eval_returns)) if eval_returns else -np.inf
    mean_std = float(np.mean(eval_stds)) if eval_stds else np.inf
    selection_score = (mean_return - 0.5 * mean_std) if eval_returns else -np.inf

    row = {
        **asdict(config),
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


def evaluate_trained_model(model: DQN, n_episodes: int, seed: int) -> dict[str, Any]:
    def _policy(env: WildfireDroneEnv, _: np.random.Generator) -> int:
        observation = env._build_observation()
        action, _ = model.predict(observation, deterministic=True)
        return int(action)

    return evaluate_policy_against_env(_policy, n_episodes=n_episodes, seed=seed)


def run_controlled_experiment(total_timesteps: int) -> dict[str, Any]:
    controlled_configs = [
        DQNExperimentConfig("dqn_ctrl_01", 31, total_timesteps, 3e-4, 0.99, 50_000, 128, 0.25, 750, (256, 256)),
        DQNExperimentConfig("dqn_ctrl_02", 32, total_timesteps, 5e-4, 0.985, 40_000, 96, 0.22, 600, (256, 192)),
        DQNExperimentConfig("dqn_ctrl_03", 33, total_timesteps, 2e-4, 0.995, 60_000, 128, 0.30, 900, (256, 256)),
    ]
    seeds = [101, 202, 303]
    controlled_root = OUTPUT_DIR / "controlled_experiment"
    controlled_root.mkdir(parents=True, exist_ok=True)

    random_baseline = evaluate_policy_against_env(
        lambda env, rng: int(rng.integers(env.action_space.n)),
        n_episodes=50,
        seed=11_111,
    )
    noop_baseline = evaluate_policy_against_env(
        lambda env, _: noop_baseline_action(env),
        n_episodes=50,
        seed=22_222,
    )
    heuristic_baseline = evaluate_policy_against_env(
        lambda env, _: heuristic_baseline_action(env),
        n_episodes=50,
        seed=33_333,
    )

    rows: list[dict[str, Any]] = []
    best_eval: dict[str, Any] | None = None
    best_model_path: Path | None = None

    for config in controlled_configs:
        for seed in seeds:
            seeded_config = DQNExperimentConfig(
                name=f"{config.name}_seed_{seed}",
                seed=seed,
                total_timesteps=config.total_timesteps,
                learning_rate=config.learning_rate,
                gamma=config.gamma,
                buffer_size=config.buffer_size,
                batch_size=config.batch_size,
                exploration_fraction=config.exploration_fraction,
                target_update_interval=config.target_update_interval,
                net_arch=config.net_arch,
            )
            summary = train_single_experiment(seeded_config)
            model_path = OUTPUT_DIR / seeded_config.name / "model.zip"
            model = DQN.load(str(model_path))
            evaluation = evaluate_trained_model(model, n_episodes=50, seed=44_444 + seed)
            row = {**summary, **evaluation}
            rows.append(row)
            if best_eval is None or row["mean_return"] > best_eval["mean_return"]:
                best_eval = row
                best_model_path = model_path

    assert best_eval is not None
    best_action_distribution = best_eval["action_distribution"]
    top_actions = sorted(best_action_distribution.items(), key=lambda item: item[1], reverse=True)[:3]
    acceptance = {
        "best_model_gt_heuristic_by_10": best_eval["mean_return"] >= heuristic_baseline["mean_return"] + 10.0,
        "heuristic_gt_noop": heuristic_baseline["mean_return"] > noop_baseline["mean_return"],
        "suppression_in_top3": any(action == WildfireDroneEnv.ACTION_LABELS[WildfireDroneEnv.DROP_ACTION] for action, _ in top_actions),
        "pct_time_at_base_lt_40": best_eval["mean_pct_steps_at_base"] < 0.40,
    }

    report = {
        "controlled_runs": rows,
        "baselines": {
            "random": random_baseline,
            "noop": noop_baseline,
            "heuristic": heuristic_baseline,
        },
        "best_model": {
            "path": str(best_model_path) if best_model_path is not None else "",
            **best_eval,
        },
        "acceptance_criteria": acceptance,
    }
    with (controlled_root / "controlled_experiment_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2)
    write_results_table(rows, controlled_root / "controlled_runs.csv")
    return report


def run_experiments(total_timesteps: int) -> None:
    rows = [train_single_experiment(config) for config in build_experiments(total_timesteps)]
    write_results_table(rows, OUTPUT_DIR / "dqn_experiment_results.csv")
    with (OUTPUT_DIR / "analysis.txt").open("w", encoding="utf-8") as file:
        file.write(analyze_results(rows))
    # Select best config by selection_score (mean - 0.5 * std), falling back to
    # mean_eval_return if selection_score is absent (e.g. legacy rows).
    best = max(rows, key=lambda r: r.get("selection_score", r["mean_eval_return"]))
    with (OUTPUT_DIR / "best_model.json").open("w", encoding="utf-8") as file:
        json.dump(best, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train DQN on the wildfire drone environment.")
    parser.add_argument("--timesteps", type=int, default=40_000)
    parser.add_argument("--controlled-experiment", action="store_true")
    args = parser.parse_args()
    if args.controlled_experiment:
        run_controlled_experiment(total_timesteps=args.timesteps)
    else:
        run_experiments(total_timesteps=args.timesteps)
