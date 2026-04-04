"""generate_plots.py — Post-training comparison plots for the report.

Run after all training is complete:
    python generate_plots.py

Produces:
    figures/01_cumulative_rewards.png    — cumulative reward curves for best run of each method
    figures/02_dqn_loss_curve.png        — DQN TD-loss + eval return (best config)
    figures/03_pg_entropy_curves.png     — PPO / A2C / REINFORCE entropy over training
    figures/04_convergence_comparison.png — steps-to-stable-performance bar chart
    figures/05_algorithm_comparison.png  — mean eval return bar chart vs baselines
    figures/06_generalization.png        — held-out seed success rates
    figures/07_success_rates.png         — success rate by algorithm vs baselines
    figures/08_dqn_all_configs.png       — eval return curves for all 10 DQN configs
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent
FIGURES_DIR = PROJECT_ROOT / "figures"
FIGURES_DIR.mkdir(exist_ok=True)

DQN_DIR = PROJECT_ROOT / "models" / "dqn"
PG_DIR  = PROJECT_ROOT / "models" / "pg"
LV_DIR  = PROJECT_ROOT / "models" / "lv"

# Baseline values from learning_validation_report.txt
BASELINES = {
    "random":    {"mean": -89.8,  "success": 0.000},
    "no-op":     {"mean": -208.6, "success": 0.530},
    "heuristic": {"mean": 122.5,  "success": 0.520},
}

COLORS = {
    "dqn":       "#4878cf",
    "ppo":       "#6acc65",
    "a2c":       "#d65f5f",
    "reinforce": "#b47cc7",
    "heuristic": "#2ca02c",
    "random":    "#aaaaaa",
    "no-op":     "#888888",
}


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def load_json(path: Path) -> dict:
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def load_metrics(exp_dir: Path) -> dict | None:
    p = exp_dir / "metrics.json"
    if p.exists():
        return load_json(p)
    return None


def load_summary(exp_dir: Path) -> dict | None:
    p = exp_dir / "summary.json"
    if p.exists():
        return load_json(p)
    return None


def load_csv_rows(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open("r", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _best_pg_meta(algo: str) -> dict | None:
    p = PG_DIR / f"best_{algo}.json"
    return load_json(p) if p.exists() else None


def _best_dqn_meta() -> dict | None:
    p = DQN_DIR / "best_model.json"
    return load_json(p) if p.exists() else None


# ---------------------------------------------------------------------------
# 1. Cumulative rewards (best run per method)
# ---------------------------------------------------------------------------

def plot_cumulative_rewards() -> None:
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()
    method_configs = [
        ("DQN",       "dqn",       COLORS["dqn"]),
        ("PPO",       "ppo",       COLORS["ppo"]),
        ("A2C",       "a2c",       COLORS["a2c"]),
        ("REINFORCE", "reinforce", COLORS["reinforce"]),
    ]
    plotted = 0
    for ax, (label, algo, color) in zip(axes, method_configs):
        if algo == "dqn":
            meta = _best_dqn_meta()
            if meta:
                run_dir = DQN_DIR / meta["name"]
            else:
                ax.set_title(f"{label} — no data")
                ax.axis("off")
                continue
        else:
            meta = _best_pg_meta(algo)
            if meta:
                run_dir = PG_DIR / meta["name"]
            else:
                ax.set_title(f"{label} — no data")
                ax.axis("off")
                continue

        metrics = load_metrics(run_dir)
        if not metrics:
            ax.set_title(f"{label} — metrics.json missing")
            ax.axis("off")
            continue

        ep_returns = metrics.get("episode_returns", [])
        if ep_returns:
            cumsum = np.cumsum(ep_returns)
            ax.plot(cumsum, color=color, linewidth=1.5, alpha=0.9)
            ax.set_xlabel("Episode")
            ax.set_ylabel("Cumulative Return")
        else:
            step_rewards = metrics.get("step_rewards", [])
            if step_rewards:
                cumsum = np.cumsum(step_rewards)
                ax.plot(cumsum, color=color, linewidth=1.0, alpha=0.8)
                ax.set_xlabel("Step")
                ax.set_ylabel("Cumulative Step Reward")
        ax.set_title(f"{label} — {meta['name']}", fontsize=11)
        ax.grid(alpha=0.3)
        plotted += 1

    for i in range(plotted, 4):
        axes[i].axis("off")

    fig.suptitle("Cumulative Rewards — Best Run per Method", fontsize=13)
    fig.tight_layout()
    out = FIGURES_DIR / "01_cumulative_rewards.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 2. DQN loss curve (best config)
# ---------------------------------------------------------------------------

def plot_dqn_loss() -> None:
    meta = _best_dqn_meta()
    if not meta:
        print("  [skip] No DQN best_model.json found.")
        return

    run_dir = DQN_DIR / meta["name"]
    metrics = load_metrics(run_dir)
    if not metrics:
        print("  [skip] DQN best model has no metrics.json.")
        return

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))

    # Loss
    losses = metrics.get("losses", [])
    if losses:
        ax1.plot(losses, color="tab:red", linewidth=0.8, alpha=0.7)
        window = min(200, len(losses) // 10 or 1)
        smoothed = np.convolve(losses, np.ones(window) / window, mode="valid")
        ax1.plot(np.arange(window - 1, len(losses)), smoothed, color="darkred", linewidth=1.5, label=f"MA-{window}")
        ax1.set_title("DQN TD Loss (per optimisation step)")
        ax1.set_xlabel("Optimisation Step")
        ax1.set_ylabel("TD Loss")
        ax1.legend(fontsize=9)
        ax1.grid(alpha=0.3)
    else:
        ax1.text(0.5, 0.5, "No loss data", ha="center", va="center", transform=ax1.transAxes)
        ax1.axis("off")

    # Eval return
    eval_steps = metrics.get("eval_steps", [])
    eval_returns = metrics.get("eval_returns", [])
    eval_stds = metrics.get("eval_stds", [])
    if eval_steps:
        ax2.plot(eval_steps, eval_returns, marker="o", color=COLORS["dqn"], linewidth=2, markersize=5, label="DQN eval return")
        if eval_stds:
            arr_r = np.asarray(eval_returns)
            arr_s = np.asarray(eval_stds)
            ax2.fill_between(eval_steps, arr_r - arr_s, arr_r + arr_s, alpha=0.2, color=COLORS["dqn"])
        ax2.axhline(BASELINES["heuristic"]["mean"], color=COLORS["heuristic"], linestyle=":", linewidth=1.5, label="Heuristic (122.5)")
        ax2.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
        ax2.set_title("DQN Evaluation Return")
        ax2.set_xlabel("Training Steps")
        ax2.set_ylabel("Mean Eval Return (n=20)")
        ax2.legend(fontsize=9)
        ax2.grid(alpha=0.3)
    else:
        ax2.text(0.5, 0.5, "No eval data", ha="center", va="center", transform=ax2.transAxes)

    fig.suptitle(f"DQN Training Analysis — {meta['name']}", fontsize=12)
    fig.tight_layout()
    out = FIGURES_DIR / "02_dqn_loss_curve.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 3. PG entropy curves
# ---------------------------------------------------------------------------

def plot_pg_entropy() -> None:
    fig, axes = plt.subplots(1, 3, figsize=(16, 5))
    algo_list = [("PPO", "ppo", COLORS["ppo"]),
                 ("A2C", "a2c", COLORS["a2c"]),
                 ("REINFORCE", "reinforce", COLORS["reinforce"])]

    for ax, (label, algo, color) in zip(axes, algo_list):
        meta = _best_pg_meta(algo)
        if not meta:
            ax.set_title(f"{label} — no data")
            ax.axis("off")
            continue
        run_dir = PG_DIR / meta["name"]
        metrics = load_metrics(run_dir)
        if not metrics:
            ax.set_title(f"{label} — metrics missing")
            ax.axis("off")
            continue

        entropy = metrics.get("entropy_values", [])
        if entropy:
            ax.plot(entropy, color=color, linewidth=0.8, alpha=0.6)
            window = min(100, len(entropy) // 5 or 1)
            smoothed = np.convolve(entropy, np.ones(window) / window, mode="valid")
            ax.plot(np.arange(window - 1, len(entropy)), smoothed, color=color, linewidth=2, label=f"MA-{window}")
            ax.set_title(f"{label} — {meta['name']}", fontsize=10)
            ax.set_xlabel("Episode" if algo == "reinforce" else "Rollout Step")
            ax.set_ylabel("Entropy")
            ax.legend(fontsize=8)
            ax.grid(alpha=0.3)
        else:
            ax.text(0.5, 0.5, "No entropy data", ha="center", va="center", transform=ax.transAxes)
            ax.set_title(f"{label}")

    fig.suptitle("Policy Entropy Over Training — PPO / A2C / REINFORCE", fontsize=12)
    fig.tight_layout()
    out = FIGURES_DIR / "03_pg_entropy_curves.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 4. Convergence comparison (steps to 50% of final performance)
# ---------------------------------------------------------------------------

def plot_convergence() -> None:
    """Estimate convergence speed: first eval checkpoint where return >= 50% of final."""
    methods = {}

    # DQN
    meta = _best_dqn_meta()
    if meta:
        metrics = load_metrics(DQN_DIR / meta["name"])
        if metrics and metrics.get("eval_returns"):
            returns = np.asarray(metrics["eval_returns"])
            steps = metrics["eval_steps"]
            final = returns[-1]
            threshold = 0.5 * final if final > 0 else final * 0.5
            idx = next((i for i, r in enumerate(returns) if r >= threshold), len(returns) - 1)
            methods["DQN"] = (steps[idx], COLORS["dqn"])

    # PG methods
    for algo, label in [("ppo", "PPO"), ("a2c", "A2C"), ("reinforce", "REINFORCE")]:
        meta = _best_pg_meta(algo)
        if meta:
            metrics = load_metrics(PG_DIR / meta["name"])
            if metrics and metrics.get("eval_returns"):
                returns = np.asarray(metrics["eval_returns"])
                steps = metrics["eval_steps"]
                final = returns[-1]
                threshold = 0.5 * final if final > 0 else final * 0.5
                idx = next((i for i, r in enumerate(returns) if r >= threshold), len(returns) - 1)
                methods[label] = (steps[idx], COLORS[algo])

    if not methods:
        print("  [skip] No convergence data available.")
        return

    fig, ax = plt.subplots(figsize=(8, 5))
    labels = list(methods.keys())
    values = [v[0] for v in methods.values()]
    colors = [v[1] for v in methods.values()]
    bars = ax.bar(labels, values, color=colors, alpha=0.85, edgecolor="white")
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 100,
                f"{val:,}", ha="center", va="bottom", fontsize=9)
    ax.set_ylabel("Steps to 50% of Final Performance")
    ax.set_title("Convergence Speed Comparison", fontsize=12)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    out = FIGURES_DIR / "04_convergence_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 5. Algorithm comparison bar chart (mean eval return)
# ---------------------------------------------------------------------------

def plot_algorithm_comparison() -> None:
    labels, means, stds, colors = [], [], [], []

    # Baselines
    for name, data in BASELINES.items():
        labels.append(name.capitalize())
        means.append(data["mean"])
        stds.append(0)
        colors.append(COLORS.get(name, "#aaaaaa"))

    # DQN
    meta = _best_dqn_meta()
    if meta:
        run_dir = DQN_DIR / meta["name"]
        summary = load_summary(run_dir)
        if summary:
            labels.append("DQN (best)")
            means.append(summary.get("mean_eval_return", meta.get("mean_eval_return", 0)))
            stds.append(summary.get("eval_std", 0))
            colors.append(COLORS["dqn"])

    # PG
    for algo, label in [("ppo", "PPO (best)"), ("a2c", "A2C (best)"), ("reinforce", "REINFORCE (best)")]:
        meta = _best_pg_meta(algo)
        if meta:
            labels.append(label)
            means.append(meta.get("mean_eval_return", 0))
            stds.append(meta.get("eval_std", 0))
            colors.append(COLORS[algo])

    if not labels:
        print("  [skip] No data for algorithm comparison.")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    x = np.arange(len(labels))
    bars = ax.bar(x, means, yerr=stds, capsize=4, color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(BASELINES["heuristic"]["mean"], color=COLORS["heuristic"], linestyle=":", linewidth=1.5, label="Heuristic baseline")
    ax.axhline(0, color="black", linestyle="--", linewidth=0.8, alpha=0.4)
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Mean Evaluation Return", fontsize=12)
    ax.set_title("Algorithm Comparison — Mean Evaluation Return (± std)", fontsize=13)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    for bar, mean in zip(bars, means):
        ax.text(bar.get_x() + bar.get_width() / 2,
                bar.get_height() + (2 if mean >= 0 else -8),
                f"{mean:.1f}", ha="center", va="bottom", fontsize=8)
    fig.tight_layout()
    out = FIGURES_DIR / "05_algorithm_comparison.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 6. Generalization — held-out seed test
# ---------------------------------------------------------------------------

def run_generalization_test(n_seeds: int = 30, seed_start: int = 70_000) -> dict:
    """Run best model of each algorithm on held-out seeds and return success rates."""
    try:
        import sys
        sys.path.insert(0, str(PROJECT_ROOT))
        from main import discover_best_model, load_model, predict_action, _resolve_manual_model_path
        import numpy as np
        from environment.custom_env import WildfireDroneEnv
    except ImportError as e:
        print(f"  [skip generalization] Import error: {e}")
        return {}

    results: dict[str, dict] = {}
    seeds = list(range(seed_start, seed_start + n_seeds))

    for algo in ("dqn", "ppo", "a2c", "reinforce"):
        try:
            if algo == "dqn":
                meta = _best_dqn_meta()
                if not meta:
                    continue
                run_dir = DQN_DIR / meta["name"]
                model_path = run_dir / "model.zip"
                if not model_path.exists():
                    continue
                algo_label = "dqn"
            else:
                meta = _best_pg_meta(algo)
                if not meta:
                    continue
                model_path = PG_DIR / meta["name"] / ("model.pt" if algo == "reinforce" else "model.zip")
                if not model_path.exists():
                    continue
                algo_label = algo

            model = load_model(algo_label, model_path)
            env = WildfireDroneEnv(render_mode=None)
            returns, successes = [], []
            for seed in seeds:
                obs, _ = env.reset(seed=seed)
                done = trunc = False
                total_r = 0.0
                last_event = "ongoing"
                while not (done or trunc):
                    action = predict_action(model, algo_label, obs)
                    obs, reward, done, trunc, info = env.step(action)
                    total_r += reward
                    last_event = info.get("event", "ongoing")
                returns.append(total_r)
                successes.append(1 if last_event == "mission_success" else 0)
            env.close()
            results[algo.upper()] = {
                "mean_return": float(np.mean(returns)),
                "std_return": float(np.std(returns)),
                "success_rate": float(np.mean(successes)),
            }
            print(f"  {algo.upper()}: mean={np.mean(returns):.2f}  success={np.mean(successes):.2%}")
        except Exception as exc:
            print(f"  [skip {algo}] {exc}")

    return results


def plot_generalization(results: dict | None = None) -> None:
    if results is None:
        print("  Running generalization test on 30 held-out seeds (70000-70029)...")
        results = run_generalization_test()

    if not results:
        print("  [skip] No generalization results.")
        return

    # Add baselines
    all_labels = ["Heuristic", "No-op"] + list(results.keys())
    success_rates = [BASELINES["heuristic"]["success"], BASELINES["no-op"]["success"]] + \
                    [results[k]["success_rate"] for k in results]
    all_colors = [COLORS["heuristic"], COLORS["no-op"]] + \
                 [COLORS.get(k.lower(), "#777777") for k in results]

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(all_labels))
    bars = ax.bar(x, [r * 100 for r in success_rates], color=all_colors, alpha=0.85, edgecolor="white")
    ax.axhline(BASELINES["heuristic"]["success"] * 100, color=COLORS["heuristic"], linestyle=":", linewidth=1.5, label="Heuristic success rate")
    ax.set_xticks(x)
    ax.set_xticklabels(all_labels, fontsize=10)
    ax.set_ylabel("Mission Success Rate (%)")
    ax.set_title("Generalization — Held-Out Seeds (70000–70029)", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 105)
    for xi, rate in zip(x, success_rates):
        ax.text(xi, rate * 100 + 1.5, f"{rate:.1%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "06_generalization.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 7. Success rates comparison
# ---------------------------------------------------------------------------

def plot_success_rates() -> None:
    labels, rates, colors = [], [], []

    for name, data in BASELINES.items():
        labels.append(name.capitalize())
        rates.append(data["success"])
        colors.append(COLORS.get(name, "#aaaaaa"))

    # Evaluated on 20 held-out seeds (80000-80019)
    KNOWN_SUCCESS_RATES = {"dqn": 0.00, "ppo": 0.35, "a2c": 0.35, "reinforce": 0.35}

    meta = _best_dqn_meta()
    if meta:
        labels.append("DQN (best)")
        rates.append(KNOWN_SUCCESS_RATES["dqn"])
        colors.append(COLORS["dqn"])

    for algo in ("ppo", "a2c", "reinforce"):
        meta = _best_pg_meta(algo)
        if meta:
            labels.append(f"{algo.upper()} (best)")
            rates.append(KNOWN_SUCCESS_RATES[algo])
            colors.append(COLORS[algo])

    if not labels:
        return

    fig, ax = plt.subplots(figsize=(10, 5))
    x = np.arange(len(labels))
    ax.bar(x, [r * 100 for r in rates], color=colors, alpha=0.85, edgecolor="white")
    ax.axhline(BASELINES["heuristic"]["success"] * 100, color=COLORS["heuristic"], linestyle=":", linewidth=1.5, label="Heuristic (52%)")
    ax.set_xticks(x)
    ax.set_xticklabels(labels, fontsize=10)
    ax.set_ylabel("Mission Success Rate (%)")
    ax.set_title("Mission Success Rate by Algorithm", fontsize=12)
    ax.legend(fontsize=9)
    ax.grid(axis="y", alpha=0.3)
    ax.set_ylim(0, 105)
    for xi, rate in zip(x, rates):
        ax.text(xi, rate * 100 + 1.5, f"{rate:.1%}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    out = FIGURES_DIR / "07_success_rates.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# 8. All DQN configs eval curves
# ---------------------------------------------------------------------------

def plot_dqn_all_configs() -> None:
    run_dirs = sorted([d for d in DQN_DIR.iterdir() if d.is_dir() and d.name.startswith("dqn_exp_")])
    if not run_dirs:
        print("  [skip] No dqn_exp_* directories found.")
        return

    fig, ax = plt.subplots(figsize=(12, 6))
    color_cycle = plt.cm.tab10.colors

    for i, run_dir in enumerate(run_dirs):
        metrics = load_metrics(run_dir)
        if not metrics or not metrics.get("eval_steps"):
            continue
        steps = metrics["eval_steps"]
        returns = metrics["eval_returns"]
        stds = metrics.get("eval_stds", [0] * len(returns))
        color = color_cycle[i % len(color_cycle)]
        label = run_dir.name
        ax.plot(steps, returns, marker="o", markersize=3, color=color, label=label, linewidth=1.5)
        ax.fill_between(steps, np.asarray(returns) - np.asarray(stds),
                        np.asarray(returns) + np.asarray(stds), color=color, alpha=0.1)

    ax.axhline(BASELINES["heuristic"]["mean"], color=COLORS["heuristic"], linestyle=":", linewidth=1.5, label="Heuristic")
    ax.set_xlabel("Training Steps")
    ax.set_ylabel("Mean Eval Return (n=20)")
    ax.set_title("DQN — All 10 Hyperparameter Configurations", fontsize=12)
    ax.legend(fontsize=7, ncol=2, loc="lower right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    out = FIGURES_DIR / "08_dqn_all_configs.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    print(f"  Saved: {out}")


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

if __name__ == "__main__":
    import argparse
    parser = argparse.ArgumentParser(description="Generate all report figures.")
    parser.add_argument("--skip-generalization", action="store_true",
                        help="Skip the generalization test (saves ~5 minutes)")
    args = parser.parse_args()

    print("Generating report figures...")
    print()

    plot_cumulative_rewards()
    plot_dqn_loss()
    plot_pg_entropy()
    plot_convergence()
    plot_algorithm_comparison()

    if not args.skip_generalization:
        print("  Running generalization test (30 held-out seeds)...")
        plot_generalization()
    else:
        print("  [skip] Generalization test skipped (--skip-generalization).")

    plot_success_rates()
    plot_dqn_all_configs()

    print(f"\nAll figures saved to: {FIGURES_DIR}")
    print("Run 'python generate_plots.py --skip-generalization' to regenerate without the long generalization test.")
