from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Query
from pydantic import BaseModel, Field
from stable_baselines3 import A2C, DQN, PPO
from uvicorn import run as uvicorn_run

from environment.custom_env import WildfireDroneEnv
from training.pg_training import PolicyNetwork
from environment.custom_env import WildfireDroneEnv


PROJECT_ROOT = Path(__file__).resolve().parent

# ---------------------------------------------------------------------------
# Module-level model cache.
# Loading SB3 .zip files and PyTorch checkpoints on every /predict request
# is a production blocker.  Cache by (algorithm, resolved_path) so that
# multiple calls for the same model avoid repeated disk I/O.
# ---------------------------------------------------------------------------
_model_cache: dict[str, Any] = {}


class InferenceRequest(BaseModel):
    observation: list[float]
    algorithm: str = "best"


class SimulateRequest(BaseModel):
    seed: int = Field(default=0, ge=0, description="Episode seed")
    algorithm: str = Field(default="best", description="Algorithm or 'best'")
    max_steps: int = Field(default=400, ge=1, le=2000, description="Episode step limit")


def load_json(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as file:
        return json.load(file)


def discover_best_model() -> tuple[str, str, Path]:
    candidates: list[tuple[str, str, Path, float]] = []

    dqn_best = PROJECT_ROOT / "models" / "dqn" / "best_model.json"
    if dqn_best.exists():
        metadata = load_json(dqn_best)
        candidates.append((
            "dqn",
            metadata["name"],
            PROJECT_ROOT / "models" / "dqn" / metadata["name"] / "model.zip",
            metadata.get("selection_score", metadata["mean_eval_return"]),
        ))

    for algorithm in ("ppo", "a2c", "reinforce"):
        policy_best = PROJECT_ROOT / "models" / "pg" / f"best_{algorithm}.json"
        if policy_best.exists():
            metadata = load_json(policy_best)
            suffix = "model.pt" if algorithm == "reinforce" else "model.zip"
            candidates.append((
                algorithm,
                metadata["name"],
                PROJECT_ROOT / "models" / "pg" / metadata["name"] / suffix,
                metadata.get("selection_score", metadata["mean_eval_return"]),
            ))

    if not candidates:
        raise FileNotFoundError(
            "No trained models found. Run training/dqn_training.py and/or "
            "training/pg_training.py first."
        )

    algorithm, run_name, model_path, _ = max(candidates, key=lambda item: item[3])
    return algorithm, run_name, model_path


def _resolve_manual_model_path(algorithm: str) -> Path:
    if algorithm == "dqn":
        metadata = load_json(PROJECT_ROOT / "models" / "dqn" / "best_model.json")
        return PROJECT_ROOT / "models" / "dqn" / metadata["name"] / "model.zip"
    metadata = load_json(PROJECT_ROOT / "models" / "pg" / f"best_{algorithm}.json")
    suffix = "model.pt" if algorithm == "reinforce" else "model.zip"
    return PROJECT_ROOT / "models" / "pg" / metadata["name"] / suffix


def load_model(algorithm: str, model_path: Path) -> Any:
    """Load a trained model, returning a cached copy if available."""
    cache_key = f"{algorithm}:{model_path.resolve()}"
    if cache_key in _model_cache:
        return _model_cache[cache_key]

    if not model_path.exists():
        raise FileNotFoundError(f"Model file not found: {model_path}")

    if algorithm == "dqn":
        model = DQN.load(str(model_path))
    elif algorithm == "ppo":
        model = PPO.load(str(model_path))
    elif algorithm == "a2c":
        model = A2C.load(str(model_path))
    elif algorithm == "reinforce":
        # weights_only=False is required for the dict payload saved by train_reinforce.
        # TODO: migrate to a SafeTensors or structured checkpoint before deploying
        #       on PyTorch >= 2.6, where weights_only=True becomes the default.
        payload = torch.load(str(model_path), map_location="cpu", weights_only=False)
        network = PolicyNetwork(
            payload["obs_dim"],
            payload["action_dim"],
            tuple(payload["net_arch"]),
        )
        network.load_state_dict(payload["state_dict"])
        network.eval()
        model = network
    else:
        raise ValueError(f"Unsupported algorithm: {algorithm!r}")

    _model_cache[cache_key] = model
    return model


def predict_action(model: Any, algorithm: str, observation: np.ndarray) -> int:
    if algorithm == "reinforce":
        obs_tensor = torch.tensor(observation, dtype=torch.float32).unsqueeze(0)
        with torch.no_grad():
            logits = model(obs_tensor)
            return int(torch.argmax(logits, dim=1).item())
    action, _ = model.predict(observation, deterministic=True)
    return int(action)


def run_simulation(seed: int = 123, delay: float = 0.08) -> None:
    try:
        algorithm, run_name, model_path = discover_best_model()
    except FileNotFoundError as exc:
        print(f"[MAIN] {exc}")
        return

    print(f"[MAIN] loading algorithm={algorithm} run={run_name} path={model_path}")
    model = load_model(algorithm, model_path)
    env = WildfireDroneEnv(render_mode="human", seed=seed)

    try:
        observation, info = env.reset(seed=seed)
        terminated = False
        truncated = False
        step = 0
        print(f"[MAIN] reset_info={json.dumps(info, default=float)}")
        while not (terminated or truncated):
            action = predict_action(model, algorithm, observation)
            observation, reward, terminated, truncated, info = env.step(action)
            print(
                f"[MAIN] step={step:03d} action={info['action_label']:<20} reward={reward:8.2f} "
                f"altitude={info['altitude']:6.1f} clearance={info['clearance']:6.1f} "
                f"battery={info['battery']:6.1f} suppressant={info['suppressant']:6.1f} "
                f"intensity={info['total_fire_intensity']:7.2f} risks={np.round(info['asset_risks'], 2).tolist()} "
                f"event={info['event']}"
            )
            env.render()
            time.sleep(delay)
            step += 1
        print(f"[MAIN] mission_complete event={info['event']} total_return={env.total_reward:.2f}")
    finally:
        env.close()


def run_robustness_eval(
    seed_start: int = 50_000,
    seed_end: int = 50_100,
    algorithm: str = "best",
) -> None:
    """Evaluate the best (or specified) model on a contiguous held-out seed range.

    Seeds [seed_start, seed_end) are distinct from all training and validation
    seeds used during training (which are < 10 000).  Reports mean, std,
    10th-percentile, median, and mission_success rate over all episodes.
    """
    try:
        if algorithm == "best":
            algo, run_name, model_path = discover_best_model()
        else:
            algo = algorithm
            run_name = "manual"
            model_path = _resolve_manual_model_path(algorithm)
    except FileNotFoundError as exc:
        print(f"[EVAL] No model found: {exc}")
        return

    print(f"[EVAL] algorithm={algo} run={run_name}")
    print(f"[EVAL] evaluating on seeds [{seed_start}, {seed_end})  n={seed_end - seed_start}")

    model = load_model(algo, model_path)
    env = WildfireDroneEnv(render_mode=None)
    returns: list[float] = []
    success_count = 0

    for seed in range(seed_start, seed_end):
        observation, _ = env.reset(seed=seed)
        terminated = False
        truncated = False
        total_reward = 0.0
        last_event = "ongoing"
        while not (terminated or truncated):
            action = predict_action(model, algo, observation)
            observation, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            last_event = info.get("event", "ongoing")
        returns.append(total_reward)
        if last_event == "mission_success":
            success_count += 1

    env.close()
    arr = np.asarray(returns)
    print(
        f"[EVAL] n={len(arr)} "
        f"mean={arr.mean():.2f}  std={arr.std():.2f}  "
        f"min={arr.min():.2f}  p10={float(np.percentile(arr, 10)):.2f}  "
        f"median={float(np.median(arr)):.2f}  max={arr.max():.2f}  "
        f"success_rate={success_count / len(arr):.3f}"
    )


def build_api() -> FastAPI:
    app = FastAPI(title="Wildfire RL Inference API", version="1.0.0")

    @app.get("/health")
    def health() -> dict[str, str]:
        return {"status": "ok"}

    @app.post("/predict")
    def predict(request: InferenceRequest) -> dict[str, Any]:
        # Input validation: observation must be the correct 1-D vector.
        obs = np.asarray(request.observation, dtype=np.float32)
        expected_dim = WildfireDroneEnv.OBS_DIM
        if obs.ndim != 1 or obs.shape[0] != expected_dim:
            raise HTTPException(
                status_code=422,
                detail=(
                    f"observation must be a flat list of exactly {expected_dim} floats; "
                    f"received shape {obs.shape}."
                ),
            )

        try:
            if request.algorithm == "best":
                algorithm, run_name, model_path = discover_best_model()
            else:
                algorithm = request.algorithm
                run_name = "manual"
                model_path = _resolve_manual_model_path(request.algorithm)
            model = load_model(algorithm, model_path)
            action = predict_action(model, algorithm, obs)
            return {
                "algorithm": algorithm,
                "run_name": run_name,
                "action": action,
                "action_label": WildfireDroneEnv.ACTION_LABELS[action],
                "observation_length": int(obs.shape[0]),
            }
        except FileNotFoundError:
            fallback_action = WildfireDroneEnv.HOVER_ACTION
            return {
                "algorithm": "fallback_hover",
                "run_name": "no_model_available",
                "action": fallback_action,
                "action_label": WildfireDroneEnv.ACTION_LABELS[fallback_action],
                "observation_length": int(obs.shape[0]),
                "note": "No trained model found; returned safe hover fallback.",
            }

    @app.get("/model/info")
    def model_info(algorithm: str = Query(default="best")) -> dict[str, Any]:
        """Return metadata about the currently loaded (or best) model."""
        try:
            if algorithm == "best":
                algo, run_name, model_path = discover_best_model()
            else:
                algo = algorithm
                run_name = "manual"
                model_path = _resolve_manual_model_path(algorithm)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        # Read eval score from best_model.json if available.
        score: float | None = None
        meta_path = (
            PROJECT_ROOT / "models" / "dqn" / "best_model.json"
            if algo == "dqn"
            else PROJECT_ROOT / "models" / "pg" / f"best_{algo}.json"
        )
        if meta_path.exists():
            meta = load_json(meta_path)
            score = meta.get("selection_score", meta.get("mean_eval_return"))

        return {
            "algorithm": algo,
            "run_name": run_name,
            "model_path": str(model_path),
            "model_exists": model_path.exists(),
            "selection_score": score,
            "obs_dim": WildfireDroneEnv.OBS_DIM,
            "action_labels": WildfireDroneEnv.ACTION_LABELS,
        }

    @app.post("/simulate")
    def simulate(request: SimulateRequest) -> dict[str, Any]:
        """Run a full episode with the trained model and return the trajectory."""
        try:
            if request.algorithm == "best":
                algorithm, run_name, model_path = discover_best_model()
            else:
                algorithm = request.algorithm
                run_name = "manual"
                model_path = _resolve_manual_model_path(request.algorithm)
        except FileNotFoundError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc

        model = load_model(algorithm, model_path)
        env = WildfireDroneEnv(render_mode=None, seed=request.seed, max_steps=request.max_steps)
        obs, _ = env.reset(seed=request.seed)

        trajectory: list[dict[str, Any]] = []
        terminated = truncated = False
        total_reward = 0.0

        while not (terminated or truncated):
            action = predict_action(model, algorithm, obs)
            obs, reward, terminated, truncated, info = env.step(action)
            total_reward += reward
            trajectory.append({
                "step": int(info["steps"]),
                "action": action,
                "action_label": info["action_label"],
                "reward": round(float(reward), 4),
                "battery": round(float(info["battery"]), 2),
                "suppressant": round(float(info["suppressant"]), 2),
                "altitude": round(float(info["altitude"]), 2),
                "clearance": round(float(info["clearance"]), 2),
                "total_fire_intensity": round(float(info["total_fire_intensity"]), 2),
                "active_hotspots": int(info["active_hotspots"]),
                "asset_risks": [round(float(r), 3) for r in info["asset_risks"]],
                "event": info["event"],
            })

        env.close()
        return {
            "algorithm": algorithm,
            "run_name": run_name,
            "seed": request.seed,
            "total_reward": round(total_reward, 4),
            "steps": len(trajectory),
            "terminal_event": trajectory[-1]["event"] if trajectory else "none",
            "success": trajectory[-1]["event"] == "mission_success" if trajectory else False,
            "trajectory": trajectory,
        }

    @app.get("/baselines")
    def baselines(
        n_episodes: int = Query(default=20, ge=1, le=200, description="Episodes per baseline"),
        seed_start: int = Query(default=80_000, ge=0, description="First eval seed"),
    ) -> dict[str, Any]:
        """Evaluate random, no-op, and heuristic baselines and return performance stats."""
        from learning_validation import random_policy, noop_policy, heuristic_policy, run_episodes

        seeds = list(range(seed_start, seed_start + n_episodes))
        results: dict[str, Any] = {}

        for label, policy_fn in [
            ("random", random_policy),
            ("noop", noop_policy),
            ("heuristic", heuristic_policy),
        ]:
            episodes = run_episodes(policy_fn, n=n_episodes, seeds=seeds)
            returns = [e.total_return for e in episodes]
            results[label] = {
                "mean_return": round(float(np.mean(returns)), 2),
                "std_return": round(float(np.std(returns)), 2),
                "success_rate": round(float(np.mean([e.success for e in episodes])), 3),
                "mean_steps": round(float(np.mean([e.steps for e in episodes])), 1),
                "n_episodes": n_episodes,
            }

        return results

    return app


if __name__ == "__main__":
    parser = argparse.ArgumentParser(
        description="Run the best wildfire RL model, start an inference API, or evaluate on held-out seeds."
    )
    parser.add_argument(
        "--mode",
        choices=["simulate", "serve-api", "evaluate-seeds"],
        default="simulate",
    )
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--delay", type=float, default=0.08)
    parser.add_argument("--host", type=str, default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    # Robustness evaluation options.
    parser.add_argument(
        "--seed-start",
        type=int,
        default=50_000,
        help="First seed (inclusive) for evaluate-seeds mode.",
    )
    parser.add_argument(
        "--seed-end",
        type=int,
        default=50_100,
        help="Last seed (exclusive) for evaluate-seeds mode.",
    )
    parser.add_argument(
        "--algorithm",
        type=str,
        default="best",
        help="Algorithm to evaluate in evaluate-seeds mode.",
    )
    args = parser.parse_args()

    if args.mode == "simulate":
        run_simulation(seed=args.seed, delay=args.delay)
    elif args.mode == "evaluate-seeds":
        run_robustness_eval(
            seed_start=args.seed_start,
            seed_end=args.seed_end,
            algorithm=args.algorithm,
        )
    else:
        uvicorn_run(build_api(), host=args.host, port=args.port)
