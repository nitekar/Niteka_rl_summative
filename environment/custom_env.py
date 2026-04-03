from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import gymnasium as gym
import numpy as np
from gymnasium import spaces


MAP_WIDTH = 100.0
MAP_HEIGHT = 100.0
MAX_ALTITUDE = 60.0
MAX_HOTSPOTS = 4
NUM_ASSETS = 2


@dataclass
class Hotspot:
    x: float
    y: float
    intensity: float
    spread: float
    plume_height: float
    surveyed: bool
    active: bool


class WildfireDroneEnv(gym.Env[np.ndarray, int]):
    metadata = {"render_modes": ["human", "rgb_array"], "render_fps": 20}
    RETURN_TO_BASE_ACTION = 13
    RECHARGE_ACTION = 14
    HOVER_ACTION = 10
    SCAN_ACTION = 11
    DROP_ACTION = 12

    # Derived from: 8 drone + NUM_ASSETS*4 asset + MAX_HOTSPOTS*7 hotspot features.
    OBS_DIM: int = 8 + NUM_ASSETS * 4 + MAX_HOTSPOTS * 7

    ACTION_LABELS = {
        0: "move_north",
        1: "move_south",
        2: "move_east",
        3: "move_west",
        4: "move_northeast",
        5: "move_northwest",
        6: "move_southeast",
        7: "move_southwest",
        8: "ascend",
        9: "descend",
        10: "hover",
        11: "scan_3d",
        12: "drop_suppressant",
        13: "return_to_base",
        14: "recharge_and_refill",
        15: "emergency_land",
    }

    def __init__(
        self,
        render_mode: str | None = None,
        seed: int | None = None,
        max_steps: int = 320,
        randomize_positions: bool = False,
        initial_active_hotspots: int = 3,
        respawn_probability: float = 0.0,
    ) -> None:
        super().__init__()
        self.render_mode = render_mode
        self.max_steps = max_steps
        self.randomize_positions = randomize_positions
        self.initial_active_hotspots = int(np.clip(initial_active_hotspots, 1, MAX_HOTSPOTS))
        self.respawn_probability = float(np.clip(respawn_probability, 0.0, 1.0))

        # Default fixed positions (used when randomize_positions=False).
        self._default_base_position = np.array([10.0, 10.0], dtype=np.float32)
        self._default_asset_positions = np.array([[80.0, 20.0], [75.0, 78.0]], dtype=np.float32)
        self._default_asset_heights = np.array([14.0, 18.0], dtype=np.float32)

        # Working copies (may be overwritten in reset when randomize_positions=True).
        self.base_position = self._default_base_position.copy()
        self.asset_positions = self._default_asset_positions.copy()
        self.asset_heights = self._default_asset_heights.copy()

        self.move_distance = 6.0
        self.vertical_step = 5.0
        self.scan_radius = 20.0
        self.drop_radius = 18.0
        self.return_speed = 10.0
        self.max_battery = 100.0
        self.max_suppressant = 100.0
        self.max_wind = 1.0
        # Default mission profile is tuned to be learnable for high success-rate
        # training while still requiring reconnaissance, navigation, and resource
        # management. Harder profiles can raise respawn_probability later.
        self.asset_failure_threshold = 32.0
        self.entire_area_failure_threshold = 300.0
        self.success_intensity_threshold = 12.0
        self.minimum_safe_clearance = 5.0
        self.optimal_scan_band = (16.0, 30.0)
        self.optimal_drop_band = (8.0, 18.0)
        self.initial_intensity_range = (12.0, 20.0)
        self.initial_spread_range = (0.30, 0.70)
        self.initial_plume_range = (12.0, 20.0)
        self.np_random = np.random.default_rng(seed)

        self.action_space = spaces.Discrete(len(self.ACTION_LABELS))

        # Per-feature observation bounds.
        # Features: [drone_x, drone_y, drone_alt, clearance, battery, suppressant,
        #            wind_x, wind_y,
        #            asset0_x, asset0_y, asset0_h, asset0_risk,
        #            asset1_x, asset1_y, asset1_h, asset1_risk,
        #            hs0_x, hs0_y, hs0_intensity, hs0_spread, hs0_plume_h, hs0_surveyed, hs0_active,
        #            ... (repeated for hs1, hs2, hs3)]
        obs_low = np.zeros(self.OBS_DIM, dtype=np.float32)
        obs_high = np.ones(self.OBS_DIM, dtype=np.float32)
        # Wind components: [-1, 1]
        obs_low[6] = -1.0
        obs_low[7] = -1.0
        # Asset risk features can exceed 1.0 (clipped at 1.5)
        obs_high[8 + 3] = 1.5   # asset 0 risk index 11
        obs_high[8 + 7] = 1.5   # asset 1 risk index 15
        # Hotspot intensity, spread, plume_height features can exceed 1.0 (clipped at 1.5)
        for _i in range(MAX_HOTSPOTS):
            _base = 8 + NUM_ASSETS * 4 + _i * 7
            obs_high[_base + 2] = 1.5  # intensity
            obs_high[_base + 3] = 1.5  # spread
            obs_high[_base + 4] = 1.5  # plume_height
        self.observation_space = spaces.Box(low=obs_low, high=obs_high, dtype=np.float32)

        self.renderer = None
        # Initialised here so _spread_fire references are valid before first reset.
        self._new_hotspot_grace: dict[int, int] = {}
        self._intensity_milestones: set[float] = set()
        self.reset(seed=seed)

    def terrain_height(self, x: float, y: float) -> float:
        ridge = 5.0 * np.sin(x / 13.0) + 4.0 * np.cos(y / 11.0)
        basin = 6.0 * np.exp(-((x - 65.0) ** 2 + (y - 35.0) ** 2) / 900.0)
        return float(7.0 + ridge + basin)

    def drone_clearance(self) -> float:
        return float(self.drone_altitude - self.terrain_height(float(self.drone_position[0]), float(self.drone_position[1])))

    def _spawn_hotspot(self, rng: np.random.Generator) -> Hotspot:
        edge_bias = rng.choice(["north", "south", "east", "west", "interior"], p=[0.2, 0.2, 0.2, 0.2, 0.2])
        if edge_bias == "north":
            x, y = rng.uniform(10.0, 90.0), rng.uniform(75.0, 95.0)
        elif edge_bias == "south":
            x, y = rng.uniform(10.0, 90.0), rng.uniform(5.0, 25.0)
        elif edge_bias == "east":
            x, y = rng.uniform(70.0, 95.0), rng.uniform(10.0, 90.0)
        elif edge_bias == "west":
            x, y = rng.uniform(5.0, 25.0), rng.uniform(10.0, 90.0)
        else:
            x, y = rng.uniform(20.0, 85.0), rng.uniform(20.0, 85.0)

        return Hotspot(
            x=float(x),
            y=float(y),
            intensity=float(rng.uniform(*self.initial_intensity_range)),
            spread=float(rng.uniform(*self.initial_spread_range)),
            plume_height=float(rng.uniform(*self.initial_plume_range)),
            surveyed=False,
            active=True,
        )

    def _inactive_hotspot_placeholder(self) -> Hotspot:
        return Hotspot(
            x=float(self.base_position[0]),
            y=float(self.base_position[1]),
            intensity=0.0,
            spread=0.0,
            plume_height=0.0,
            surveyed=True,
            active=False,
        )

    def _build_observation(self) -> np.ndarray:
        obs: list[float] = [
            self.drone_position[0] / MAP_WIDTH,
            self.drone_position[1] / MAP_HEIGHT,
            self.drone_altitude / MAX_ALTITUDE,
            self.drone_clearance() / MAX_ALTITUDE,
            self.battery / self.max_battery,
            self.suppressant / self.max_suppressant,
            float(self.wind_vector[0] / self.max_wind),
            float(self.wind_vector[1] / self.max_wind),
        ]

        for idx, asset in enumerate(self.asset_positions):
            risk = self._asset_risk(asset)
            obs.extend(
                [
                    asset[0] / MAP_WIDTH,
                    asset[1] / MAP_HEIGHT,
                    self.asset_heights[idx] / MAX_ALTITUDE,
                    float(np.clip(risk / self.asset_failure_threshold, 0.0, 1.5)),
                ]
            )

        # Sort hotspots so that the nearest active threat is always in slot 0.
        # Inactive hotspots sort to the end.  This gives semantically stable
        # feature ordering across episodes regardless of list position.
        drone_pos = self.drone_position
        def _hotspot_sort_key(h: Hotspot) -> float:
            if not h.active:
                return float("inf")
            return float(np.linalg.norm(drone_pos - np.array([h.x, h.y], dtype=np.float32)))

        sorted_hotspots = sorted(self.hotspots, key=_hotspot_sort_key)
        for hotspot in sorted_hotspots:
            obs.extend(
                [
                    hotspot.x / MAP_WIDTH,
                    hotspot.y / MAP_HEIGHT,
                    float(np.clip(hotspot.intensity / 50.0, 0.0, 1.5)),
                    float(np.clip(hotspot.spread / 3.0, 0.0, 1.5)),
                    float(np.clip(hotspot.plume_height / MAX_ALTITUDE, 0.0, 1.5)),
                    1.0 if hotspot.surveyed else 0.0,
                    1.0 if hotspot.active else 0.0,
                ]
            )

        return np.asarray(obs, dtype=np.float32)

    def _asset_risk(self, asset: np.ndarray) -> float:
        active_hotspots = [h for h in self.hotspots if h.active]
        if not active_hotspots:
            return 0.0
        risk_values = []
        asset_index = int(np.argmin(np.linalg.norm(self.asset_positions - asset, axis=1)))
        asset_height = self.terrain_height(float(asset[0]), float(asset[1])) + self.asset_heights[asset_index]
        for hotspot in active_hotspots:
            distance = np.linalg.norm(np.array([hotspot.x, hotspot.y]) - asset)
            elevation_factor = 1.0 + 0.02 * max(0.0, hotspot.plume_height - asset_height)
            risk_values.append((hotspot.intensity * elevation_factor) / max(distance, 2.0))
        return float(max(risk_values))

    def _nearest_hotspot(self) -> Hotspot | None:
        active_hotspots = [h for h in self.hotspots if h.active]
        if not active_hotspots:
            return None
        distances = [
            np.linalg.norm(self.drone_position - np.array([hotspot.x, hotspot.y], dtype=np.float32))
            + 0.25 * abs(self.drone_altitude - hotspot.plume_height)
            for hotspot in active_hotspots
        ]
        return active_hotspots[int(np.argmin(distances))]

    def _distance_to_nearest_hotspot(self) -> float:
        nearest = self._nearest_hotspot()
        if nearest is None:
            return 0.0
        horizontal_distance = np.linalg.norm(
            self.drone_position - np.array([nearest.x, nearest.y], dtype=np.float32)
        )
        return float(horizontal_distance)

    def _total_active_intensity(self) -> float:
        return float(sum(h.intensity for h in self.hotspots if h.active))

    def _at_base(self) -> bool:
        return bool(
            np.linalg.norm(self.base_position - self.drone_position) <= 7.0
            and abs(self.drone_altitude - self.base_altitude) <= 6.0
        )

    def _hotspot_snapshot(self) -> list[dict[str, Any]]:
        return [
            {
                "x": hotspot.x,
                "y": hotspot.y,
                "intensity": hotspot.intensity,
                "spread": hotspot.spread,
                "plume_height": hotspot.plume_height,
                "surveyed": hotspot.surveyed,
                "active": hotspot.active,
            }
            for hotspot in self.hotspots
        ]

    def _horizontal_move(self, delta: np.ndarray) -> None:
        self.drone_position = np.clip(
            self.drone_position + delta.astype(np.float32),
            np.array([0.0, 0.0], dtype=np.float32),
            np.array([MAP_WIDTH, MAP_HEIGHT], dtype=np.float32),
        )
        self.battery = max(
            0.0,
            self.battery - (2.0 + 0.45 * np.linalg.norm(delta) / self.move_distance + 0.02 * self.drone_altitude),
        )
        self._enforce_altitude_floor()

    def _vertical_move(self, delta_z: float) -> float:
        self.drone_altitude = float(np.clip(self.drone_altitude + delta_z, 0.0, MAX_ALTITUDE))
        self.battery = max(0.0, self.battery - (1.0 + 0.12 * abs(delta_z)))
        return self._altitude_safety_penalty()

    def _enforce_altitude_floor(self) -> None:
        minimum_altitude = self.terrain_height(float(self.drone_position[0]), float(self.drone_position[1])) + 1.0
        self.drone_altitude = max(self.drone_altitude, minimum_altitude)

    def _altitude_safety_penalty(self) -> float:
        clearance = self.drone_clearance()
        if clearance < self.minimum_safe_clearance:
            return -2.5 * (self.minimum_safe_clearance - clearance)
        if self.drone_altitude > 52.0:
            return -0.15 * (self.drone_altitude - 52.0)
        return 0.0

    def _scan_score(self, hotspot: Hotspot) -> float:
        horizontal_distance = np.linalg.norm(self.drone_position - np.array([hotspot.x, hotspot.y], dtype=np.float32))
        altitude_gap = abs(self.drone_altitude - (hotspot.plume_height + 6.0))
        in_band = self.optimal_scan_band[0] <= self.drone_clearance() <= self.optimal_scan_band[1]
        return 1.0 if horizontal_distance <= self.scan_radius and altitude_gap <= 10.0 and in_band else 0.0

    def _drop_effectiveness(self, hotspot: Hotspot) -> float:
        horizontal_distance = np.linalg.norm(self.drone_position - np.array([hotspot.x, hotspot.y], dtype=np.float32))
        clearance = self.drone_clearance()
        if horizontal_distance > self.drop_radius:
            return 0.0
        if not (self.optimal_drop_band[0] <= clearance <= self.optimal_drop_band[1]):
            return 0.25
        plume_penalty = max(0.25, 1.0 - max(0.0, hotspot.plume_height - clearance) / 30.0)
        return plume_penalty * max(0.2, 1.0 - horizontal_distance / self.drop_radius)

    def _apply_action(self, action: int) -> float:
        reward = -0.12
        direction_map = {
            0: np.array([0.0, self.move_distance]),
            1: np.array([0.0, -self.move_distance]),
            2: np.array([self.move_distance, 0.0]),
            3: np.array([-self.move_distance, 0.0]),
            4: np.array([self.move_distance, self.move_distance]) / np.sqrt(2.0),
            5: np.array([-self.move_distance, self.move_distance]) / np.sqrt(2.0),
            6: np.array([self.move_distance, -self.move_distance]) / np.sqrt(2.0),
            7: np.array([-self.move_distance, -self.move_distance]) / np.sqrt(2.0),
        }

        if action in direction_map:
            self._horizontal_move(direction_map[action])
            reward += 0.03
        elif action == 8:
            reward += self._vertical_move(self.vertical_step)
        elif action == 9:
            reward += self._vertical_move(-self.vertical_step)
        elif action == 10:
            self.battery = max(0.0, self.battery - (0.8 + 0.01 * self.drone_altitude))
            reward += self._altitude_safety_penalty()
        elif action == 11:
            self.battery = max(0.0, self.battery - 1.6)
            scanned = 0
            for hotspot in self.hotspots:
                if hotspot.active and not hotspot.surveyed and self._scan_score(hotspot) > 0.0:
                    hotspot.surveyed = True
                    scanned += 1
            reward += 1.2 * scanned
            if scanned == 0:
                reward -= 0.25
        elif action == 12:
            if self.suppressant < 10.0:
                reward -= 0.4
            else:
                self.battery = max(0.0, self.battery - 2.2)
                self.suppressant = max(0.0, self.suppressant - 12.0)
                had_effect = False
                for hotspot in self.hotspots:
                    if hotspot.active:
                        effectiveness = self._drop_effectiveness(hotspot)
                        if effectiveness <= 0.0:
                            continue
                        had_effect = True
                        reduction = (13.5 + (4.0 if hotspot.surveyed else 0.0)) * effectiveness
                        hotspot.intensity = max(0.0, hotspot.intensity - reduction)
                        hotspot.plume_height = max(3.0, hotspot.plume_height - 0.45 * reduction)
                        # Deactivate when fully suppressed — required so _spread_fire
                        # does not regrow a fire that was brought to 0 intensity.
                        if hotspot.intensity <= 1.0:
                            hotspot.active = False
                if had_effect:
                    reward += 0.35
                if not had_effect:
                    reward -= 0.25
        elif action == self.RETURN_TO_BASE_ACTION:
            target_altitude = self.base_altitude + 10.0
            vector = self.base_position - self.drone_position
            distance = np.linalg.norm(vector)
            if distance > 1e-6:
                step = vector / distance * min(self.return_speed, distance)
                self.drone_position = self.drone_position + step.astype(np.float32)
            self.drone_altitude += np.clip(target_altitude - self.drone_altitude, -self.vertical_step, self.vertical_step)
            self._enforce_altitude_floor()
            self.battery = max(0.0, self.battery - 1.6)
            dist_to_base = np.linalg.norm(self.base_position - self.drone_position)
            reward += 0.0 if dist_to_base < 15.0 else -0.05
            # Penalty for unnecessary return: only when resources are plentiful.
            if self.battery > 60.0 and self.suppressant > 50.0:
                reward -= 0.45
            # Cooldown: penalize arriving at base twice within the window.
            # Only trigger on actual arrival (not during approach) so a legitimate
            # 10-step flight back does not accumulate penalties every step.
            if self._at_base():
                if self.last_return_step >= 0 and (self.current_step - self.last_return_step) <= self.return_cooldown_window:
                    reward -= 0.3
                self.last_return_step = self.current_step
        elif action == self.RECHARGE_ACTION:
            at_base = self._at_base()
            if at_base:
                was_critical = self.battery < 30.0 or self.suppressant < 25.0
                battery_gain = min(self.max_battery - self.battery, 50.0)
                suppressant_gain = min(self.max_suppressant - self.suppressant, 50.0)
                self.battery += battery_gain
                self.suppressant += suppressant_gain
                # Base reward + proportional gain + urgency bonus when critically depleted.
                urgency_bonus = 2.0 if was_critical else 0.0
                reward += 0.25 + 0.01 * battery_gain + 0.008 * suppressant_gain + urgency_bonus
            else:
                self.battery = max(0.0, self.battery - 1.2)
                reward -= 0.3
        elif action == 15:
            desired_altitude = self.terrain_height(float(self.drone_position[0]), float(self.drone_position[1])) + 1.5
            descent = min(self.vertical_step * 1.5, self.drone_altitude - desired_altitude)
            self.drone_altitude = max(desired_altitude, self.drone_altitude - max(0.0, descent))
            self.battery = max(0.0, self.battery - 0.7)
            reward += 0.0 if self.drone_clearance() <= 3.0 else -0.15

        reward += self._progress_bonus()
        return reward

    def _progress_bonus(self) -> float:
        reward = 0.0
        nearest = self._nearest_hotspot()
        if nearest is not None:
            hotspot_position = np.array([nearest.x, nearest.y], dtype=np.float32)
            distance = np.linalg.norm(self.drone_position - hotspot_position)
            altitude_match = 1.0 - min(abs(self.drone_altitude - (nearest.plume_height + 6.0)) / 30.0, 1.0)
            reward += 0.18 * np.clip((30.0 - distance) / 30.0, -1.0, 1.0)
            reward += 0.12 * altitude_match
            if distance <= self.drop_radius and self.optimal_drop_band[0] <= self.drone_clearance() <= self.optimal_drop_band[1]:
                reward += 0.1
        base_distance = np.linalg.norm(self.drone_position - self.base_position)
        if self.battery < 40.0:
            # Urgency scales with depletion — stronger pull as battery gets critical.
            urgency = (40.0 - self.battery) / 40.0
            reward += 0.4 * urgency * np.clip((50.0 - base_distance) / 50.0, -1.0, 1.0)
        if self.suppressant < 30.0:
            urgency = (30.0 - self.suppressant) / 30.0
            reward += 0.2 * urgency * np.clip((50.0 - base_distance) / 50.0, -1.0, 1.0)
        return reward

    def _wind_update(self) -> None:
        drift = self.np_random.normal(0.0, 0.05, size=2)
        self.wind_vector = np.clip(self.wind_vector + drift, -self.max_wind, self.max_wind).astype(np.float32)

    def _spread_fire(self) -> float:
        for hotspot in self.hotspots:
            if not hotspot.active:
                continue
            displacement = (self.wind_vector * hotspot.spread * 2.6).astype(np.float32)
            hotspot.x = float(np.clip(hotspot.x + displacement[0] + self.np_random.normal(0.0, 0.8), 0.0, MAP_WIDTH))
            hotspot.y = float(np.clip(hotspot.y + displacement[1] + self.np_random.normal(0.0, 0.8), 0.0, MAP_HEIGHT))
            spread_multiplier = 1.0 + 0.025 * np.linalg.norm(self.wind_vector) + 0.01 * self.np_random.random()
            if hotspot.surveyed:
                spread_multiplier *= 0.95
            hotspot.intensity = min(55.0, hotspot.intensity * spread_multiplier + hotspot.spread)
            hotspot.spread = min(2.0, hotspot.spread + self.np_random.uniform(-0.06, 0.05))
            hotspot.plume_height = min(MAX_ALTITUDE * 0.85, 7.0 + 0.48 * hotspot.intensity + 1.6 * hotspot.spread)

        if self.respawn_probability > 0.0 and self.np_random.random() < self.respawn_probability:
            inactive = [h for h in self.hotspots if not h.active]
            if inactive:
                replacement = inactive[0]
                new_hotspot = self._spawn_hotspot(self.np_random)
                replacement.x = new_hotspot.x
                replacement.y = new_hotspot.y
                replacement.intensity = new_hotspot.intensity
                replacement.spread = new_hotspot.spread
                replacement.plume_height = new_hotspot.plume_height
                replacement.surveyed = False
                replacement.active = True
                self._new_hotspot_grace[id(replacement)] = 3

        self._new_hotspot_grace = {
            k: v - 1 for k, v in self._new_hotspot_grace.items() if v > 1
        }
        return 0.0

    def _evaluate_termination(self) -> tuple[bool, bool, float, str]:
        active_hotspots = [h for h in self.hotspots if h.active]
        total_intensity = sum(h.intensity for h in active_hotspots)

        # Terminal rewards sized so that dying or failing is always worse than
        # ineffective-but-alive policies.  With per-step avg ~-0.8/step and no-op
        # accumulating ~-137 over 204 steps, the die-fast exploit requires
        # terminal >= 113 to break even.  Using 60 makes dying (30 steps × -0.8
        # + (-60) = -84) worse than the explore-only strategies (~-50 to -80)
        # while still giving the mission_success (+50) strong positive pull.
        if not active_hotspots or total_intensity <= self.success_intensity_threshold:
            return True, False, 70.0, "mission_success"
        if any(self._asset_risk(asset) >= self.asset_failure_threshold for asset in self.asset_positions):
            return True, False, -60.0, "critical_asset_lost"
        if total_intensity >= self.entire_area_failure_threshold:
            return True, False, -40.0, "fire_escalation"
        if self.drone_clearance() < 0.5:
            return True, False, -50.0, "terrain_collision"
        if self.battery <= 0.0 and np.linalg.norm(self.drone_position - self.base_position) > 8.0:
            return True, False, -60.0, "drone_lost"
        if self.current_step >= self.max_steps:
            return False, True, -10.0, "timeout"
        return False, False, 0.0, "ongoing"

    def _info(self, action: int | None = None, reward: float = 0.0, event: str = "ongoing") -> dict[str, Any]:
        return {
            "action_label": self.ACTION_LABELS.get(action, "none") if action is not None else "none",
            "reward": reward,
            "event": event,
            "battery": self.battery,
            "suppressant": self.suppressant,
            "altitude": self.drone_altitude,
            "clearance": self.drone_clearance(),
            "wind_vector": self.wind_vector.copy(),
            "active_hotspots": sum(1 for h in self.hotspots if h.active),
            "total_fire_intensity": sum(h.intensity for h in self.hotspots if h.active),
            "asset_risks": [self._asset_risk(asset) for asset in self.asset_positions],
            "nearest_hotspot_distance": self._distance_to_nearest_hotspot(),
            "at_base": self._at_base(),
            "suppression_events": self.episode_suppression_events,
            "steps": self.current_step,
        }

    def reset(
        self,
        *,
        seed: int | None = None,
        options: dict[str, Any] | None = None,
    ) -> tuple[np.ndarray, dict[str, Any]]:
        super().reset(seed=seed)
        if seed is not None:
            self.np_random = np.random.default_rng(seed)

        # Optionally randomize base and asset positions each episode.
        # This prevents the policy from memorising fixed spatial relationships
        # and is required for generalization testing.
        if self.randomize_positions:
            self.base_position = np.array([
                float(self.np_random.uniform(5.0, 20.0)),
                float(self.np_random.uniform(5.0, 20.0)),
            ], dtype=np.float32)
            self.asset_positions = np.array([
                [float(self.np_random.uniform(60.0, 90.0)), float(self.np_random.uniform(10.0, 45.0))],
                [float(self.np_random.uniform(60.0, 90.0)), float(self.np_random.uniform(50.0, 90.0))],
            ], dtype=np.float32)
            self.asset_heights = np.array([
                float(self.np_random.uniform(10.0, 18.0)),
                float(self.np_random.uniform(14.0, 22.0)),
            ], dtype=np.float32)
        else:
            self.base_position = self._default_base_position.copy()
            self.asset_positions = self._default_asset_positions.copy()
            self.asset_heights = self._default_asset_heights.copy()

        self.current_step = 0
        self.total_reward = 0.0
        self.last_reward = 0.0
        self.last_action_label = "none"
        self.last_event = "reset"
        self.drone_position = self.base_position.copy()
        self.base_altitude = self.terrain_height(float(self.base_position[0]), float(self.base_position[1])) + 2.0
        self.drone_altitude = self.base_altitude + 8.0
        self.battery = 100.0
        self.suppressant = 100.0
        self.wind_vector = self.np_random.uniform(-0.45, 0.45, size=2).astype(np.float32)
        self.hotspots = [self._spawn_hotspot(self.np_random) for _ in range(self.initial_active_hotspots)]
        while len(self.hotspots) < MAX_HOTSPOTS:
            self.hotspots.append(self._inactive_hotspot_placeholder())

        self._new_hotspot_grace: dict[int, int] = {}
        self.initial_total_intensity = self._total_active_intensity()
        self.last_meaningful_step = 0
        self.inactivity_steps = 0
        self.last_return_step = -1000
        self.return_cooldown_window = 8
        self.episode_suppression_events = 0
        self.episode_fire_intensity_sum = 0.0
        self.episode_nearest_distance_sum = 0.0
        self.episode_at_base_steps = 0
        self.episode_action_counts = {label: 0 for label in self.ACTION_LABELS.values()}

        observation = self._build_observation()
        return observation, self._info(event="reset")

    def step(self, action: int) -> tuple[np.ndarray, float, bool, bool, dict[str, Any]]:
        self.current_step += 1
        prev_total_intensity = self._total_active_intensity()
        prev_distance = self._distance_to_nearest_hotspot()
        prev_active_flags = [hotspot.active for hotspot in self.hotspots]
        reward = self._apply_action(action)
        self._wind_update()
        reward += self._spread_fire()
        current_total_intensity = self._total_active_intensity()

        delta_intensity = prev_total_intensity - current_total_intensity
        reward += 0.3 * max(0.0, delta_intensity)

        extinguish_count = 0
        for was_active, hotspot in zip(prev_active_flags, self.hotspots):
            if was_active and not hotspot.active:
                reward += 10.0
                extinguish_count += 1
        self.episode_suppression_events += extinguish_count

        suppression_ratio = 1.0 - (current_total_intensity / max(self.initial_total_intensity, 1.0))
        reward += 0.2 * np.clip(suppression_ratio, 0.0, 1.0)

        delta_increase = current_total_intensity - prev_total_intensity
        reward -= 0.18 * max(0.0, delta_increase)

        if self._at_base():
            if current_total_intensity > 5.0:
                reward -= 0.18 + 0.05 * (current_total_intensity / 100.0)

        current_distance = self._distance_to_nearest_hotspot()
        distance_progress = prev_distance - current_distance
        if action in range(8):
            reward += 0.22 * np.clip(distance_progress / self.move_distance, -1.0, 1.0)
        movement_toward_hotspot = action in range(8) and current_distance < prev_distance - 0.25
        # Return/recharge counts as meaningful only when resources are genuinely low;
        # otherwise it is the degenerate avoid-everything strategy.
        necessary_return = action in (self.RETURN_TO_BASE_ACTION, self.RECHARGE_ACTION) and (
            self.battery < 40.0 or self.suppressant < 30.0
        )
        meaningful_action = movement_toward_hotspot or action in (self.SCAN_ACTION, self.DROP_ACTION) or necessary_return
        if meaningful_action:
            self.last_meaningful_step = self.current_step
            self.inactivity_steps = 0
        else:
            self.inactivity_steps += 1
            if self.inactivity_steps >= 6:
                reward -= min(1.0, 0.08 * (self.inactivity_steps - 5))

        terminated, truncated, terminal_reward, event = self._evaluate_termination()
        reward += terminal_reward
        self.total_reward += reward
        self.last_reward = reward
        self.last_action_label = self.ACTION_LABELS[int(action)]
        self.last_event = event

        self.episode_fire_intensity_sum += current_total_intensity
        self.episode_nearest_distance_sum += current_distance
        self.episode_at_base_steps += int(self._at_base())
        self.episode_action_counts[self.ACTION_LABELS[int(action)]] += 1

        observation = self._build_observation()
        info = self._info(action=int(action), reward=reward, event=event)
        if terminated or truncated:
            steps = max(1, self.current_step)
            info["episode_metrics"] = {
                "mean_fire_intensity_per_episode": self.episode_fire_intensity_sum / steps,
                "suppression_events_per_episode": self.episode_suppression_events,
                "distance_to_nearest_hotspot": self.episode_nearest_distance_sum / steps,
                "pct_steps_at_base": self.episode_at_base_steps / steps,
                "action_distribution": {
                    action_label: count / steps for action_label, count in self.episode_action_counts.items()
                },
                "final_fire_intensity": current_total_intensity,
                "success": event == "mission_success",
            }
        return observation, float(reward), terminated, truncated, info

    def render(self) -> np.ndarray | None:
        if self.render_mode is None:
            return None
        from environment.rendering import WildfireRenderer

        if self.renderer is None:
            self.renderer = WildfireRenderer(width=1100, height=760)
        return self.renderer.render(self)

    def close(self) -> None:
        if self.renderer is not None:
            self.renderer.close()
            self.renderer = None


def greedy_direction_action(current: np.ndarray, target: np.ndarray) -> int:
    delta = target - current
    x_sign = int(np.sign(delta[0]))
    y_sign = int(np.sign(delta[1]))
    mapping = {
        (0, 1): 0,
        (0, -1): 1,
        (1, 0): 2,
        (-1, 0): 3,
        (1, 1): 4,
        (-1, 1): 5,
        (1, -1): 6,
        (-1, -1): 7,
        (0, 0): WildfireDroneEnv.HOVER_ACTION,
    }
    return mapping[(x_sign, y_sign)]


def heuristic_baseline_action(env: WildfireDroneEnv) -> int:
    nearest = env._nearest_hotspot()
    low_resources = env.battery < 30.0 or env.suppressant < 20.0

    if low_resources:
        if env._at_base():
            if env.battery < 95.0 or env.suppressant < 95.0:
                return env.RECHARGE_ACTION
        return env.RETURN_TO_BASE_ACTION

    if nearest is None:
        if env._at_base():
            return env.HOVER_ACTION
        return env.RETURN_TO_BASE_ACTION

    target_position = np.array([nearest.x, nearest.y], dtype=np.float32)
    horizontal_distance = np.linalg.norm(env.drone_position - target_position)
    clearance = env.drone_clearance()

    if not nearest.surveyed and env._scan_score(nearest) > 0.0:
        return env.SCAN_ACTION

    if horizontal_distance <= env.drop_radius and env._drop_effectiveness(nearest) > 0.0:
        return env.DROP_ACTION

    desired_scan_altitude = nearest.plume_height + 6.0
    desired_drop_clearance = np.clip(nearest.plume_height * 0.55, env.optimal_drop_band[0], env.optimal_drop_band[1])
    desired_altitude = max(
        env.terrain_height(float(env.drone_position[0]), float(env.drone_position[1])) + desired_drop_clearance,
        desired_scan_altitude,
    )

    if horizontal_distance <= env.scan_radius and env.drone_altitude < desired_altitude - 2.0:
        return 8
    if horizontal_distance <= env.drop_radius and clearance > env.optimal_drop_band[1] + 2.0:
        return 9
    if horizontal_distance <= env.drop_radius and clearance < env.optimal_drop_band[0] - 2.0:
        return 8

    return greedy_direction_action(env.drone_position, target_position)


def noop_baseline_action(_: WildfireDroneEnv) -> int:
    return WildfireDroneEnv.HOVER_ACTION
