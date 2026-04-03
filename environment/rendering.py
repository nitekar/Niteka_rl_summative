from __future__ import annotations

import argparse
import time
from collections import deque

import numpy as np
import pygame

from environment.custom_env import WildfireDroneEnv


class WildfireRenderer:
    TRAIL_LENGTH = 20
    BAR_WIDTH = 180
    BAR_HEIGHT = 13

    def __init__(self, width: int = 1100, height: int = 760) -> None:
        pygame.init()
        pygame.display.set_caption("Wildfire Drone Mission 3D")
        self.width = width
        self.height = height
        self.surface = pygame.display.set_mode((width, height))
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont("consolas", 18)
        self.small_font = pygame.font.SysFont("consolas", 14)
        self.world_rect = pygame.Rect(20, 20, 740, 700)
        self.info_rect = pygame.Rect(780, 20, 300, 700)
        self.origin = (self.world_rect.left + 360, self.world_rect.top + 520)
        self.scale_x = 4.6
        self.scale_y = 2.3
        self.scale_z = 5.2
        self._step_counter = 0
        self._drone_trail: deque[tuple[int, int]] = deque(maxlen=self.TRAIL_LENGTH)

    def _project_point(self, x: float, y: float, z: float) -> tuple[int, int]:
        px = self.origin[0] + int((x - y) * self.scale_x)
        py = self.origin[1] + int((x + y) * self.scale_y * 0.5) - int(z * self.scale_z)
        return px, py

    def _draw_terrain(self, env: WildfireDroneEnv) -> None:
        self.surface.fill((9, 12, 19))
        pygame.draw.rect(self.surface, (18, 22, 30), self.world_rect, border_radius=14)
        step = 5
        for x in range(0, 101, step):
            points = [self._project_point(float(x), float(y), env.terrain_height(float(x), float(y))) for y in range(0, 101, step)]
            pygame.draw.lines(self.surface, (32, 58, 42), False, points, 1)
        for y in range(0, 101, step):
            points = [self._project_point(float(x), float(y), env.terrain_height(float(x), float(y))) for x in range(0, 101, step)]
            pygame.draw.lines(self.surface, (28, 50, 36), False, points, 1)

    def _draw_vertical_column(
        self,
        x: float,
        y: float,
        base_z: float,
        top_z: float,
        color: tuple[int, int, int],
        top_radius: int,
        outline: tuple[int, int, int] | None = None,
    ) -> None:
        bottom = self._project_point(x, y, base_z)
        top = self._project_point(x, y, top_z)
        pygame.draw.line(self.surface, color, bottom, top, max(2, top_radius // 2))
        pygame.draw.circle(self.surface, color, top, top_radius)
        if outline is not None:
            pygame.draw.circle(self.surface, outline, top, top_radius + 3, width=1)

    def _draw_assets(self, env: WildfireDroneEnv) -> None:
        base = self._project_point(env.base_position[0], env.base_position[1], env.base_altitude)
        pygame.draw.circle(self.surface, (90, 177, 235), base, 12)
        pygame.draw.circle(self.surface, (219, 242, 255), base, 16, width=2)
        self.surface.blit(self.small_font.render("BASE", True, (240, 246, 255)), (base[0] - 20, base[1] + 12))

        for index, asset in enumerate(env.asset_positions, start=1):
            terrain = env.terrain_height(float(asset[0]), float(asset[1]))
            risk = env._asset_risk(asset)
            threshold = env.asset_failure_threshold
            # Color normalized against actual failure threshold.
            if risk < 0.35 * threshold:
                color = (72, 200, 120)
            elif risk < 0.70 * threshold:
                color = (255, 196, 74)
            else:
                color = (230, 92, 92)
            height = env.asset_heights[index - 1]
            self._draw_vertical_column(float(asset[0]), float(asset[1]), terrain, terrain + float(height), color, 8)
            top = self._project_point(float(asset[0]), float(asset[1]), terrain + float(height))
            label = self.small_font.render(f"A{index}", True, (245, 245, 245))
            self.surface.blit(label, (top[0] - 7, top[1] - 24))

    def _draw_fires(self, env: WildfireDroneEnv) -> None:
        pulse = int(4 * abs(np.sin(self._step_counter * 0.18)))
        for hotspot in env.hotspots:
            if not hotspot.active:
                continue
            terrain = env.terrain_height(hotspot.x, hotspot.y)
            color = (242, 96, 48) if hotspot.surveyed else (255, 160, 66)
            glow = (255, 224, 128)
            plume_top = terrain + hotspot.plume_height
            radius = max(7, int(hotspot.intensity / 4.0)) + pulse
            self._draw_vertical_column(hotspot.x, hotspot.y, terrain, plume_top, color, radius, outline=glow if hotspot.surveyed else None)
            top = self._project_point(hotspot.x, hotspot.y, plume_top)
            pygame.draw.circle(self.surface, glow, top, radius + 6, width=2)

    def _draw_trail(self) -> None:
        n = len(self._drone_trail)
        trail = list(self._drone_trail)
        for i, pos in enumerate(trail):
            alpha = int(220 * (i + 1) / n)
            size = max(2, int(5 * (i + 1) / n))
            color = (alpha // 2, alpha // 3, alpha)
            pygame.draw.circle(self.surface, color, pos, size)

    def _draw_drone(self, env: WildfireDroneEnv) -> None:
        shadow = self._project_point(
            float(env.drone_position[0]),
            float(env.drone_position[1]),
            env.terrain_height(float(env.drone_position[0]), float(env.drone_position[1])),
        )
        drone = self._project_point(float(env.drone_position[0]), float(env.drone_position[1]), float(env.drone_altitude))

        self._drone_trail.append(drone)
        self._draw_trail()

        pygame.draw.circle(self.surface, (0, 0, 0), shadow, 9)
        pygame.draw.line(self.surface, (170, 190, 220), shadow, drone, 2)
        pygame.draw.circle(self.surface, (247, 247, 250), drone, 10)
        pygame.draw.circle(self.surface, (60, 125, 255), drone, 14, width=2)
        pygame.draw.line(self.surface, (247, 247, 250), (drone[0] - 16, drone[1]), (drone[0] + 16, drone[1]), 2)
        pygame.draw.line(self.surface, (247, 247, 250), (drone[0], drone[1] - 16), (drone[0], drone[1] + 16), 2)
        wind_tip = self._project_point(
            float(env.drone_position[0] + env.wind_vector[0] * 7.0),
            float(env.drone_position[1] + env.wind_vector[1] * 7.0),
            float(env.drone_altitude),
        )
        pygame.draw.line(self.surface, (133, 186, 255), drone, wind_tip, 3)

    def _draw_resource_bar(self, x: int, y: int, value: float, max_value: float, label: str) -> None:
        ratio = max(0.0, min(1.0, value / max_value))
        if ratio > 0.5:
            r = int(255 * (1 - ratio) * 2)
            g = 200
        else:
            r = 220
            g = int(200 * ratio * 2)
        bar_color = (r, g, 40)
        bg_rect = pygame.Rect(x, y, self.BAR_WIDTH, self.BAR_HEIGHT)
        fill_rect = pygame.Rect(x, y, int(self.BAR_WIDTH * ratio), self.BAR_HEIGHT)
        pygame.draw.rect(self.surface, (40, 44, 60), bg_rect, border_radius=4)
        pygame.draw.rect(self.surface, bar_color, fill_rect, border_radius=4)
        pygame.draw.rect(self.surface, (80, 88, 110), bg_rect, width=1, border_radius=4)
        lbl = self.small_font.render(f"{label}: {value:.0f}/{max_value:.0f}", True, (223, 230, 241))
        self.surface.blit(lbl, (x, y - 16))

    def _draw_panel(self, env: WildfireDroneEnv) -> None:
        pygame.draw.rect(self.surface, (15, 18, 30), self.info_rect, border_radius=14)
        title = self.font.render("3D Mission Telemetry", True, (245, 245, 245))
        self.surface.blit(title, (self.info_rect.left + 18, self.info_rect.top + 18))

        px = self.info_rect.left + 18
        y = self.info_rect.top + 48

        lines = [
            f"Step:      {env.current_step}/{env.max_steps}",
            f"Action:    {env.last_action_label}",
            f"Event:     {env.last_event}",
            f"Reward:    {env.last_reward:7.2f}",
            f"Return:    {env.total_reward:7.2f}",
            f"Altitude:  {env.drone_altitude:6.1f}",
            f"Clearance: {env.drone_clearance():6.1f}",
            f"Wind XY:   ({env.wind_vector[0]:+.2f}, {env.wind_vector[1]:+.2f})",
        ]
        for line in lines:
            self.surface.blit(self.small_font.render(line, True, (223, 230, 241)), (px, y))
            y += 24

        y += 6
        self._draw_resource_bar(px, y + 16, env.battery, env.max_battery, "Battery")
        y += 44
        self._draw_resource_bar(px, y + 16, env.suppressant, env.max_suppressant, "Suppressant")
        y += 44

        # Asset risk section.
        y += 6
        self.surface.blit(self.small_font.render("Assets", True, (185, 198, 216)), (px, y))
        y += 20
        for idx, asset in enumerate(env.asset_positions, start=1):
            risk = env._asset_risk(asset)
            threshold = env.asset_failure_threshold
            ratio = risk / threshold
            if ratio < 0.35:
                risk_color = (72, 200, 120)
            elif ratio < 0.70:
                risk_color = (255, 196, 74)
            else:
                risk_color = (230, 92, 92)
            bar_surf = pygame.Surface((self.BAR_WIDTH, self.BAR_HEIGHT), pygame.SRCALPHA)
            pygame.draw.rect(bar_surf, (40, 44, 60), bar_surf.get_rect(), border_radius=4)
            fill_w = int(self.BAR_WIDTH * min(ratio, 1.0))
            pygame.draw.rect(bar_surf, risk_color, pygame.Rect(0, 0, fill_w, self.BAR_HEIGHT), border_radius=4)
            self.surface.blit(bar_surf, (px, y + 16))
            lbl = self.small_font.render(f"A{idx} risk: {risk:.2f}/{threshold:.0f}", True, (223, 230, 241))
            self.surface.blit(lbl, (px, y))
            y += 40

        # Active hotspot breakdown.
        y += 4
        active = [h for h in env.hotspots if h.active]
        total_intensity = sum(h.intensity for h in active)
        self.surface.blit(
            self.small_font.render(f"Fires: {len(active)} active  total={total_intensity:.1f}", True, (255, 160, 66)),
            (px, y),
        )
        y += 20
        for i, h in enumerate(active):
            surveyed_tag = "S" if h.surveyed else " "
            line = f"  F{i+1}[{surveyed_tag}] int={h.intensity:5.1f} plm={h.plume_height:4.1f}"
            self.surface.blit(self.small_font.render(line, True, (223, 180, 130)), (px, y))
            y += 18

        # Legend.
        y += 8
        legend_items = [
            "Blue ring:   base pad",
            "White drone: UAV in 3D",
            "Blue trail:  recent path",
            "Orange/red:  fire plumes",
            "G/Y/R bars:  asset risk",
            "Blue arrow:  wind",
        ]
        for item in legend_items:
            self.surface.blit(self.small_font.render(item, True, (140, 155, 175)), (px, y))
            y += 20

    def render(self, env: WildfireDroneEnv) -> np.ndarray | None:
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                env.close()
                return None

        self._step_counter += 1
        self._draw_terrain(env)
        self._draw_assets(env)
        self._draw_fires(env)
        self._draw_drone(env)
        self._draw_panel(env)
        pygame.display.flip()
        self.clock.tick(env.metadata["render_fps"])
        array = pygame.surfarray.array3d(self.surface)
        return np.transpose(array, (1, 0, 2))

    def close(self) -> None:
        pygame.quit()


def run_random_policy_demo(episodes: int = 1, seed: int = 7, delay: float = 0.08) -> None:
    env = WildfireDroneEnv(render_mode="human", seed=seed)
    try:
        for episode in range(episodes):
            _, info = env.reset(seed=seed + episode)
            terminated = False
            truncated = False
            print(f"[RANDOM DEMO] episode={episode} reset_info={info}")
            while not (terminated or truncated):
                action = env.action_space.sample()
                _, reward, terminated, truncated, info = env.step(action)
                print(
                    f"[RANDOM DEMO] step={info['steps']:03d} action={info['action_label']:<20} "
                    f"reward={reward:8.2f} altitude={info['altitude']:6.1f} "
                    f"clearance={info['clearance']:6.1f} fire={info['total_fire_intensity']:7.2f} event={info['event']}"
                )
                env.render()
                time.sleep(delay)
    finally:
        env.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Render the 3D wildfire environment with random actions.")
    parser.add_argument("--episodes", type=int, default=1)
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--delay", type=float, default=0.08)
    args = parser.parse_args()
    run_random_policy_demo(episodes=args.episodes, seed=args.seed, delay=args.delay)
