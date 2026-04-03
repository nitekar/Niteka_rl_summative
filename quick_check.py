"""Quick sanity check for reward redesign correctness."""
import sys
sys.path.insert(0, r"c:\Users\USER\OneDrive\Documents\New project")

from environment.custom_env import WildfireDroneEnv
import numpy as np

errors = []

# 1. Hotspot deactivation — fires must die when suppressed to <= 1.0 intensity
env = WildfireDroneEnv(seed=42)
obs, _ = env.reset(seed=42)
# Force all hotspots to low intensity and then drop
for h in env.hotspots:
    h.intensity = 1.0
    h.active = True
obs, r, terminated, truncated, info = env.step(12)  # drop
still_active = sum(1 for h in env.hotspots if h.active)
print(f"[1] After drop on intensity=1.0 fires: {still_active} still active (expect 0 if in range)")
# Note: may not be in range; test by placing drone on top of hotspot
env2 = WildfireDroneEnv(seed=1)
obs, _ = env2.reset(seed=1)
for h in env2.hotspots:
    h.x = float(env2.drone_position[0])
    h.y = float(env2.drone_position[1])
    h.intensity = 1.0
    h.active = True
env2.drone_altitude = env2.base_altitude + 10.0  # good drop altitude
obs, r, terminated, truncated, info = env2.step(12)
after_active = sum(1 for h in env2.hotspots if h.active)
print(f"[1] Hotspot deactivation: {after_active} active after drop on co-located fire (expect 0)")
if after_active > 0:
    errors.append("FAIL: Hotspots not deactivated on suppression")

# 2. Inactivity counter increments and penalty applies after threshold
env = WildfireDroneEnv(seed=42)
obs, _ = env.reset(seed=42)
for i in range(15):
    obs, r, terminated, truncated, info = env.step(10)  # hover (non-meaningful)
    if terminated or truncated:
        break
inact = env.inactivity_steps
print(f"[2] Inactivity counter after 15 hover steps: {inact} (expect >=15)")
if inact < 10:
    errors.append(f"FAIL: Inactivity counter not incrementing (got {inact})")

# 3. Return-to-base penalty when resources are full
env = WildfireDroneEnv(seed=42)
obs, _ = env.reset(seed=42)
env.battery = 90.0
env.suppressant = 80.0
_, r13, _, _, _ = env.step(13)
print(f"[3] Return-to-base with full resources: {r13:.3f} (should include -0.2 penalty)")
if r13 > 0.0:
    errors.append("FAIL: Return-to-base with full resources gave positive reward")

# 4. Global delta reward — suppression step should give positive delta component
env = WildfireDroneEnv(seed=42)
obs, _ = env.reset(seed=42)
for h in env.hotspots:
    h.x = float(env.drone_position[0])
    h.y = float(env.drone_position[1])
    h.intensity = 30.0
    h.active = True
env.drone_altitude = env.base_altitude + 12.0
prev_intensity = sum(h.intensity for h in env.hotspots if h.active)
_, r_drop, _, _, info_drop = env.step(12)
curr_intensity = sum(h.intensity for h in env.hotspots if h.active)
print(f"[4] Drop: intensity {prev_intensity:.1f} -> {curr_intensity:.1f}, reward={r_drop:.3f}")
if curr_intensity >= prev_intensity:
    errors.append("WARN: Drop had no suppression effect (may be out of range)")

# 5. Info dict fields
env = WildfireDroneEnv(seed=42)
obs, _ = env.reset(seed=42)
_, _, _, _, info = env.step(0)
required = ["at_base", "nearest_hotspot_distance", "suppression_events", "total_fire_intensity"]
missing = [f for f in required if f not in info]
print(f"[5] Info fields check: missing={missing}")
if missing:
    errors.append(f"FAIL: Missing info fields: {missing}")

# 6. episode_metrics on termination
env = WildfireDroneEnv(seed=42, max_steps=5)
obs, _ = env.reset(seed=42)
last_info = {}
for i in range(10):
    obs, r, terminated, truncated, last_info = env.step(10)
    if terminated or truncated:
        break
print(f"[6] episode_metrics present on termination: {'episode_metrics' in last_info}")
if "episode_metrics" not in last_info:
    errors.append("FAIL: episode_metrics not in terminal info")

print()
if errors:
    for e in errors:
        print(f"  {e}")
    sys.exit(1)
else:
    print("All checks PASSED")
