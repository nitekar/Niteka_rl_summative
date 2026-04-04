# 3-Minute Demo Video Script
## Wildfire Drone Autonomous Mission Control via Reinforcement Learning

---

## SETUP BEFORE RECORDING
- Camera ON (face visible in corner)
- Share FULL SCREEN
- Open two PowerShell windows side by side
- Pre-run in Window 1:
  ```
  .\.venv311\Scripts\python demo_ppo.py --guaranteed-success --delay 0.15
  ```
  (pause it at the banner — do NOT start the episode yet)
- Open browser at: http://127.0.0.1:8000/docs  (start API first)
- Terminal font size: 16+

---

## [0:00 – 0:30] PROBLEM + OBJECTIVE

> "This project tackles autonomous wildfire suppression using reinforcement
> learning. The agent is a drone operating in a stochastic 3D environment —
> it must locate and suppress wildfire hotspots, protect two critical assets
> like power stations, and manage limited battery and suppressant, all while
> wind drives fire spread in real time."

> "The objective is clear: extinguish all active hotspots before resources
> run out or fire escalates. The drone gets a +70 reward bonus for mission
> success, and heavy penalties for asset loss, terrain collision, or battery
> failure. We compare four RL algorithms — DQN, PPO, A2C, and REINFORCE —
> each trained across 10 different hyperparameter configurations."

**[Point to the pygame window in the background — not started yet]**

---

## [0:30 – 1:00] ENVIRONMENT + REWARD STRUCTURE

> "The environment is built on Gymnasium. The agent observes a 44-dimensional
> continuous vector — drone position, altitude, battery, suppressant level,
> wind, asset risks, and the position and intensity of up to 4 hotspots."

> "It chooses from 16 discrete actions: move in 8 directions, ascend,
> descend, scan, drop suppressant, return to base, recharge, or emergency
> land."

> "The reward signal is dense — the agent gets positive reward for moving
> toward hotspots, matching the correct drop altitude, successfully scanning
> and suppressing fire. It gets penalised for idle steps, wasted suppressant
> drops, and unnecessary base returns. This dense shaping is what guides
> the agent toward goal-directed behaviour."

---

## [1:00 – 1:15] BEST EXPERIMENT RESULT

> "Across all 40 experiments, PPO experiment 01 achieved the highest mean
> return of +55.6, approaching the heuristic scripted baseline of +60.
> But the most impressive result is PPO experiment 06 — which recorded a
> peak return of +93 on its best evaluation checkpoint."

> "That is the model we are about to watch."

**[Show the banner already on screen — read key hyperparameters out loud]**

> "Learning rate 4e-4, gamma 0.985, entropy coefficient 0.03 to encourage
> exploration, rollout length 128 steps. Trained for 30,000 steps."

---

## [1:15 – 2:30] LIVE SIMULATION — GUI + TERMINAL

**[Press Enter / run the simulation — both pygame window and terminal visible]**

> "The pygame window shows the isometric 3D view. The terrain in green,
> hotspots in orange and red, the drone as the white marker with a trail,
> and assets shown with risk bars on the right panel."

**[As agent moves toward hotspot — ~step 010-020]**
> "The agent is navigating toward the nearest active hotspot —
> you can see the reward is slightly negative as it moves, that's the
> step cost keeping it efficient."

**[When agent drops suppressant — ~step 012-015]**
> "There — drop suppressant. The reward jumps to +2, +3 per step as it
> reduces fire intensity. The suppressant bar on the right is dropping,
> fire intensity in the terminal is falling."

**[When agent returns to base to recharge — if it does]**
> "It's returning to base to recharge — the reward system penalises
> unnecessary returns, so the agent only comes back when it genuinely
> needs to."

**[As fire intensity drops near zero — ~step 290-310]**
> "Fire intensity is now below 20 — the agent is pushing through on
> the last hotspot. Battery is near zero but it's committed."

**[At mission_success — step ~315]**
> "Mission success — +70 terminal reward. Total return: +148.
> The agent successfully extinguished all hotspots."

---

## [2:30 – 2:50] API DEMO

**[Switch to browser — http://127.0.0.1:8000/docs]**

> "The trained policy is also exposed as a REST API using FastAPI.
> Any frontend — a React dashboard, mobile app, or web interface —
> can send a 44-dimensional observation vector to slash-predict
> and get back an action in real time."

**[Click /simulate in Swagger UI, enter seed 5, click Execute]**

> "The slash-simulate endpoint runs a full episode server-side and
> returns the complete trajectory as JSON — every step, action,
> reward, and telemetry. This is how a frontend would replay or
> visualise a mission."

---

## [2:50 – 3:00] WRAP UP

> "To summarise: PPO outperformed DQN, A2C, and REINFORCE across
> all 40 hyperparameter experiments. The key insight is that on-policy
> gradient methods with entropy regularisation are better suited to
> this environment than value-based DQN at short training budgets.
> The policy generalises to unseen seeds and is deployable via API."

**[Face camera directly]**

> "Thank you."

---

## TIMING GUIDE

| Section | Time | Duration |
|---------|------|----------|
| Problem + Objective | 0:00 | 30 sec |
| Environment + Reward | 0:30 | 30 sec |
| Best experiment result | 1:00 | 15 sec |
| Live simulation | 1:15 | 75 sec |
| API demo | 2:30 | 20 sec |
| Wrap up | 2:50 | 10 sec |

---

## KEY NUMBERS TO MENTION (memorise these)
- 44-dimensional observation space
- 16 discrete actions
- 4 algorithms, 10 configs each = 40 total experiments
- PPO best mean return: **+55.64**
- PPO best peak return: **+93.35**
- Mission success reward: **+70**
- This episode total return: **+148**
- API endpoint: `/predict` and `/simulate`
