# Rewards

Two reward modes exist, both selectable through configuration — never by editing
code. `RewardParams.mode` is a static part of `RobotaxiParams`, so switching the
mode is a parameter change (`RobotaxiParams().with_reward_mode("stage2")`) and is
exposed in the browser UI and in `scripts/run_simulation.py --reward-mode`.

## Stage 1 — learning to drive (dense)

```
reward = 100 * goal_reached + 2.0 * (previous_distance - current_distance) - 2.0 * dt
```

* `previous_distance` / `current_distance` are the Euclidean distance from the
  vehicle centre to the goal **centre** at the beginning and end of the external
  step, in metres. Goal detection separately checks every physics sub-step, so
  a fly-by between sub-steps is still detected.
* `dt = 1/60 s`, so the time term is `-0.0333` per step, i.e. **-2 points per
  second**.
* Moving one metre towards the goal gives `+2.0`; away, `-2.0`. Standing still
  costs the time term only.

This is a distance-difference shaping term. With discounted returns and the
existing terminal handling, it does not by itself guarantee the same optimal
policy as the sparse reward.

## Stage 2 — Crazy Taxi (time only)

```
reward = 100 * goal_reached - 2.0 * dt
```

No progress term at all. Distance only matters through *time*: a faster route is
strictly better, and "efficiency" is the only thing being optimised. Total
episode return for a successful run is `100 - 2 * t_finish` seconds, which makes
the numbers directly comparable across maps.

## Streaming PPO reward protocol

`scripts/ppo_stream_train.py` uses a separate configuration; the default
`RewardParams` and the two legacy modes above remain unchanged. All levels use
+100 for reaching the goal, −100/60 per second, −1 for each external step
with at least one contact (wall or obstacle), and a one-time −50 on the final
step if any contact occurred during the episode (including that final step). L0–L2 additionally use the stage 1
progress term; L3–L4 use no progress term. Contacts do not end the episode.
The terms are applied on the goal step too; timeout has no separate failure penalty, but does pay the one-time
contact penalty when applicable.
At 60 seconds the undiscounted time cost cancels the goal bonus, but PPO's
discounted return need not be zero. Shortened smoke horizons keep the same
per-second cost. A continuous contact incurs repeated penalties.

Streaming L0 initial, rolling, and validation maps with odd seeds rotate the
initial heading by 180 degrees, placing the goal behind the vehicle. Success
still means reaching the goal, not necessarily reversing. This changes the
validation distribution relative to older runs. The trainer logs the reward
configuration; it does not yet separately log reverse-episode behavior.

## What is deliberately *not* rewarded in the legacy defaults

| not rewarded | why |
| --- | --- |
| touching an obstacle | a collision is a physical event; it costs speed and therefore time |
| speed itself | the spec forbids rewarding speed |
| steering activity, drift angle | not asked for; would create degenerate strategies |
| distance travelled | would reward circling |
| staying close to a path | not part of the specification |

With the default coefficients there is **no explicit collision penalty** in either mode. This is asserted by a
test that runs into an obstacle and checks that the reward of every step is
exactly the Stage 1 formula of that step's distance delta.

## Bookkeeping rules

| rule | implementation |
| --- | --- |
| the completion bonus is paid **exactly once** | `already_done` latches `goal_reached`; the bonus is masked afterwards |
| nothing is paid after the episode ended | `finished` masks `reward` and every term to `0` |
| the bonus step includes all terms | on the goal step the bonus, progress (Stage 1) and time terms are all paid |
| timeout is a truncation, not a completion | `done=True` with `info["truncated"]=True`, `done_reason=2`, **no bonus** |
| the terms always add up to the reward | `goal_bonus + progress + time == reward` (asserted in tests) |

`info["reward_terms"]` exposes the decomposition for every step, which is what
the browser "Reward" panel draws.

## Episodes and termination

```
done = goal_reached or timeout
```

* `goal_reached` — the centre entered the goal disc (radius 1.0 m).
* `timeout` — `max_episode_steps = 3600` steps (60 s at 60 Hz) or
  `max_episode_time = 60 s`.
* A **collision never ends the episode**.
* After `done`, further `step` calls are no-ops: the state is frozen, the reward
  is `0` and `done` stays `True` (so a caller that forgets to reset cannot farm
  reward or drift the physics).

## Reference values (measured)

| situation | Stage 1 | Stage 2 |
| --- | --- | --- |
| idle, one step | -0.0333 | -0.0333 |
| idle, 60 steps (1 s) | -2.00 | -2.00 |
| 0.5 m closer, one step | +0.9667 | -0.0333 |
| 0.5 m further, one step | -1.0333 | -0.0333 |
| reaching the goal | 100 + progress − 0.0333 | 99.9667 |
| any step after the goal | 0.0 | 0.0 |

The following baseline numbers were measured before the audited physics and
reward fixes and need to be remeasured (Stage 1, `scripts/run_simulation.py`):

| map | steps | return | collisions |
| --- | --- | --- | --- |
| `straight.json` | 172 | 114.2 | 0 |
| `steering.json` | 208 | 113.5 | 0 |
| `avoidance.json` | 386 | 129.2 | 0 |
| `detour.json` | 362 | 117.3 | 0 |
| `complex.json` | 410 | 120.9 | 0 |

## Tuning

The coefficients are fields of `RewardParams` (`goal_bonus`, `progress_gain`,
`time_penalty`). `RobotaxiParams.dt` is the single timestep used for both physics
and reward:

```python
from env.rewards import RewardParams
from env.robotaxi import RobotaxiParams

params = RobotaxiParams(reward=RewardParams(progress_gain=1.0, time_penalty=4.0))
```

`with_reward_mode("stage2")` keeps the other coefficients intact, so the time
penalty can be raised for a "harder taxi" variant without changing the mode.
