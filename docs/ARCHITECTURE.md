# System architecture

[Documentation guide](README.md) · [Environment report](../reports/assignment1.md) · [RL report](../reports/assignment2.md)

The project has three layers: a JAX environment, PPO training/inference, and a browser interface. Physics and rewards are computed in Python/JAX; JavaScript only sends commands and draws telemetry.

```text
Generated MapSpec (CPU) → validation → fixed-shape MapArrays
                                           ↓
Keyboard or PPO policy → [throttle, steering] → RobotaxiEnv.step
                                                 ↓
                         vehicle dynamics → contacts → reward / done
                                                 ↓
                             43-float observation + telemetry
                                  ↓                    ↓
                           policy / PPO          Canvas renderer
```

## Environment contract

`RobotaxiEnv` inherits the course `BaseEnv` and provides `init_params`, `reset`, `step` and `get_observation`. One external step is 1/60 second, split into four physics substeps. Goal detection considers the substeps; goal or timeout ends an episode, but contact does not. After completion the state freezes and further rewards are zero.

| Object | Contents | Reason |
| --- | --- | --- |
| Static `RobotaxiParams` | Physics, reward, sensor and timing configuration | JAX compiles a configuration once |
| Dynamic `RobotaxiState` | Vehicle, map arrays, time and counters | Different maps can share a compiled step |
| `MapArrays` | 64 obstacle slots and 32 polygon vertices, with masks/counts | Fixed shapes support `jit` and `vmap` |

Map generation and A* validation use NumPy on CPU. The simulator uses JAX arrays. A* is used for validation and scripted baselines, not provided to the learned policy.

## What the policy observes

The default observation is 43 float32 values, expressed relative to the vehicle where applicable. It contains no global map or planned route.

| Indices | Quantity | Scaling |
| --- | --- | --- |
| 0–31 | 32 LiDAR distances | Divide by 20 m maximum range |
| 32 | Distance to goal | Divide by 50 m |
| 33–34 | Relative goal bearing | Cosine and sine |
| 35–36 | Longitudinal/lateral velocity | Divide by 15 m/s |
| 37 | Yaw rate | Divide by 3 rad/s |
| 38 | Steering angle | Divide by 0.55 rad |
| 39–42 | Four wheel angular velocities | Multiply by wheel radius, divide by 15 m/s |

These physical scales are separate from the learned observation normalizer stored with the checkpoint. Scaled values are not necessarily bounded by one; wheelspin is a known example.

Actions are `[throttle, steering]`, clipped to `[-1, 1]`. Positive throttle drives forward; an opposing command brakes before driving in reverse. Positive steering turns left. Invalid non-finite actions are sanitized inside the environment.

## Learning pipeline

```text
CPU map pools → 512 parallel environment slots → frozen-policy rollout
                                                     ↓
                                       advantages and recurrent sequences
                                                     ↓
                                            PPO actor/critic updates
                                                     ↓
                                  fresh validation → inference checkpoint
```

The selected model uses separate actor and critic networks, each with two encoder layers, an LSTM and a post-LSTM hidden layer. Memory resets at episode boundaries. See [LSTM training](LSTM.md) for curriculum, validation, warm starts and approximations.

## Code responsibilities

| Directory | Responsibility |
| --- | --- |
| `src/env/vehicle/` | Steering, tyre forces, integration and contact impulses |
| `src/env/sensors/` | LiDAR and observation assembly |
| `src/env/maps/` | Schema, generation, reachability checks and JAX adapter |
| `src/env/robotaxi.py`, `rewards.py` | Environment lifecycle and reward bookkeeping |
| `src/algorithms/` | PPO, policies, recurrent rollout, inference and evaluation |
| `src/tracking/` | Optional MLflow tracking |
| `src/web/` | FastAPI sessions, WebSocket telemetry and Canvas renderer |
| `scripts/`, `tests/` | Command-line tools and regression checks |

Browser sessions live in server memory. The client has no prediction/interpolation; slow server updates can look choppy. The simulator uses static obstacle discs and a simplified rigid vehicle, not a real-road or safety-certified model.
