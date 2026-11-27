# Recurrent PPO: training and evaluation

[Documentation guide](README.md) · [RL results and reflection](../reports/assignment2.md)

The repository contains both feed-forward PPO and recurrent PPO. The selected checkpoint uses `separate-deep-encoder-heads`: independent actor and critic, each with two encoder layers, one LSTM and a post-LSTM hidden layer, width 256. The legacy default trainer instead uses a shared LSTM. All policies use the same 43-component observation and two actions; the experiments do not establish that LSTM is superior to MLP at equal budget.

## Recurrent rollout and optimization

LSTM hidden/cell memory persists within an episode and resets on termination or truncation. Rollouts store memory before each decision. PPO shuffles whole consecutive sequences, not individual timesteps, and uses episode-start masks during replay. Advantage estimation stops across episode boundaries; the 60-second horizon is treated as terminal in these trainers.

| Selected configuration | Value |
| --- | --- |
| Environment slots | 512 |
| Rollout length | 256 policy decisions per lane |
| Recurrent sequence length | 64 decisions |
| Minibatch | 128 sequences |
| PPO epochs | 4 |
| Final fine-tuning learning rate | 0.00005 |

A policy decision can repeat its action over multiple external physics steps; rollout decisions and physics-step budgets are different units. The policy and observation normalizer are frozen during collection of each rollout.

## Mixed-level curriculum

With `--mixed-slots`, lanes advance independently. At episode end, each finishing lane samples a new level and map; other lanes continue. L0 begins unlocked. Success EMA is initialized by the first outcome, then updated as `0.99 * old + 0.01 * outcome`. Every 512 completed episodes, the next level unlocks if the newest open level has at least 100 episodes and EMA ≥ 0.85. Unlocking is irreversible.

The initial arrival curriculum gives the newest level weight 1 and older levels weight proportional to their shortfall below 0.85, with a 5% floor per open level. The clean-driving stage instead uses softmax of failure (`1 - EMA`) at temperature 0.03, also with a 5% floor. A new level has EMA zero until observed. Stable lane-index processing resolves simultaneous completions reproducibly.

Sampling probabilities describe **new assignments**, not occupied lanes or physics-step fractions. Long episodes can occupy lanes for longer. Validation outcomes do not update this training-outcome curriculum.

## Two internal training stages

The initial stage emphasizes arrival; the clean-driving stage starts from a learned recurrent checkpoint. These are training stages, not the two course assignments. [Rewards](REWARDS.md) gives both formulas.

`--stage2-clean --mixed-slots --init-checkpoint PATH` loads model and normalizer but starts new optimizer, RNG, environments, map pools and curriculum. Architecture and width must match. It is a warm start, **not exact resumption**. The clean stage measures curriculum success as arrival with zero contact steps.

## Validation and stopping

Legacy validation reuses 100 maps per level. The selected clean-stage protocol uses `--fresh-validation`, 512 maps per level and batch size 2560. A spawned CPU process prepares the next map set while training runs; validation waits if prefetch is incomplete. Consecutive seed blocks produce manifests and per-episode JSONL evidence, including map hashes, goal/contact outcomes, duration and return.

`--validation-stop-checks 2` requires ≥95% clean goals on **every** level at two consecutive checks. `--budget-only` disables this stop. This is a practical stopping rule, not a confidence bound. Repeated inspection, shared blocks between paired experiments and model selection limit what validation can establish.

The default fresh-validation range starts at 500000; stream maps start at 1000000 and initial maps at 0–255. Configurable starts must be chosen carefully to avoid overlap. The [selected-model protocol](../reports/submission-model-protocol-20261125.md) records the actual ranges for the submitted model and its later held-out evaluation. Batched GPU and CPU replay may diverge numerically; comparisons should use the same evaluator and maps.

## Checkpoint and reproduction

`submission/robotaxi-recurrent.eqx` stores inference weights and the observation normalizer, not optimizer, live memory, curriculum, maps or RNG. Use the recurrent loader and reset returned memory for each episode; the MLP loader is incompatible. The [root README](../readme.md) gives a CPU demonstration command that needs no MLflow server.

For training options use `python scripts/ppo_lstm_stream_train.py --help`. Full training requires substantial compute and is not necessary to review the submission. Use a new checkpoint directory and record configuration, seed, timing and evaluation blocks. Research source checkpoints mentioned in video provenance are not all bundled.

## Approximations and limitations

- Sequence initial memory comes from the rollout policy, without burn-in or recomputation after every PPO update. Live memory also carries across policy/normalizer updates.
- Equal seeds need not yield identical asynchronously consumed map streams; distinct seeds need not yield unique geometry.
- Inference checkpoints cannot reproduce an exact training continuation.
- Tests exercise mechanics and finite episodes; they do not prove convergence or unlimited long-run stability. Observation-normalizer counters use finite-width integers, a concern for very long runs.
