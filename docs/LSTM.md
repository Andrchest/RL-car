# Recurrent PPO streaming prototype

This is separate from the feed-forward PPO and its checkpoints. `scripts/ppo_lstm_stream_train.py` uses a tanh encoder, a shared single LSTM (default width 256), and separate linear actor/critic heads. Observations and actions are unchanged.

By default each level has a separate live environment bank and LSTM hidden/cell state per lane. Memory is reset when that lane terminates or truncates; the terminal observation is evaluated before reset. Recurrent PPO stores the memory before each decision and replays entire consecutive sequences (default 64 decisions) with episode-start masks. PPO minibatches shuffle whole sequences. GAE stops at all episode boundaries and the 60-second horizon is treated as terminal, matching the MLP trainer.

## Independent mixed-level slots

`--mixed-slots` is an opt-in alternative to both legacy bank sampling and `--progressive-curriculum`. It maintains one set of lanes with independent level and episode state. At the end of a lane's episode, its new level is sampled from the current probability distribution and its map from that level's live pool; other lanes continue. Each physical step uses that lane's level's reward settings. A fixed-length rollout still freezes the policy and normalizer; after PPO the live states and memory continue rather than all resetting.

L0 starts unlocked. Per-level EMA starts with the level's first outcome and subsequently uses `0.99 * old + 0.01 * goal`. After every 512 total completed episodes, the newest level unlocks the next one if its EMA is at least 0.85 and it has at least 100 completed episodes. Unlocking is irreversible. At each refresh every previously opened level has a 0.05 floor; the remaining mass is distributed among the newest level (weight 1) and older levels (weight `max(0, (0.85 - EMA) / 0.85)`). Locked levels have zero probability. Simultaneous completions are processed in stable lane-index order; all their outcomes are processed before replacements are sampled, using the final probability distribution for that step.

MLflow records per-level new assignments, completed episodes, physical steps, end-of-rollout slot occupancy, EMA and sampling probability. An assignment probability is not a guaranteed fraction of slots or physical steps. Nonzero levels may take longer to occupy if few episodes finish. The live pool snapshot changes at rollout boundaries. No completed-level metrics or validation results influence the policy directly except through the described training-outcome curriculum.

The initial hidden state of a truncated sequence comes from the rollout policy and is not recomputed after each PPO update. It may be stale during optimization; there is no burn-in. Similarly, live memory carries across policy and observation-normalizer updates. These are approximations, not exact history replay. No convergence or advantage over MLP is implied.

The script uses the same level reward configurations, rolling map strategy, validation seeds, and 95% stopping rule as the current streaming MLP. For L0 odd map seeds rotate the starting vehicle away from the goal. Validation logs goal success, time, speed and contact-positive steps. `eval/levelN/clean_goal_rate` is the fraction of all validation episodes that both reach the goal and have zero contact-positive steps; a contact-free timeout is not a clean goal. A contact-positive step is not an independent collision.

The `separate-deep-encoder-heads` architecture uses independent actor and critic, each with two encoder layers, one LSTM and one post-LSTM hidden layer. It is selectable independently of curriculum. The checkpoint stores policy and observation normalizer for inference, not a resumable optimizer, environment, curriculum or RNG state.

## Clean-driving stage (opt-in)

`--stage2-clean --mixed-slots --init-checkpoint PATH` starts a **new** training run from a trusted recurrent inference checkpoint. Explicit `--architecture` and `--hidden-width` must match the source. It loads the model and observation normalizer; optimizer, RNG, environment, map pools, and curriculum start fresh. The source path, SHA-256, original step and seed, and resets are recorded. It is not an exact resume.

This stage keeps the goal bonus (+100), time cost (100/60 per second), and one-time contact episode penalty (−50); it raises the contact-step penalty from −1 to −15 and removes distance-progress reward on all levels. `--stage2-contact-penalty VALUE` optionally sets a different positive per-step contact penalty; the default remains 15 and the value is logged in MLflow. Contact does not terminate the episode. Mixed curriculum and validation success mean **goal reached and zero contact steps**; ordinary success and contact metrics are also logged. Curriculum restarts at L0 with the same EMA, 512-completion refresh, 100-episode minimum, and 0.85 unlock described above. For new clean-stage runs, level assignment uses softmax of `1 - EMA` at temperature 0.03 over open levels, with a 5% floor per open level; no level receives a special newest-level weight. An unopened level starts at EMA 0 until its first episode, so it may initially dominate sampling. With early stopping enabled, the first validation at which all five clean-goal rates reach 0.95 stops training; `--budget-only` disables this stop. These criteria use fixed validation maps and do not prove independent-map generalization.

### Fresh batched validation (opt-in)

For clean-stage mixed-slot runs, `--fresh-validation --validation-maps-per-level 512 --validation-batch-size 2560` uses a batched recurrent evaluator for all five levels, rather than the legacy fixed 100-map validation. A low-priority spawned CPU process prepares fresh map specs and initial states while PPO runs. One set is queued with bounded backpressure; if the next set is not ready when needed, validation waits and logs `perf/validation_prefetch_wait_seconds`. By default each run starts at seed 500000; `--fresh-validation-seed-start` chooses another start within [500000, 1000000). Successive checks use consecutive disjoint seed blocks below 1000000, separate from initial training, legacy fixed validation, the reserved 400000-range test, and streaming training. `--train-stream-seed-start` separately changes the streaming training start (default 1000000); it does not change the initial training maps 0–255. Runs with the same validation start deliberately reuse the same fresh-validation sequence for paired comparisons; these are not an independent final test. The operator must choose non-overlapping ranges across experiments when new maps are required. Exhaustion fails explicitly rather than crossing into training seeds.

Each check saves `validation-<physics_steps>.jsonl` in the checkpoint directory and logs it under MLflow `validation/episodes`, together with the map manifest under `validation/manifests`. Records contain level, seed, map SHA-256, goal and completion status, clean goal, contact steps, time, speed and episode return. Evaluation uses float32 matmul precision. Numerical trajectories may differ from the legacy evaluator because JAX uses different GPU kernels; compare checkpoints with the same evaluator and maps. Legacy validation is unchanged unless this flag is used.

`--validation-stop-checks 2` requires two consecutive successful checks, on different fresh sets, instead of the clean-stage default of one. It reduces reliance on a single lucky draw but is not a statistical guarantee, especially under repeated checks. `--budget-only` disables early stopping. The first check for a new batch shape includes JIT compilation. A standalone 2560-map benchmark measured roughly 17 s warm GPU evaluation; actual training, CPU prefetch, compilation and artifact logging can add time and contend for resources. The background generator currently uses one CPU worker, not the four used in the separate 13 s generation benchmark.

Example for the previously selected first-stage checkpoint (choose a new, unused output directory):

```bash
XLA_PYTHON_CLIENT_PREALLOCATE=false JAX_PLATFORMS=cuda,cpu \
  ../.venv/bin/python scripts/guarded_lstm_run.py --interval 5 -- \
  ../.venv/bin/python scripts/ppo_lstm_stream_train.py \
  --checkpoint-dir checkpoints/stage2-clean-fresh-example --run-label stage2-clean-fresh \
  --stage2-clean --mixed-slots \
  --init-checkpoint checkpoints/combined-mixed-200m-seed42-20261114/validation-140137315.eqx \
  --seed 42 --architecture separate-deep-encoder-heads --hidden-width 256 \
  --num-envs 512 --rollout-length 256 --sequence-length 64 --minibatch-sequences 128 \
  --learning-rate 0.0006 --initial-maps-per-level 256 --rolling-maps-per-level 1024 \
  --fresh-validation --validation-maps-per-level 512 --validation-batch-size 2560 \
  --validation-stop-checks 2 --validation-every-steps 20000000 \
  --max-episode-steps 3600 --startup-map-workers 4 --checkpoint-every-updates 10 \
  --max-physics-steps 200000000 --async-mlflow
```

The command starts a new run, not an exact continuation. Ensure the local LLM server is stopped and GPU/RAM are otherwise idle. MLflow must be available; output checkpoints are not overwritten.

A possible later experiment would terminate an episode at first contact; that is not implemented or enabled by this stage.

`lstm-stream-policy.eqx` contains model and normalizer for inference; it is **not resumable training state**. Use `algorithms.recurrent_inference.load_recurrent_policy` and `recurrent_action`, maintaining the returned memory separately for each episode and resetting it at episode boundaries. Do not load this checkpoint using the MLP loader. The existing MLP path remains unchanged.

Short smoke tests exercise mechanics, not learning quality or long-run stability. Several first-stage recurrent runs have since completed, including mixed-slot combined-architecture runs to 200M physical steps; their results and constraints are recorded in MLflow and the learning journal. The clean-driving stage is a separate experiment and has not yet undergone long training.
