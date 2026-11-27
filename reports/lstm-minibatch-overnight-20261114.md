# Shared LSTM PPO minibatch comparison — 2026-11-14

[RL report](assignment2.md) · [Documentation guide](../docs/README.md)

This is historical evidence for the minibatch experiment, not the selected model's evaluation. Run IDs identify original MLflow records; that database and temporary profiling logs are not bundled.

## Protocol

Five independent runs, each 200M physical steps, seed 42, baseline shared actor-critic LSTM 256, 512 environments, rollout 256, recurrent chunks 64, four epochs, burn-in zero, reward and the original training-success curriculum. Only minibatch sequence count and, for the final additional hypothesis, learning rate differ. Historical baseline `08d00d2f61ee4fd3bfdb056873490419` suffered system instability, so a fresh batch-16 control was run. Equal seeds do not imply identical streamed training maps. Validation uses the same 100 fixed maps per level and is not independent test evidence. No clean-goal metric is available; no-contact counts include failed trips.

Runs were sequential, each launched through `scripts/guarded_lstm_run.py`, with safety checks and no overlapping GPU training. The temporary external profiling wrapper synchronizes JAX boundaries; this is an intervention and can affect overlap, but was applied consistently. Full timing log for batch 32/64/128: `/tmp/lstm-minibatch-full-20261114.log` (temporary and not durable). MLflow duration below starts after initial map preparation, includes compilation, validations and checkpointing. End-to-end launch times are available for batch 32/64/128 from FULL_START/FULL_DONE: 27:27, 21:37, 18:29. External synchronized measurements show batch-16 and lr-0.0006 control map preparation took 12.19s and 12.08s respectively, but complete launcher-wall times for those controls were not captured in a durable log.

## Speed and outcomes

| Minibatch sequences | LR | Run ID | Status | MLflow wall | PPO median/block | Rollout median/block | Final success L0–L4 (%) | No-contact L3/L4 (out of 100) |
|---:|---:|---|---|---:|---:|---:|---|---|
| 16 | 0.0003 | `17de23deafc94a98bb1878743f2c31d6` | FINISHED | 38:21 | 3.014 s | 0.997 s | 96/100/100/97/88 | 66/56 |
| 32 | 0.0003 | `9db4462d2b254877840cae7baf39d46f` | FINISHED | 27:08 | 1.714 s | 0.991 s | 100/99/99/97/95 | 71/62 |
| 64 | 0.0003 | `060532511fa84cd79a1e60598aa582a6` | FINISHED | 21:15 | 0.973 s | 0.998 s | 100/100/99/97/90 | 69/46 |
| 128 | 0.0003 | `f25b1bae576f46d2bc00e2cabb16cbdf` | FINISHED | 18:10 | 0.611 s | 0.996 s | 100/100/100/96/96 | 73/66 |
| 128 | 0.0006 | `f27a624405b84cedafc345435eaf4d20` | FINISHED | 18:06 | 0.610 s | 0.996 s | 100/99/99/100/95 | 65/59 |

Each run completed 510 PPO blocks at approximately 200.3M steps. The minibatch setting counts chunks, each 64 consecutive policy decisions. Batch 16/32/64/128 use respectively 512/256/128/64 gradient updates per PPO block at four epochs; numerical equivalence is not implied. Optimization times exclude the first compilation in the median; wall times include initial compilation.

## Validation progress, wall time and success

Rows display `minutes since MLflow start: L0/L1/L2/L3/L4 success %`; 100 validation episodes per level. MLflow starts after preparation and these are sparse measurement points, not exact quality attainment times.

| Steps M | Batch 16 | Batch 32 | Batch 64 | Batch 128 | Batch 128, LR 0.0006 |
|---:|---|---|---|---|---|
| 20 | 4.6: 70/65/58/21/22 | 3.5: 93/85/74/28/28 | 2.9: 48/57/40/16/6 | 2.6: 19/26/8/1/0 | 2.6: 28/27/28/10/8 |
| 40 | 8.3: 95/96/96/82/78 | 6.1: 99/99/98/84/84 | 4.9: 71/55/74/54/49 | 4.3: 48/27/30/12/12 | 4.3: 64/53/52/31/21 |
| 60 | 12.0: 98/100/99/91/85 | 8.7: 100/98/99/94/94 | 6.9: 100/97/97/94/93 | 6.0: 97/81/88/67/59 | 5.9: 98/96/90/87/76 |
| 80 | 15.9: 100/100/95/91/91 | 11.4: 100/99/96/91/91 | 9.0: 99/100/98/88/83 | 7.9: 100/100/97/92/87 | 7.8: 98/100/97/90/74 |
| 100 | 19.6: 100/100/99/99/92 | 14.1: 100/98/98/94/86 | 11.0: 99/100/96/90/91 | 9.6: 100/100/100/96/94 | 9.5: 100/99/100/92/83 |
| 120 | 23.4: 99/99/96/91/91 | 16.7: 100/99/98/86/93 | 13.1: 98/97/95/84/79 | 11.3: 100/100/98/93/89 | 11.2: 100/99/95/92/87 |
| 140 | 27.1: 95/99/96/82/89 | 19.3: 100/100/99/95/97 | 15.1: 98/100/100/96/98 | 13.0: 100/100/100/95/89 | 12.9: 100/99/100/97/97 |
| 160 | 30.9: 100/99/96/81/77 | 21.9: 100/100/99/99/94 | 17.1: 92/99/100/92/94 | 14.7: 100/100/100/98/93 | 14.7: 100/100/100/95/98 |
| 180 | 34.6: 100/100/97/81/79 | 24.5: 100/99/97/91/89 | 19.1: 100/100/98/91/89 | 16.4: 100/98/100/92/92 | 16.4: 99/99/100/97/95 |
| 200 | 38.3: 96/100/100/97/88 | 27.1: 100/99/99/97/95 | 21.2: 100/100/99/97/90 | 18.1: 100/100/100/96/96 | 18.1: 100/99/99/100/95 |

The 128/0.0006 run first achieved >=95% on every level at 140M (~12.9 min since MLflow start), and repeated it at 160M and 180M. The same criterion was first reached at 140M in batches 32 and 64, and at 200M in batch 128/0.0003. Batch 16 did not meet it at the ten observed validations. First reaching and maintaining the threshold are different claims; sparse repeated evaluation on one fixed set and one training seed limits confidence. Validation levels contain 100 episodes, so one episode corresponds to one percentage point.

## Additional hypotheses and limitations

1. **Batch 128, double learning rate:** fewer optimizer updates per experience might slow improvement; a moderately larger learning rate might compensate. The additional guarded smoke and 200M run tested this. The observed high-LR run attained the >=95% threshold earlier and maintained it across several checks, but final contact-free rates did not uniformly improve. One seed cannot establish causation or rule out instability; inspect KL/gradient metrics and repeat seeds on held-out maps.
2. **Reduce PPO epochs from four to two:** almost certainly reduces optimizer work per rollout, but it could reduce sample efficiency and the recurrent trainer hardcodes four epochs. Skipped: no strong evidence it improves time-to-quality, and changing the trainer during this overnight batch would confound the controlled comparison. Measure separately with logged configuration and tests before a full run.
3. **Increase recurrent sequence length to 128:** might reduce number of chunks and gradient steps while increasing temporal horizon, but increases per-batch memory and changes recurrent gradient behavior; total speed and quality are unknown. Skipped pending controlled profiling.

No architecture was removed and no submitted artifact or environment reward was changed. Results are from fixed validation only. The later selected-policy experiment records clean-goal outcomes jointly and uses a separate held-out block; see the [selection protocol](submission-model-protocol-20261125.md). Recurrent hidden-state staleness remains an approximation. Checkpoint inference files are not exact resumable training states.
