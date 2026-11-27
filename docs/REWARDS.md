# Rewards and episode semantics

[Documentation guide](README.md) · [Training protocol](LSTM.md)

Three configurations must be distinguished: the original environment reward modes, initial arrival training, and clean-driving fine-tuning. The names `stage1`/`stage2` in environment configuration are **not** the course Assignment 1/2 and do not by themselves enable the clean-driving training protocol.

## Formulas

Let `G` be one when the goal is first reached, `Δd` be previous minus current Euclidean goal distance, `dt` be the external step duration, `C` indicate at least one contact in that step, and `E` indicate the final step of an episode containing any contact.

| Configuration | Per-step reward |
| --- | --- |
| Legacy environment `stage1` | `100G + 2Δd - 2dt` |
| Legacy environment `stage2` | `100G - 2dt` |
| Streaming arrival training, L0–L2 | `100G + 2Δd - (100/60)dt - C - 50E` |
| Streaming arrival training, L3–L4 | `100G - (100/60)dt - C - 50E` |
| Selected clean-driving configuration, all levels | `100G - (100/60)dt - 15C - 50E` |

At `dt = 1/60 s`, the streaming time cost is about 0.02778 per step, not 100/60 per step. A continuous contact is penalized repeatedly. The one-time episode contact cost is paid at goal or timeout, including contact first detected on that final step. Progress shaping encourages movement toward the goal but does not guarantee preservation of the optimal sparse-reward policy under discounting and termination.

Legacy defaults have **no explicit contact penalty**; training overrides do. Speed, steering activity, distance travelled and closeness to a planned route are not directly rewarded. Reaching the goal is still rewarded after contact: clean arrival is the stricter evaluation and stopping criterion, not the only outcome receiving a goal bonus.

## Completion and bookkeeping

| Event | Behavior |
| --- | --- |
| Vehicle centre enters the goal disc, radius 1 m | Goal bonus once; substeps are checked to catch fly-bys |
| Contact with wall or obstacle | Physical impulse response; episode continues |
| 3600 external steps / 60 seconds | Timeout, no goal bonus |
| Step after completion | State frozen, all reward terms zero |

The goal step includes time, progress where enabled and applicable contact terms. `info["reward_terms"]` exposes the decomposition. The legacy formula has goal/progress/time terms; training can add contact terms.

## Metrics are not rewards

- **Ordinary goal rate:** fraction of all episodes reaching the goal.
- **Clean goal rate:** fraction of all episodes reaching the goal with zero contact-positive external steps.
- **Contact episode fraction:** fraction with at least one contact-positive step.
- **Contact steps:** number of external steps containing contact, not independent crashes.

A contact-free timeout is not a success. A goal after contact counts as ordinary success but not clean success. During streaming training, odd-seed L0 maps rotate the initial heading by 180 degrees; reaching the goal may involve reversing or turning around.

Reward coefficients are configurable through `RewardParams` and trainer flags. Changing mode/parameters can trigger recompilation; changing map geometry within the fixed array capacities does not require a new parameter configuration.
