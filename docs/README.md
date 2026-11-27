# Documentation guide

## Recommended reading order

1. [Project overview](../readme.md): what was built, main results, [video gallery](https://andrchest.github.io/RL-car/) and local setup.
2. [Assignment 1 report](../reports/assignment1.md): environment design, historical measurements, limitations and the author's reflection.
3. [Assignment 2 report](../reports/assignment2.md): PPO, training stages, optimization, final evaluation and reflection.
4. Use the references below only when more detail is needed. The two reports are the primary coursework narrative.

## Technical references

| Document | Answers |
| --- | --- |
| [Architecture](ARCHITECTURE.md) | How do maps, physics, observations, policy and browser fit together? What are the 43 inputs? |
| [Physics](PHYSICS.md) | How do steering, wheel forces, braking, reverse and collision impulses work? |
| [Maps](MAPS.md) | How are five difficulty levels generated and validated? What does reachability mean? |
| [Rewards](REWARDS.md) | Which reward was used in each stage? What counts as a clean goal? |
| [LSTM](LSTM.md) | How are recurrent sequences, mixed-level slots, validation and warm starts handled? |
| [Testing](TESTING.md) | What was tested, how can checks be repeated, and what remains unverified? |
| [MLflow](MLFLOW.md) | What is logged and how should experiments be compared? Optional for inference. |

## Evidence and provenance

- [Selected-model protocol](../reports/submission-model-protocol-20261125.md): selection rule, checkpoint hash, held-out seeds and uncertainty.
- [Minibatch experiment](../reports/lstm-minibatch-overnight-20261114.md): a historical shared-LSTM study, not the selected model's full training history.
- [Demonstration notes](../demos/README.md): exactly which episodes and checkpoints appear in the videos, including selection limitations.
- `instructions/`: abbreviated course-provided material retained for provenance, not a complete current grading specification.
- `demos/archive/`: notes on obsolete recordings; not part of the active demonstration set.

## Terms used consistently

**Assignment 1/2** identify coursework deliverables. **Arrival/clean-driving stage** identify the internal learning sequence. Legacy reward modes also use the strings `stage1`/`stage2`, but are not equivalent to either distinction. **External physics step** is one 1/60-second environment step, internally split into four substeps. **Policy decision** may repeat an action for several external steps.

Historical timing tables describe the original machine/configuration; rerunning commands on current code or different hardware need not reproduce their exact values. Published evaluation JSON/JSONL is evidence, not a requirement to read raw data before understanding the reports. Research checkpoints and the original MLflow database are not all bundled.
