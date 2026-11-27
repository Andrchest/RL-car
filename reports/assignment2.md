# Assignment 2 — Reinforcement Learning for Robotaxi

**Student and signature:** Andrei Polevoi

**Acknowledgement:** This project builds on the course-provided [IAEML assignment repository](https://github.com/InnoRL/IAEML-assignment). No classmate code was used.

[Watch the demonstrations](https://andrchest.github.io/RL-car/) · [Environment report](assignment1.md) · [Documentation guide](../docs/README.md)

## Objective and setup

The task is to reach the destination while avoiding obstacles. The vehicle environment, including its 43-component observation and two-dimensional acceleration/steering action, is described in `docs/ARCHITECTURE.md` and `reports/assignment1.md`. We used JAX, Equinox and Optax to train PPO policies in the simulated `RobotaxiEnv`, across five procedurally generated difficulty levels. Code includes both feed-forward and recurrent variants; the submitted checkpoint uses a recurrent policy.

## Algorithm and model

Proximal Policy Optimization (PPO) alternates between collecting trajectories using the current policy and updating the actor and critic using those trajectories. The actor chooses actions; the critic estimates the expected return to help calculate the advantage. PPO's clipped objective discourages overly large policy changes on the collected data; clipping is not a hard guarantee of small changes. Episode boundaries are respected during advantage calculation.

The actor objective maximizes `mean(min(ratio * A, clip(ratio, 1-epsilon, 1+epsilon) * A))`, where `ratio` compares new and rollout-policy action probabilities and `A` is the estimated advantage. Generalized Advantage Estimation combines temporal-difference residuals to balance bias and variance. A value loss trains the critic, while entropy regularization encourages exploration. Multiple minibatch passes reuse a rollout before collecting new on-policy data; this is why minibatch size changes both compute and the number of parameter updates.

The selected model has separate actor and critic networks, each with two encoder layers, an LSTM and a post-LSTM hidden layer (`separate-deep-encoder-heads`, width 256). LSTM memory persists within an episode and resets at episode boundaries. The training and inference implementations are in `src/algorithms/recurrent_ppo.py`, `recurrent_variants.py`, `recurrent_training.py` and `recurrent_inference.py`.

## Training protocol

A first training stage rewards reaching the goal, followed by a clean-driving stage initialized from a checkpoint. In the second stage the reward gives +100 for reaching the goal, penalizes time by 100/60 per simulated second, each contact-positive physical step by 15, and once per episode containing contact by 50; progress reward is disabled. Contact does not terminate the episode. The optimizer and curriculum restart when loading an inference checkpoint; this is not exact resumption.

The mixed-level curriculum runs 512 independent environment slots, unlocking levels based on training outcomes and increasing the sampling weight of levels with lower smoothed success. The second-stage allocation uses softmax temperature 0.03 and a minimum 5% probability per open level. The selected run uses rollout length 256, sequence length 64, minibatches of 128 sequences and learning rate 0.00005. Fresh validation runs on 512 maps per level, with new seeds per check. Early stopping requires at least 95% clean goals on each level in two consecutive checks. A clean goal means arrival without any contact-positive physical step; an idle or timed-out vehicle is not a success.

## Computational optimization

Training uses JAX vectorization and GPU compilation for parallel simulation and PPO, fixed-shape map arrays, streaming map generation on CPU, and prefetched fresh validation. Batched recurrent evaluation avoids an XLA lowering that had made large validation batches expensive to compile. A warm 2560-episode validation benchmark took about 17 seconds on the experimental machine; compilation, prefetch, logging and hardware affect total time. In an earlier separate shared-LSTM benchmark, increasing minibatch sequences from 16 to 128 reduced median PPO time per block from 3.014 to 0.611 seconds, but also reduced optimizer updates, so this is not an isolated hardware-only change and does not establish that larger batch always learns better. Details of the minibatch comparison are in `reports/lstm-minibatch-overnight-20261114.md`; the selected checkpoint and evaluation are documented in `reports/submission-model-protocol-20261125.md`.

## What the experiments established

| Question | Observation | Limit |
| --- | --- | --- |
| Does a larger recurrent minibatch reduce optimizer time? | In the shared-LSTM study, 16 → 128 sequences reduced median PPO-block time from 3.014 to 0.611 s | It also reduced update count and could learn more slowly per collected step |
| Does a smaller learning rate always reach clean-driving quality sooner? | Later matched pilots favored 0.00005 over 0.0001 for seed 43, but the time-to-threshold ordering reversed for seed 44 | No universal best learning rate was established |
| Is LSTM better than MLP? | Both produced goal-reaching examples; LSTM variants were explored further | Budgets and training conditions were not controlled well enough to claim superiority |
| Is two-stage learning necessary? | Warm-started clean-driving runs achieved strong results | A one-stage impossibility claim was not tested |

The [minibatch study](lstm-minibatch-overnight-20261114.md) records the controlled historical configuration and measurements. The submission includes the selected-model evaluation rather than the full private MLflow database or every experimental checkpoint.

## Selected checkpoint and evaluation

The selected `submission/robotaxi-recurrent.eqx` is an inference checkpoint (model and normalizer, not optimizer or environment state), SHA-256 `d30b490de0ca7c7f87ad37a98de5ff6a35855274e0b83a35479e5339675bbf54`. Selection was fixed before the evaluation in `reports/submission-model-protocol-20261125.md`. On an unused seed block 605000–605511, 512 maps per level, the evaluation yielded:

| Level | Ordinary goal | Clean goal | Episodes with contact |
|---|---:|---:|---:|
| L0 | 100% | 100% | 0% |
| L1 | 100% | 100% | 0% |
| L2 | 100% | 99.61% | 0.39% |
| L3 | 100% | 98.44% | 1.56% |
| L4 | 99.41% | 95.51% | 3.91% |

L4 clean is 489/512; its approximate 95% Wilson interval includes values below 95%. These are finite samples from the same map generator, not a safety guarantee; distinct seeds do not guarantee distinct geometry. A contact-positive step is not necessarily a separate collision. The source checkpoint was selected after multiple experiments, and clean success on all possible maps is not established. Full per-episode evidence is in `reports/submission-model-evaluation-20261125/`.

## Reproducing the demonstration

Install the dependencies described in the repository README. On a CPU, with no MLflow server:

```bash
JAX_PLATFORMS=cpu python scripts/recurrent_record_demo.py \
  --checkpoint submission/robotaxi-recurrent.eqx --level 3 --seed 605000 \
  --out /tmp/robotaxi-demo.json
JAX_PLATFORMS=cpu python scripts/ppo_replay_precompute.py \
  /tmp/robotaxi-demo.json /tmp/robotaxi-snapshots.json
python scripts/render_replay_video.py /tmp/robotaxi-snapshots.json /tmp/robotaxi-demo.mp4
```

The output paths must not already exist. `ffmpeg` and pygame are needed for MP4 rendering. Examples are catalogued in the [demonstration notes](../demos/README.md), including before/after fine-tuning on the same map, MLP and LSTM on the same map, and clean/contact episodes of the selected model. These are selected individual episodes, not a statistical evaluation; the architecture training conditions are not matched. Numerical trajectories can differ between computing platforms and evaluation batching.

## Author's reflection

The second assignment required reinforcement-learning experiments to teach the robotaxi to reach its destination. I discussed possible algorithms with another AI agent and chose PPO as a suitable option. I already had some experience with RL: I had heard of PPO and had a general understanding of its mathematical basis, but I had not studied it deeply or applied it in practice before.

I worked on the project with an AI agent. I would usually describe a problem and ask it to suggest an approach, then ask how the proposal was supposed to work and why it might help. We would either change the proposal or agree on it and move on to implementation. The agent wrote code, ran experiments and collected results, while the important decisions and direction of the work went through me. I found this useful: the agent could suggest established approaches, and I could question and adjust them to fit my goals.

Initially, my goal was to teach the car to reach the destination on difficult levels. After we obtained models that could reach the goal reliably on our validation sets, I set a stricter objective: reaching it without touching obstacles. I also wanted to move on to moving obstacles, but did not have time to do so in this project.

We first trained MLP models, then explored LSTM models to investigate a policy with memory. We compared architectures, including separate actor and critic networks, and varied minibatch size and learning rate. This made the influence of hyperparameters on both the progress and speed of training much more concrete for me. We eventually obtained strong LSTM models, but I would not claim that they are conclusively better than the MLP models under equal conditions without a further controlled comparison.

Separate actor and critic networks seemed interesting because the two components solve different tasks. This architecture was promising in our experiments, although it requires more computation. In the future, I would try making the networks different sizes—for example, making the actor or critic smaller—and examine the effect on quality and speed.

I found multi-stage training particularly interesting. First, we taught the model to reach the goal, using an additional reward for progress towards it on the easier levels. We then took a saved model and fine-tuned it with a stronger contact penalty. In the second stage, our strict success criterion was reaching the goal without contact, while the reward accounted for reaching the goal, time and contacts. This helped me understand the value of transferring skills between stages: a new objective can start from a model that already knows how to control the car and reach the destination. This approach produced models with a high rate of clean arrivals in our experiments. It does not prove that achieving the same result in one stage is impossible; we did not establish that experimentally.

One of my main difficulties was choosing architectures and hyperparameters. I do not yet have enough intuition to predict which settings will work well or how to find them with little time. We tried different options and examined learning curves, but I still want to understand how to organise an efficient search when only a small fraction of a full training budget is available for tuning.

I also learned to use MLflow in practice: examining run parameters, comparing results and analysing graphs. At first there were many metrics and graphs, some of which added noise rather than helping with decisions. Gradually, I developed a better understanding of which measurements I actually needed.

Working with an AI agent let me spend more time investigating architectures, approaches and results. I trusted the agent considerably, but I checked learning curves and watched videos of the resulting behaviour. For a higher-stakes project or a research publication, I would check the implementation more carefully: read important parts of the code, perhaps write some components myself, and reproduce experiments more rigorously. Even when graphs and videos look plausible, errors may remain in the implementation or measurements.

Overall, the project was a valuable experience. I gained a more practical understanding of PPO, multi-stage training, checkpoints and experiment analysis. I still have many questions, particularly about architecture choice and efficient hyperparameter search. In the future, I would like to extend the environment and train an agent to deal with moving obstacles.
