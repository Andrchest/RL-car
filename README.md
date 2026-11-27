# Robotaxi demonstrations

These are selected examples, not aggregate evaluations. Contact counts are contact-positive physical steps, not numbers of independent collisions. All videos are rendered from action-replay snapshots by `scripts/render_replay_video.py`; the renderer uses 20 frames per second for snapshots collected at approximately three simulation steps per frame. Numerical execution can differ between CPU and batched GPU evaluation.

## Before and after clean-driving fine-tuning

Same map and initial state: level 3, seed 600001. Both use `separate-deep-encoder-heads` LSTM policies. The second policy is fine-tuned from the first policy's checkpoint but also differs in training seed and experience.

- `comparison-stage1-level3.mp4` / `.json`: first-stage seed42 checkpoint `checkpoints/combined-mixed-200m-seed42-20261114/validation-140137315.eqx`; reached goal in 346 physical steps, 21 contact-positive steps.
- `comparison-stage2-level3.mp4` / `.json`: clean-stage seed43 checkpoint `checkpoints/overnight-stage2-softmax03-fresh-seed43-lr0003-20261115/validation-180190784.eqx`; reached goal in 467 steps, no contact.

## Different architectures

- `comparison-mlp-level3.mp4` / `.json`: MLP streaming checkpoint `stream256-seed42/stream-policy.eqx`, level 3 seed 600001; reached goal in 302 steps, one contact-positive step. The MLP checkpoint is outside the current repository and is not required to play this recorded video.
- Compare with `comparison-stage1-level3.mp4` on the same map. This is an illustrative example; training conditions and checkpoints are not matched, and it is not evidence of general MLP/LSTM superiority.

## Selected model: clean and contact examples

Both use `submission/robotaxi-recurrent.eqx` on level 4. Different maps are intentionally used to illustrate different outcomes.

- `final-clean-level4.mp4` / `.json`: seed 605000, goal in 626 steps, no contact.
- `site-final-contact-605320.mp4` / `final-contact-605320.json`: seed 605320, goal in 393 steps, 13 contact-positive steps; goal is reached, but it is not a clean goal. The `-sensors.mp4` variant shows LiDAR and direction to goal. The previous seed 605093 example is retained separately. These seeds were selected after inspecting evaluation results, so do not use the video examples as independent testing.

The existing `submission-recurrent-level3.mp4` illustrates the selected model on level 3 seed 605000. Full candidate evaluation and uncertainty are recorded separately in `reports/submission-model-protocol-20261125.md`.

## Replaying

```bash
JAX_PLATFORMS=cpu python scripts/ppo_replay_precompute.py demos/comparison-stage1-level3.json /tmp/stage1-snapshots.json
python scripts/render_replay_video.py /tmp/stage1-snapshots.json /tmp/stage1.mp4
```

The second command requires pygame and `ffmpeg` and refuses to overwrite an existing output. Video playback and visual presentation require student review before submission.
