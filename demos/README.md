# Demonstrations

## [▶ Open the video gallery](https://andrchest.github.io/RL-car/)

The gallery uses the project's actual Canvas renderer. **Enable LiDAR** adds sensor rays and the goal-direction arrow. These are selected episodes: they explain behavior, not average performance. Contact counts below mean contact-positive external physics steps, not separate crashes.

## What to watch

| Example | Level / seed | Goal | External steps | Contact steps | Purpose |
| --- | --- | --- | ---: | ---: | --- |
| Initial arrival-stage LSTM | L3 / 600001 | Yes | 346 | 21 | Arrives but touches obstacles |
| Fine-tuned LSTM | L3 / 600001 | Yes | 467 | 0 | Same map, clean arrival |
| MLP | L3 / 600001 | Yes | 302 | 1 | Alternative policy architecture |
| Selected model, clean case | L4 / 605000 | Yes | 626 | 0 | Successful difficult-map example |
| Selected model, contact case | L4 / 605320 | Yes | 393 | 13 | Arrival is not always clean |

The fine-tuned policy originates from the initial policy's checkpoint but differs in seed and further training experience. MLP/LSTM conditions are not matched. Neither comparison isolates causation or demonstrates architectural superiority. Final-model video seeds were selected after inspecting outcomes; the [held-out aggregate evaluation](../reports/submission-model-protocol-20261125.md), not these videos, measures performance.

## Files and checkpoint provenance

| Recording stem | Source |
| --- | --- |
| `comparison-stage1-level3` | Research checkpoint `combined-mixed-200m-seed42-20261114/validation-140137315.eqx` |
| `comparison-stage2-level3` | `overnight-stage2-softmax03-fresh-seed43-lr0003-20261115/validation-180190784.eqx` |
| `comparison-mlp-level3` | External research run `stream256-seed42/stream-policy.eqx` |
| `final-clean-level4`, `final-contact-605320` | Bundled `submission/robotaxi-recurrent.eqx` |

Action recordings are `.json`. Gallery videos use the `site-` prefix and optional `-sensors` suffix before `.mp4`. Research checkpoints in the first three rows are not bundled, but their recorded actions/videos remain available. Older simple-render videos and the replaced contact case are retained for provenance, not shown as the preferred gallery examples.

## Replay and render

Run from the repository root, using unused output paths:

```bash
JAX_PLATFORMS=cpu python scripts/ppo_replay_precompute.py demos/comparison-stage1-level3.json /tmp/stage1-snapshots.json
python scripts/render_replay_video.py /tmp/stage1-snapshots.json /tmp/stage1.mp4
```

The simple renderer needs pygame and `ffmpeg`. For the website's Canvas appearance, install Selenium and provide Firefox/geckodriver, then use:

```bash
python scripts/render_site_replay.py /tmp/stage1-snapshots.json /tmp/stage1-site.mp4 --sensors
```

Omit `--sensors` to hide overlays. The script defaults to snap browser/driver paths used on the preparation machine; `FIREFOX_BINARY` overrides Firefox. Numerical replay can differ from batched GPU evaluation. To generate new actions from the bundled policy, follow the [root README](../readme.md#run-the-trained-model-without-mlflow).
