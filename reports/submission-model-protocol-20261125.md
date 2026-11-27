# Selected model: selection and held-out evaluation

[RL report](assignment2.md) · [Documentation guide](../docs/README.md)

## Selection before testing

The candidate was fixed before the evaluation below: the last completed run in the series that met the existing two-consecutive-check clean-goal criterion, seed 44 at learning rate 0.00005. The original checkpoint filename was `validation-173394520.eqx`. This was a pragmatic choice after earlier experiments, not evidence that this architecture or seed is best.

| Item | Value |
| --- | --- |
| Bundled checkpoint | `submission/robotaxi-recurrent.eqx` (repository root) |
| SHA-256 | `d30b490de0ca7c7f87ad37a98de5ff6a35855274e0b83a35479e5339675bbf54` |
| Training seeds | Initial maps 0–255; streaming start 14000000 |
| Training-time fresh validation | Start 850000 |
| Later held-out evaluation | Seeds 605000–605511 on each of five levels |
| Evaluation size | 512 episodes per level, 2560 total |
| Evaluator | `scripts/ppo_fresh_checkpoint_compare.py`, batched GPU evaluation |

The research journal had no explicit prior use of this test block. Distinct seeds do not guarantee unique geometry. This test was not used to select the submitted model and must not now be reused to choose another model. A subsequent selection requires new held-out data.

## Results

| Level | Goal rate | Clean goal rate |
| --- | ---: | ---: |
| L0 | 100% | 100% |
| L1 | 100% | 100% |
| L2 | 100% | 99.61% |
| L3 | 100% | 98.44% |
| L4 | 99.41% | 95.51% |

On L4, 509/512 reached the goal, 489/512 reached it without contact, and 20/512 had contact. Mean time to goal among successful L4 episodes was 7.43 seconds. These are contact-positive episodes, not independent crash counts. For L4 clean success, the approximate 95% Wilson interval is **93.35–96.99%**. It includes values below 95%; the result is not a universal success or safety guarantee.

## Evidence and reproduction boundaries

[Evaluation artifacts](submission-model-evaluation-20261125/) include `candidate.json` (aggregate metrics), `candidate.jsonl` (per-episode outcomes) and `manifest.json` (map identities). Manifest SHA-256: `b01715c0807536b7e88d62facc4d99ff32a2c344aee27bd221ae197f02b8667c`.

The comparison script explicitly requests a GPU; it is not a CPU reproduction command. The [root README](../readme.md) instead provides CPU inference and replay using the bundled checkpoint. CPU replay and batched GPU evaluation can diverge numerically, so an individual contact count may differ. Checkpoint weights and normalizer are included, but exact training-resumption state and all research checkpoints are not.
