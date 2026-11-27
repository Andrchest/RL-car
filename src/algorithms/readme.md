# Learning and inference modules

For the explanation without reading code, start with the [RL report](../../reports/assignment2.md) and [recurrent training reference](../../docs/LSTM.md).

| Module family | Role |
| --- | --- |
| `ppo`, `training`, `rollout`, `streaming_training` | Feed-forward PPO and streaming environment collection |
| `recurrent_ppo`, `recurrent_variants`, `recurrent_training`, `recurrent_rollout` | LSTM policies, sequence optimization and memory-aware rollout |
| `mixed_curriculum`, `mixed_recurrent_rollout` | Independent curriculum slots and level allocation |
| `map_pool`, `parallel_map_pool`, `streaming_maps` | Initial and rolling CPU map supply |
| `evaluation`, `recurrent_evaluation`, `fresh_validation` | Evaluation and fresh map manifests |
| `inference`, `recurrent_inference`, `checkpoint`, `normalization` | Policy loading, action selection and observation normalization |

MLP and recurrent checkpoint formats are not interchangeable. The submitted checkpoint is recurrent and inference-only. See the [README](../../readme.md) for the simplest way to use it.
