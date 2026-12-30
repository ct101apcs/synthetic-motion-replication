# Part 1: replication

`run.sh` trains and evaluates five runs. Short names are used in all results.

| Name | Training |
|---|---|
| `base` | none |
| `real-s0`, `real-s1`, `real-s2` | Lei et al.'s VELOCITY task, three training seeds |
| `shuffled-a` | answers permuted across the 1,000 records (permutation 0, training seed 2) |
| `shuffled-b` | a second permutation (permutation 1, training seed 0) |

| Folder | File | What it does |
|---|---|---|
| `data/` | `prepare_data.sh` | gets the generator and TOMATO, renders the synthetic clips |
| | `complete_training_set.py` | completes the released 655 training records to 1,000 |
| | `make_heldout_set.py` | 217 questions on 150 new scenes |
| `train/` | `train_grpo.py` | LoRA + GRPO on one condition |
| | `training_data.py` | prompts, frames, rewards and the control conditions |
| | `video_grpo.py` | adds video input to TRL's GRPO trainer |
| | `check_run.py` | says whether a control run is usable, and stops collapsed runs |
| | `merge_adapter.py` | merges an adapter for evaluation |
| `analyze/` | `collect_items.py` | keeps only the fields the analysis needs |
| | `accuracy.py` | accuracy, and what the answer mix alone would give |
| | `reversal_paired.py` | the order-based test |

**A trap worth knowing.** With top-p or top-k sampling in the rollouts, vLLM's log-probabilities are renormalised over the kept tokens. TRL's importance-sampling ratio then fell to about 0.04 and scaled every gradient by it. Training ran without errors but hardly learned. We sample with temperature only.
