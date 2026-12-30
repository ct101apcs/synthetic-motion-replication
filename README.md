# Replicating a synthetic-motion training result, and finding where the training acts

This repository replicates one result from [Lei et al., *Diagnosing and Selecting Synthetic Motion Tasks for Video RLVR*](#reference) (Findings of EMNLP 2026), then looks inside the trained models.

The authors train Qwen3-VL-2B with reinforcement learning on synthetic clips of moving shapes. In the VELOCITY task the model says whether an object accelerates, decelerates or keeps a constant speed. Accuracy on the velocity & frequency questions of TOMATO, a benchmark of real videos, rises from 20.5% to 46.2%.

## Summary

- **The gain replicates.** We get 16.5% → 35.9–39.5% over three training runs.
- **Most of the gain does not need correct labels.** Training on the same clips with shuffled answers gives 42.2% and 47.3%. The base model answers "Constant speed." on 67% of the questions, where it is right for 8%. All five trainings cut that habit to 7–29%. Always answering "Accelerating." scores 41.0%.
- **A smaller part does need them.** We compare each clip with its reversed version, which cancels every answer habit that ignores frame order. Only the real labels improve this measure (AUC 0.699, against 0.649 for the base model and 0.655 for the second shuffled run).
- **That part comes mostly from the first half of the network.** Applying the weight update only in layers 0–13 reproduces 76–80% of it. Layers 14–27 alone reproduce 7–12%.

![Accuracy on real videos and synthetic clips, and use of frame order](figures/fig1_replication.png)

*Left and middle: mean ± SD over three sampling seeds. Right: AUC with a 95% bootstrap interval for each model. The intervals overlap because the clips are few; the models are compared on the same clips, and those paired differences are in the table below.*

## Part 1: replication with a shuffled-label control

| Trained on | Velocity & frequency (TOMATO) | New synthetic clips |
|---|---|---|
| nothing (base model) | 16.5 ± 1.5 | 21.2 ± 0.9 |
| real labels, three runs | 39.5 / 35.9 / 39.5 | 72.4 / 71.6 / 72.7 |
| shuffled labels, two runs | 47.3 / 42.2 | 49.5 / 51.2 |
| always "Accelerating." | 41.0 | 46.1 |

The shuffled runs keep the clips, the prompts, the option orders and the overall answer mix. Only the link between a clip and its answer is removed. They gain as much on TOMATO, but do not learn the training task: on new synthetic clips they stay near the score of a constant answer.

| Difference in reversal-paired AUC on TOMATO | [95% CI] |
|---|---|
| real labels − base | +0.051 [+0.029, +0.073] |
| real labels − shuffled, run 1 | +0.069 [+0.040, +0.099] |
| real labels − shuffled, run 2 | +0.045 [+0.021, +0.070] |

**How the test was chosen.** For the first shuffled run we had fixed a different test in advance, the plain AUC on the original clips. It was not met: real − shuffled was +0.027 [−0.005, +0.059]. We defined the reversal-paired score after seeing that. We then fixed it in advance for the second shuffled run, where it was met.

**What this says about the paper.** The headline accuracy gain is real, but it is not evidence that the model learned to judge speed changes. The paper reports a randomized-label control that fails (−0.30 points on average). It does not say which task, how the labels were randomized, or whether the answer mix was kept, so we cannot tell why it differs from ours.

Details: [part1_replication](part1_replication/) · tables: [accuracy](results/part1/accuracy.md), [reversal-paired scores](results/part1/reversal_paired.md)

## Part 2: where the training acts

![Share of the gain by layer](figures/fig2_where_training_acts.png)

*Left: dots are the three training runs. Right: first run. The layer groups were chosen on synthetic clips and then applied unchanged to TOMATO.*

This part only studies the order-based gain, the part that needs correct labels.

1. **Order is read across frame pairs.** Qwen3-VL joins frames in pairs before the language model. Reversing the order of the pairs carries all of the gain, and swapping frames inside each pair carries none.
2. **The gain is made in layers 0–13.** Two interventions agree: applying the weight update to some layers only, and copying hidden states between the base and the trained model. At layer 14, copying recovers 75–80% of the gain and the reverse copy removes 88–91%. States from the shuffled-label model recover about none.
3. **The path is the base model's own.** In the base model and in the trained model alike, the order signal sits on the video tokens until about layer 12, moves to the answer options around layer 14, and reaches the final position by layer 22. Training makes the signal on this path larger.

The paper finds that the trained model's representations differ from the base model's mainly in layers 14–27, and calls this suggestive rather than causal. Both can be true: a change made in early layers can show up later.

Details: [part2_where_training_acts](part2_where_training_acts/) · tables: [results/part2](results/part2/)

## Main limits

- We train LoRA adapters; the paper appears to update the whole language model. It reports no learning rate or batch size, so those are ours.
- There are two usable shuffled-label runs. Two others collapsed onto one answer letter.
- The order-based comparison on TOMATO rests on 164 clips. The improvement is reliable but small.
- One model (Qwen3-VL-2B) and one of the paper's nine tasks.

The full list is in [LIMITS.md](LIMITS.md).

## Rebuild the tables and figures (no GPU, a few seconds)

```bash
pip install numpy matplotlib
bash make_tables.sh
```

The saved scores of every clip are in `results/`, so all numbers above can be recomputed.

## Run everything

```bash
pip install -r requirements-train.txt          # Python 3.10; includes what evaluation needs
bash part1_replication/data/prepare_data.sh    # synthetic clips; prints how to get the TOMATO videos
bash part1_replication/run.sh                  # train and evaluate, about 10 GPU hours per run (46 GB)
bash part2_where_training_acts/run.sh          # patching experiments, about 10 GPU hours
```

Paths can be changed with environment variables, see [shared/paths.py](shared/paths.py).

| Folder | Contents |
|---|---|
| `shared/` | evaluation, model with hooks, statistics |
| `part1_replication/` | data, training, analysis |
| `part2_where_training_acts/` | layer groups and patching |
| `results/` | tables and per-clip scores |
| `tests/` | quick checks, no GPU: `python -m pytest tests` |

## Reference

Yishu Lei, Aofan Liu, Danxiang Zhu, Canming Ye, Dan Zhang, Songhe Deng, Xianlong Luo, Shikun Feng. *Diagnosing and Selecting Synthetic Motion Tasks for Video RLVR.* Findings of the Association for Computational Linguistics: EMNLP 2026, pages 24858–24871. Code: [handsomelys/pandoras-motion-box](https://github.com/handsomelys/pandoras-motion-box).

Data and code by others: see [THIRD_PARTY.md](THIRD_PARTY.md).

## Licence and AI assistance

The code is under the [MIT licence](LICENSE). The code and documentation were written with the help of an AI coding assistant (Claude Code).
