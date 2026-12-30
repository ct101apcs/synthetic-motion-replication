# Differences from the paper, failed runs, and limits

## Differences from the paper

| | Lei et al. | Here |
|---|---|---|
| What is trained | "only the LLM backbone is updated" (LoRA is not mentioned) | LoRA, rank 32, on every linear layer of the language model |
| Learning rate, batch size | not reported | 1e-5 with linear decay; 8 prompts × 8 rollouts per step |
| Training items | 1,000 per task | the released code writes 655 for VELOCITY; we add the other 345 from the released selection list ([script](part1_replication/data/complete_training_set.py)) |
| Decoding, frame count and resolution in evaluation | not reported | model-card sampling with three seeds, 16 frames, at most 256 cells of 32×32 pixels per frame |
| Base accuracy on velocity & frequency | 20.5% | 16.5% |
| Gain | +25.7 points | +19.4 to +23.0 points |

Taken from the paper: GRPO, 500 steps, 8 rollouts per prompt, the two rewards and their weights, the prompt, the frozen vision encoder.

The paper describes the VELOCITY gain as selective. Ours is less so: counting rises by 5–7 points and direction by 3–5.

## Control runs that failed

All training logs are summarised in [results/part1/training_checks](results/part1/training_checks/).

| Run | Outcome |
|---|---|
| Shuffled labels, permutation 0, seeds 0 and 1 | stopped at steps 104 and 101: more than 95% of answers were the letter D |
| Shuffled labels, permutation 0, seed 2 | usable, `shuffled-a` |
| Shuffled labels, permutation 1, seed 0 | usable, `shuffled-b` |
| Shuffled frames, seed 0 | collapsed onto the letter D |
| Reversed frames, seeds 0 and 1 | stopped at steps 100 and 103, same collapse |
| Reversed frames, seed 2 | did not collapse, but only learned the answer mix; not usable under the rule we had set |

The rules for a usable run were fixed before the control runs. Because collapsed runs were restarted with a new seed, the two usable shuffled runs are a selection of the runs that did not collapse.

## The order-based test

- The reversal-paired score was defined after the first shuffled run. The result of the second shuffled run is the one that was predicted.
- The three real-label runs give almost the same score for every clip (Spearman 0.98–0.99). They show that training noise is small. They do not add clips, so uncertainty about other videos stays that of 164 clips.
- The trained models are still weak at this on real videos (reversal-paired AUC about 0.70, plain AUC about 0.60).

## Part 2

- Part 2 measures a difference in log-probabilities between two answers. This is not accuracy.
- The gain at each layer is a share of that difference. The shares for layers 0–13 and 14–27 do not add up to 1, so the two halves interact.
- The follow-up inside layers 0–13 (single layers, smaller groups, module types) was chosen after seeing the first results.
- Patching used the first shuffled-label adapter only in the frame-order step; the control for copying states is `shuffled-b`.

## What was checked in this repository

The code was reorganised after the experiments. On a CPU we checked that every results table equals the original one, that prompts, sampled frames, training items, shuffled labels and rewards are identical to those used in the experiments, and that the hooks reproduce saved scores for one clip. The GPU scripts (`run.sh`) have not been rerun from start to finish in this form.
