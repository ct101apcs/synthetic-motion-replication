# Copying hidden states between the base model and real-s0 (tomato, 164 clips)

d = s(original) − s(patchrev). Margin: base +0.59, trained +2.06. Cells: share of the gain that appears (tuned_into_base, shuffled_into_base) or disappears (base_into_tuned). 95% intervals: paired bootstrap over clips.

| site | tuned_into_base | base_into_tuned | shuffled_into_base |
|---|---|---|---|
| 14@all | +0.80 [+0.77, +0.84] | +0.91 [+0.88, +0.95] | +0.05 [-0.04, +0.15] |
| 14@video+markers+timestamps | +0.27 [+0.22, +0.32] | +0.48 [+0.42, +0.55] | +0.02 [-0.01, +0.06] |
| 14@question+options | +0.32 [+0.27, +0.37] | +0.53 [+0.48, +0.60] | +0.05 [-0.03, +0.13] |
| 15@options | +0.69 [+0.64, +0.75] | +0.80 [+0.75, +0.88] | +0.06 [-0.03, +0.15] |
| 16@question+options | +0.74 [+0.70, +0.79] | +0.84 [+0.79, +0.90] | +0.07 [-0.01, +0.16] |
| 22@final | +0.90 [+0.87, +0.92] | +0.87 [+0.84, +0.89] | +0.05 [-0.05, +0.15] |
| 24@final | +0.94 [+0.91, +0.96] | +0.94 [+0.91, +0.96] | +0.09 [-0.01, +0.19] |
