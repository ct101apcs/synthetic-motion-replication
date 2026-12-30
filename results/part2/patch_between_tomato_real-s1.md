# Copying hidden states between the base model and real-s1 (tomato, 164 clips)

d = s(original) − s(patchrev). Margin: base +0.59, trained +1.94. Cells: share of the gain that appears (tuned_into_base, shuffled_into_base) or disappears (base_into_tuned). 95% intervals: paired bootstrap over clips.

| site | tuned_into_base | base_into_tuned | shuffled_into_base |
|---|---|---|---|
| 14@all | +0.75 [+0.71, +0.78] | +0.89 [+0.85, +0.93] | +0.06 [-0.05, +0.16] |
| 14@video+markers+timestamps | +0.27 [+0.22, +0.31] | +0.43 [+0.37, +0.51] | +0.03 [-0.01, +0.07] |
| 14@question+options | +0.33 [+0.28, +0.38] | +0.50 [+0.45, +0.57] | +0.06 [-0.03, +0.14] |
| 15@options | +0.68 [+0.64, +0.74] | +0.79 [+0.73, +0.86] | +0.07 [-0.03, +0.16] |
| 16@question+options | +0.73 [+0.68, +0.78] | +0.81 [+0.76, +0.87] | +0.08 [-0.02, +0.18] |
| 22@final | +0.90 [+0.87, +0.93] | +0.89 [+0.85, +0.91] | +0.06 [-0.06, +0.16] |
| 24@final | +0.93 [+0.89, +0.95] | +0.92 [+0.89, +0.95] | +0.10 [-0.01, +0.21] |
