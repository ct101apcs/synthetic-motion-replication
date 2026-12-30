# Copying hidden states between the base model and real-s2 (tomato, 164 clips)

d = s(original) − s(patchrev). Margin: base +0.59, trained +2.10. Cells: share of the gain that appears (tuned_into_base, shuffled_into_base) or disappears (base_into_tuned). 95% intervals: paired bootstrap over clips.

| site | tuned_into_base | base_into_tuned | shuffled_into_base |
|---|---|---|---|
| 14@all | +0.77 [+0.74, +0.81] | +0.89 [+0.85, +0.93] | +0.05 [-0.04, +0.14] |
| 14@video+markers+timestamps | +0.25 [+0.21, +0.30] | +0.45 [+0.39, +0.54] | +0.02 [-0.01, +0.06] |
| 14@question+options | +0.33 [+0.28, +0.38] | +0.52 [+0.46, +0.58] | +0.05 [-0.03, +0.12] |
| 15@options | +0.70 [+0.65, +0.76] | +0.78 [+0.72, +0.86] | +0.06 [-0.03, +0.14] |
| 16@question+options | +0.76 [+0.72, +0.82] | +0.83 [+0.78, +0.89] | +0.07 [-0.01, +0.16] |
| 22@final | +0.92 [+0.90, +0.95] | +0.87 [+0.84, +0.89] | +0.05 [-0.05, +0.15] |
| 24@final | +0.97 [+0.94, +0.99] | +0.93 [+0.90, +0.95] | +0.09 [-0.01, +0.19] |
