# Telling accelerating from decelerating

"real (mean)" averages the scores of the three training seeds, clip by clip.

## TOMATO velocity & frequency (86 accelerating, 78 decelerating)

### Reversal-paired score (uses frame order)

| model | AUC [95% CI] | margin |
|---|---|---|
| base | 0.649 [0.565, 0.729] | +0.63 |
| real (mean) | 0.699 [0.620, 0.774] | +2.15 |
| real-s0 | 0.708 [0.629, 0.782] | +2.19 |
| real-s1 | 0.693 [0.610, 0.768] | +2.01 |
| real-s2 | 0.698 [0.619, 0.773] | +2.26 |
| shuffled-a | 0.630 [0.545, 0.715] | +0.88 |
| shuffled-b | 0.655 [0.572, 0.738] | +0.75 |

| difference in AUC | [95% CI] |
|---|---|
| real (mean) − base | +0.051 [+0.029, +0.073] |
| real (mean) − shuffled-b | +0.045 [+0.021, +0.070] |
| real (mean) − shuffled-a | +0.069 [+0.040, +0.099] |
| shuffled-a − base | -0.018 [-0.052, +0.016] |
| shuffled-b − base | +0.006 [-0.023, +0.034] |

### Plain score

| model | AUC [95% CI] | margin |
|---|---|---|
| base | 0.537 [0.446, 0.626] | +0.27 |
| real (mean) | 0.596 [0.505, 0.683] | +1.07 |
| real-s0 | 0.600 [0.507, 0.686] | +1.07 |
| real-s1 | 0.595 [0.503, 0.685] | +1.06 |
| real-s2 | 0.591 [0.499, 0.680] | +1.09 |
| shuffled-a | 0.569 [0.476, 0.659] | +0.52 |
| shuffled-b | 0.552 [0.459, 0.642] | +0.35 |

| difference in AUC | [95% CI] |
|---|---|
| real (mean) − base | +0.059 [+0.019, +0.101] |
| real (mean) − shuffled-b | +0.044 [+0.010, +0.077] |
| real (mean) − shuffled-a | +0.027 [-0.005, +0.059] |
| shuffled-a − base | +0.032 [-0.012, +0.078] |
| shuffled-b − base | +0.015 [-0.021, +0.053] |

## Held-out synthetic clips (100 accelerating, 90 decelerating)

### Reversal-paired score (uses frame order)

| model | AUC [95% CI] | margin |
|---|---|---|
| base | 0.936 [0.900, 0.965] | +6.65 |
| real (mean) | 0.970 [0.949, 0.986] | +18.59 |
| real-s0 | 0.970 [0.949, 0.986] | +18.58 |
| real-s1 | 0.970 [0.948, 0.986] | +17.73 |
| real-s2 | 0.970 [0.949, 0.986] | +19.45 |
| shuffled-a | 0.928 [0.892, 0.959] | +7.63 |
| shuffled-b | 0.928 [0.890, 0.960] | +5.93 |

| difference in AUC | [95% CI] |
|---|---|
| real (mean) − base | +0.034 [+0.018, +0.053] |
| real (mean) − shuffled-b | +0.042 [+0.024, +0.062] |
| real (mean) − shuffled-a | +0.042 [+0.025, +0.061] |
| shuffled-a − base | -0.008 [-0.021, +0.004] |
| shuffled-b − base | -0.008 [-0.019, +0.002] |

### Plain score

| model | AUC [95% CI] | margin |
|---|---|---|
| base | 0.858 [0.802, 0.907] | +3.26 |
| real (mean) | 0.940 [0.905, 0.969] | +9.26 |
| real-s0 | 0.943 [0.908, 0.971] | +9.27 |
| real-s1 | 0.935 [0.898, 0.965] | +8.79 |
| real-s2 | 0.940 [0.905, 0.969] | +9.71 |
| shuffled-a | 0.817 [0.757, 0.871] | +3.77 |
| shuffled-b | 0.826 [0.765, 0.880] | +2.97 |

| difference in AUC | [95% CI] |
|---|---|
| real (mean) − base | +0.081 [+0.054, +0.112] |
| real (mean) − shuffled-b | +0.114 [+0.076, +0.158] |
| real (mean) − shuffled-a | +0.122 [+0.085, +0.164] |
| shuffled-a − base | -0.041 [-0.084, -0.001] |
| shuffled-b − base | -0.033 [-0.074, +0.010] |

