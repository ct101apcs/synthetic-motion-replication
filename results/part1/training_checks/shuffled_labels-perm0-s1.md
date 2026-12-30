# shuffled_labels-perm0-s1 (shuffled_labels)

| steps | acc reward | acc vs original labels | max letter | zero-var groups | answer mix |
|---|---|---|---|---|---|
| 0–49 | 0.188 | 0.207 | D 0.71 | 0.75 | Constant speed 0.45, Not moving at all 0.21, Accelerating 0.19, Decelerating 0.15 |
| 50–99 | 0.226 | 0.273 | D 0.97 | 0.91 | Accelerating 0.29, Constant speed 0.26, Decelerating 0.24, Not moving at all 0.21 |
| 100–149 | 0.258 | 0.156 | D 0.93 | 0.75 | Accelerating 0.33, Not moving at all 0.28, Constant speed 0.25, Decelerating 0.14 |

Last 100 steps (to step 101): acc reward 0.211, max letter D 0.85. Rule: acc reward >= 0.45 and max letter <= 0.5. Verdict: COLLAPSED (stopped by watcher)
