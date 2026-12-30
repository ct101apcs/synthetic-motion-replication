# shuffled_labels-perm0-s0 (shuffled_labels)

| steps | acc reward | acc vs original labels | max letter | zero-var groups | answer mix |
|---|---|---|---|---|---|
| 0–49 | 0.225 | 0.253 | D 0.81 | 0.78 | Constant speed 0.38, Decelerating 0.22, Accelerating 0.21, Not moving at all 0.18 |
| 50–99 | 0.231 | 0.245 | D 0.97 | 0.85 | Accelerating 0.29, Not moving at all 0.25, Constant speed 0.25, Decelerating 0.20 |
| 100–149 | 0.269 | 0.322 | D 0.91 | 0.70 | Decelerating 0.32, Not moving at all 0.29, Accelerating 0.23, Constant speed 0.16 |

Last 100 steps (to step 104): acc reward 0.237, max letter D 0.92. Rule: acc reward >= 0.45 and max letter <= 0.5. Verdict: COLLAPSED (stopped by watcher)
