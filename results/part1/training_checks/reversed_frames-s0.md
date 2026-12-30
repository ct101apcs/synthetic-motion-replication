# reversed_frames-s0 (reversed_frames)

| steps | acc reward | acc vs original labels | max letter | zero-var groups | answer mix |
|---|---|---|---|---|---|
| 0–49 | 0.193 | 0.193 | D 0.71 | 0.81 | Constant speed 0.47, Accelerating 0.18, Decelerating 0.18, Not moving at all 0.17 |
| 50–99 | 0.237 | 0.237 | D 0.99 | 0.97 | Accelerating 0.29, Not moving at all 0.26, Constant speed 0.25, Decelerating 0.20 |
| 100–149 | 0.125 | 0.125 | D 1.00 | 1.00 | Not moving at all 0.50, Accelerating 0.38, Constant speed 0.12 |

Last 100 steps (to step 100): acc reward 0.216, max letter D 0.86. Rule: acc reward >= 0.495 and max letter <= 0.5. Verdict: COLLAPSED (stopped by watcher)
