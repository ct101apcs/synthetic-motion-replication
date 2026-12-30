# reversed_frames-s1 (reversed_frames)

| steps | acc reward | acc vs original labels | max letter | zero-var groups | answer mix |
|---|---|---|---|---|---|
| 0–49 | 0.201 | 0.201 | D 0.78 | 0.84 | Constant speed 0.40, Not moving at all 0.23, Accelerating 0.20, Decelerating 0.17 |
| 50–99 | 0.268 | 0.268 | D 0.99 | 0.97 | Accelerating 0.29, Constant speed 0.25, Decelerating 0.24, Not moving at all 0.22 |
| 100–149 | 0.129 | 0.129 | D 0.98 | 0.97 | Accelerating 0.44, Not moving at all 0.27, Constant speed 0.16, Decelerating 0.13 |

Last 100 steps (to step 103): acc reward 0.235, max letter D 0.91. Rule: acc reward >= 0.495 and max letter <= 0.5. Verdict: COLLAPSED (stopped by watcher)
