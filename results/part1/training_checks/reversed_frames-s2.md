# reversed_frames-s2 (reversed_frames)

| steps | acc reward | acc vs original labels | max letter | zero-var groups | answer mix |
|---|---|---|---|---|---|
| 0–49 | 0.171 | 0.171 | D 0.34 | 0.55 | Constant speed 0.53, Accelerating 0.27, Decelerating 0.12, Not moving at all 0.07 |
| 50–99 | 0.397 | 0.397 | D 0.30 | 0.37 | Accelerating 0.76, Decelerating 0.17, Constant speed 0.07, Not moving at all 0.00 |
| 100–149 | 0.433 | 0.433 | D 0.31 | 0.52 | Accelerating 0.84, Decelerating 0.12, Constant speed 0.03, Not moving at all 0.00 |
| 150–199 | 0.474 | 0.474 | D 0.30 | 0.53 | Accelerating 0.88, Decelerating 0.08, Constant speed 0.04, Not moving at all 0.00 |
| 200–249 | 0.447 | 0.447 | D 0.29 | 0.65 | Accelerating 0.92, Decelerating 0.05, Constant speed 0.03, NA 0.00 |
| 250–299 | 0.454 | 0.454 | D 0.33 | 0.72 | Accelerating 0.93, Decelerating 0.05, Constant speed 0.02, NA 0.00 |
| 300–349 | 0.484 | 0.484 | D 0.28 | 0.72 | Accelerating 0.93, Decelerating 0.05, Constant speed 0.02, Not moving at all 0.00 |
| 350–399 | 0.436 | 0.436 | D 0.28 | 0.72 | Accelerating 0.94, Decelerating 0.04, Constant speed 0.02, Not moving at all 0.00 |
| 400–449 | 0.489 | 0.489 | D 0.28 | 0.69 | Accelerating 0.93, Decelerating 0.05, Constant speed 0.02, Not moving at all 0.00 |
| 450–499 | 0.473 | 0.473 | D 0.30 | 0.74 | Accelerating 0.94, Decelerating 0.04, Constant speed 0.02, NA 0.00 |

Last 100 steps (to step 499): acc reward 0.481, max letter D 0.29. Rule: acc reward >= 0.495 and max letter <= 0.5. Verdict: INVALID
