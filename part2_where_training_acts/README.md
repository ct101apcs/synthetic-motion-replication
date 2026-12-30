# Part 2: where the training acts

All steps use one score per clip, s = log p("Accelerating.") − log p("Decelerating."), and its change when the frame order changes, d = s(original) − s(changed). The *margin* is the mean d of accelerating clips minus the mean d of decelerating clips. It is large when a model uses frame order correctly.

| Step | Script | Question | Main result |
|---|---|---|---|
| 0 | `check_forward.py` | Does the model with hooks give the same scores as the evaluation? | yes, Spearman ≥ 0.99 in every run |
| 1 | `frame_order.py` | Which order is read? | the order across frame pairs: 99% of the gain on synthetic clips, 94% on real videos |
| 2 | `layer_bands.py` | Which layers' weights produce the gain? | layers 0–13: 76–80%; layers 14–27: 7–12% |
| 3 | `patch_within_model.py` | Where does one model carry the order signal? | video tokens → answer options (layer 14) → final position (by layer 22), in the base and the trained model |
| 4 | `patch_between_models.py` | By which layer has the gain been made? | at layer 14, 75–80% is present; removing it there loses 88–91% |

"Layer L" always means the input of decoder layer L. Copying *all* states at layer 14 therefore gives a model with the donor's layers 0–13 and the recipient's layers 14–27.

Frame orders: `reverse` turns all 16 frames around, `patchrev` turns the order of the 8 frame pairs around, `pairswap` swaps the two frames inside each pair. Timestamps always stay sorted.
