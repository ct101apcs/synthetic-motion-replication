"""Step 1: which kind of frame order do the models read?

Qwen3-VL joins frames in pairs before the language model sees them. So order can be read inside a pair (by the frozen vision encoder)
or across pairs (by the language model). patchrev reverses only the order across pairs, pairswap only the order inside them.

  python part2_where_training_acts/check_forward.py score     # first
  python part2_where_training_acts/frame_order.py             # -> results/part2/frame_order.md
"""
import os

from scores import OUT, REAL, TARGETS, clips, order_effect
import stats as S

ORDERS = ["reverse", "patchrev", "pairswap", "shuffle"]
MODELS = ["base", *REAL, "shuffled-a", "shuffled-b"]


def main():
    L = ["# Which frame order carries the signal", "",
         "margin = mean d over accelerating clips minus mean d over decelerating clips, d = s(original) − s(changed order), in "
         "log-prob units. 95% intervals: paired bootstrap over clips. \"real (mean)\" averages d over the three seeds.", ""]
    for target in TARGETS:
        uids, y = clips(target)
        boot = S.Bootstrap(y)
        D = {m: {o: order_effect(m, target, o, uids) for o in ORDERS} for m in MODELS}
        D["real (mean)"] = {o: [sum(x) / 3 for x in zip(*(D[m][o] for m in REAL))] for o in ORDERS}
        L += [f"## {target} ({sum(y)} accelerating, {len(y) - sum(y)} decelerating clips)", "",
              "| model | " + " | ".join(f"margin, {o}" for o in ORDERS) + " | AUC, reverse |", "|---" * (len(ORDERS) + 2) + "|"]
        for m in ["base", "real (mean)", *MODELS[1:]]:
            cells = [S.fmt_ci(S.margin(D[m][o], y), S.ci(boot.margins(D[m][o]))) for o in ORDERS]
            L.append(f"| {m} | " + " | ".join(cells) + f" | {S.auc(D[m]['reverse'], y):.3f} |")
        L += ["", "Gain over the base model, and the share of the full-reversal gain found in each kind of order:", "",
              "| model | gain, reverse | gain, patchrev | gain, pairswap | share across pairs | share inside pairs |", "|---" * 6 + "|"]
        for m in ["real (mean)", *MODELS[1:]]:
            gain = {o: S.margin(D[m][o], y) - S.margin(D["base"][o], y) for o in ORDERS}
            resampled = {o: boot.margins(D[m][o]) - boot.margins(D["base"][o]) for o in ORDERS}
            cells = [S.fmt_ci(gain[o], S.ci(resampled[o])) for o in ORDERS[:3]]
            if m.startswith("real"):
                cells += [S.fmt_ci(gain[o] / gain["reverse"], S.ci(resampled[o] / resampled["reverse"]))
                          for o in ("patchrev", "pairswap")]
            else:
                cells += ["–", "–"]  # no reliable gain to divide by
            L.append(f"| {m} | " + " | ".join(cells) + " |")
        L.append("")
    S.write_table(os.path.join(OUT, "frame_order.md"), L)


if __name__ == "__main__":
    main()
