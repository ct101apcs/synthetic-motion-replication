"""Can the models tell accelerating from decelerating clips, and do they use frame order to do it? Uses letter scores, no sampling.

Plain score:      s = log p("Accelerating.") - log p("Decelerating.") on the original clip.
Reversal-paired:  d = s(original) - s(reversed). A clip's lean towards one answer that does not depend on frame order cancels out.

AUC is the chance that an accelerating clip scores higher than a decelerating one (0.5 = guessing). Intervals and differences use the
same 2,000 bootstrap resamples of clips for every model.

  python part1_replication/analyze/reversal_paired.py       # no GPU -> results/part1/reversal_paired.md

History, because it matters for how much to trust this: the test fixed in advance for the first shuffled-label run was the plain AUC, and it
was not met. The reversal-paired score was defined after seeing that run. It was then fixed in advance as the test for the second
shuffled-label run (shuffled-b), where it was met.
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import paths  # noqa: E402
import stats as S  # noqa: E402

REAL = ["real-s0", "real-s1", "real-s2"]
MODELS = ["base", "real (mean)", *REAL, "shuffled-a", "shuffled-b"]
DIFFS = [("real (mean)", "base"), ("real (mean)", "shuffled-b"), ("real (mean)", "shuffled-a"), ("shuffled-a", "base"),
         ("shuffled-b", "base")]


def scores(model, target, order):
    p = os.path.join(paths.RESULTS, "part1", "items", f"{model}_{target}_{order}_letters.jsonl")
    out = {}
    for r in S.load_jsonl(p):
        gold = S.norm(r["answer_str"])
        s = S.acc_dec_score(r)
        if s is not None and gold in (S.ACC, S.DEC):
            out[r["uid"]] = (s, gold == S.ACC)
    return out


def table(title, D, y, boot):
    L = [f"### {title}", "", "| model | AUC [95% CI] | margin |", "|---|---|---|"]
    B = {m: boot.aucs(D[m]) for m in MODELS}
    for m in MODELS:
        L.append(f"| {m} | {S.fmt_ci(S.auc(D[m], y), S.ci(B[m]), '{:.3f}')} | {S.margin(D[m], y):+.2f} |")
    L += ["", "| difference in AUC | [95% CI] |", "|---|---|"]
    for a, b in DIFFS:
        L.append(f"| {a} − {b} | " + S.fmt_ci(S.auc(D[a], y) - S.auc(D[b], y),
                                              S.ci(B[a] - B[b]), "{:+.3f}") + " |")
    return L + [""]


def main():
    L = ["# Telling accelerating from decelerating", "",
         "\"real (mean)\" averages the scores of the three training seeds, clip by clip.", ""]
    for target, label in (("tomato", "TOMATO velocity & frequency"), ("synthetic", "Held-out synthetic clips")):
        orig = {m: scores(m, target, "orig") for m in MODELS if m != "real (mean)"}
        rev = {m: scores(m, target, "reverse") for m in orig}
        uids = sorted(set.intersection(*(set(x) for x in [*orig.values(), *rev.values()])))
        y = [orig["base"][u][1] for u in uids]
        plain = {m: [orig[m][u][0] for u in uids] for m in orig}
        paired = {m: [orig[m][u][0] - rev[m][u][0] for u in uids] for m in orig}
        for D in (plain, paired):
            D["real (mean)"] = [sum(x) / 3 for x in zip(*(D[m] for m in REAL))]
        boot = S.Bootstrap(y)
        L += [f"## {label} ({sum(y)} accelerating, {len(y) - sum(y)} decelerating)", ""]
        L += table("Reversal-paired score (uses frame order)", paired, y, boot)
        L += table("Plain score", plain, y, boot)
    S.write_table(os.path.join(paths.RESULTS, "part1", "reversal_paired.md"), L)


if __name__ == "__main__":
    main()
