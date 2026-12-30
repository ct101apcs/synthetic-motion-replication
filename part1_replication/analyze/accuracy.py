"""Accuracy on TOMATO and on the held-out synthetic clips, and how much of the gain a change of answer habit explains.

"Expected from answer mix" is the accuracy of a model that never looks at the video but gives each answer as often as the model does
(rescaled to the options each question offers).

  python part1_replication/analyze/accuracy.py       # no GPU -> results/part1/accuracy.md
"""
import collections
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import paths  # noqa: E402
import stats as S  # noqa: E402

DIMS = ["count", "direction", "rotation", "shape&trend", "velocity&frequency", "visual_cues"]
VF = "velocity&frequency"
MODELS = ["base", *paths.MODELS]
SEEDS = range(3)


def items(name):
    return S.load_jsonl(os.path.join(paths.RESULTS, "part1", "items", name + ".jsonl"))


def answer(r):
    L = r["parsed_letter"]
    return S.norm(r["options"][S.letters_for(len(r["options"])).index(L)]) if L else None


def acc(rows):
    return 100 * sum(r["correct"] for r in rows) / len(rows)


def expected_from_mix(runs):
    counts = collections.Counter(a for rows in runs for r in rows for a in [answer(r)] if a)
    total = 0
    for r in runs[0]:
        offered = sum(counts[S.norm(o)] for o in r["options"])
        total += counts[S.norm(r["answer_str"])] / offered if offered else 0
    return 100 * total / len(runs[0])


def share(runs, string):
    return 100 * sum(answer(r) == string for rows in runs for r in rows) / sum(len(rows) for rows in runs)


def main():
    tomato = {m: [items(f"{m}_tomato_seed{e}_think") for e in SEEDS] for m in MODELS}
    synth = {m: [items(f"{m}_synthetic_seed{e}_think") for e in SEEDS] for m in MODELS}
    vf = {m: [[r for r in rows if r["dimension"] == VF] for rows in tomato[m]] for m in MODELS}
    pm = "{:.1f} ± {:.1f}".format
    base = S.mean_sd([acc(r) for r in vf["base"]])[0]
    gold = collections.Counter(S.norm(r["answer_str"]) for r in vf["base"][0])
    n = len(vf["base"][0])
    L = ["# Accuracy", "", "Mean ± SD over three sampling seeds, in percent.", "",
         f"## TOMATO velocity & frequency ({n} questions) and held-out synthetic clips ({len(synth['base'][0])})", "",
         "| model | velocity & frequency | gain | expected from answer mix | rest | held-out synthetic |", "|---|---|---|---|---|---|"]
    for m in MODELS:
        a, sd = S.mean_sd([acc(r) for r in vf[m]])
        e = expected_from_mix(vf[m])
        L.append(f"| {m} | {pm(a, sd)} | {'–' if m == 'base' else f'{a - base:+.1f}'} | {e:.1f} | {a - e:+.1f} | "
                 f"{pm(*S.mean_sd([acc(r) for r in synth[m]]))} |")
    L += [f"| always \"Accelerating.\" | {100 * gold[S.ACC] / n:.1f} | | | | "
          f"{100 * sum(S.norm(r['answer_str']) == S.ACC for r in synth['base'][0]) / len(synth['base'][0]):.1f} |", "",
          "## Answers given on velocity & frequency (percent)", "",
          "| model | Accelerating. | Decelerating. | Constant speed. |", "|---|---|---|---|"]
    strings = (S.ACC, S.DEC, "constant speed.")
    L += [f"| {m} | " + " | ".join(f"{share(vf[m], s):.0f}" for s in strings) + " |" for m in MODELS]
    L += ["| correct answers | " + " | ".join(f"{100 * gold[s] / n:.0f}" for s in strings) + " |", "",
          "## All six TOMATO dimensions", "", "| model | " + " | ".join(DIMS) + " | mean |", "|---" * (len(DIMS) + 2) + "|"]
    for m in MODELS:
        per = [[acc([r for r in rows if r["dimension"] == d]) for d in DIMS] for rows in tomato[m]]
        L.append(f"| {m} | " + " | ".join(pm(*S.mean_sd([p[i] for p in per])) for i in range(len(DIMS))) +
                 f" | {pm(*S.mean_sd([sum(p) / len(p) for p in per]))} |")
    S.write_table(os.path.join(paths.RESULTS, "part1", "accuracy.md"), L)


if __name__ == "__main__":
    main()
