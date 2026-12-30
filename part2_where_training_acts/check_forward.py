"""Step 0: score every clip with Hugging Face hooks available, and check that the scores match the vLLM evaluation.

  python part2_where_training_acts/check_forward.py score                 # all models, both targets, all frame orders (GPU)
  python part2_where_training_acts/check_forward.py check --models base,real-s0

The check passes if, for every run, the Spearman correlation between the two sets of scores is at least 0.99, and the reversal-paired
AUC differs by at most 0.01. Later steps rely on these scores.
"""
import argparse
import os
import sys
import time

from scores import OUT, load_scores, paths, score_path
import stats as S

ORDERS = "orig,reverse,patchrev,pairswap,shuffle"


def score(a):
    import torch
    import model_forward as M
    for model in a.models.split(","):
        runner = None
        for target in a.targets.split(","):
            items = M.load_items(target)[: a.limit or None]
            for order in a.orders.split(","):
                p = score_path(model, target, order)
                if S.jsonl_exists(p) and not a.limit and len(S.load_jsonl(p)) == len(items):
                    print("exists", p, flush=True)
                    continue
                runner = runner or M.Runner(paths.merged_dir(model))
                t0, rows = time.time(), []
                for it in items:
                    o = runner.score(it, order)
                    rows.append(dict(uid=it["uid"], y=it["y"], gold=M.letters_for(len(it["options"]))[it["answer"]],
                                     s=o["s"], letter_lp=o["letter_lp"]))
                S.save_jsonl(p if not a.limit else p.replace(".jsonl", f".first{a.limit}.jsonl"), rows)
                print(f"{model} {target} {order}: {len(rows)} clips {time.time() - t0:.0f}s", flush=True)
        del runner
        torch.cuda.empty_cache()


def vllm_scores(model, target, order):
    p = os.path.join(paths.RESULTS, "part1", "items", f"{model}_{target}_{order}_letters.jsonl")
    return {r["uid"]: S.acc_dec_score(r) for r in S.load_jsonl(p)}


def check(a):
    lines = ["# Check: Hugging Face scores against the vLLM evaluation", "",
             "| model | target | order | clips | Spearman | largest difference |", "|---|---|---|---|---|---|"]
    ok, aucs = True, []
    for model in a.models.split(","):
        for target in a.targets.split(","):
            pair = {}
            for order in ("orig", "reverse"):
                h, v = load_scores(model, target, order), vllm_scores(model, target, order)
                uids = sorted(u for u in h if v.get(u) is not None)
                hs, vs = [h[u]["s"] for u in uids], [v[u] for u in uids]
                rho = S.spearman(hs, vs)
                ok &= rho >= 0.99
                lines.append(f"| {model} | {target} | {order} | {len(uids)} | {rho:.4f} | "
                             f"{max(abs(x - z) for x, z in zip(hs, vs)):.3f} |")
                pair[order] = (h, v)
            uids = sorted(set(pair["orig"][0]) & set(pair["reverse"][0]))
            y = [pair["orig"][0][u]["y"] for u in uids]
            ah = S.auc([pair["orig"][0][u]["s"] - pair["reverse"][0][u]["s"] for u in uids], y)
            av = S.auc([pair["orig"][1][u] - pair["reverse"][1][u] for u in uids], y)
            ok &= abs(ah - av) <= 0.01
            aucs.append(f"| {model} | {target} | {ah:.3f} | {av:.3f} | {ah - av:+.3f} |")
    lines += ["", "| model | target | reversal-paired AUC, Hugging Face | vLLM | difference |", "|---|---|---|---|---|"] + aucs
    lines += ["", f"**Check {'passed' if ok else 'FAILED'}.**"]
    S.write_table(os.path.join(OUT, "check_forward.md"), lines)
    sys.exit(0 if ok else 1)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["score", "check"])
    ap.add_argument("--models", default="base," + ",".join(paths.MODELS))
    ap.add_argument("--targets", default="tomato,synthetic")
    ap.add_argument("--orders", default=ORDERS)
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"score": score, "check": check}[args.cmd](args)
