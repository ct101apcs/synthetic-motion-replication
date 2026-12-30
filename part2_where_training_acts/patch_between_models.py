"""Step 4: at which layer has training already produced the gain?

Hidden states are copied from one model into the other on the same clip, at one layer and one group of tokens:
  tuned_into_base     trained states into the base model    -> share of the gain that appears
  base_into_tuned     base states into the trained model    -> share of the gain that disappears
  shuffled_into_base  states of the shuffled-label model into the base model (control, expected near 0)

"14@all" copies every token at the input of layer 14. The result is a model with the donor's layers 0-13 and the recipient's
layers 14-27.

  python part2_where_training_acts/patch_between_models.py run --pair tuned_into_base --target synthetic   # GPU, two models
  python part2_where_training_acts/patch_between_models.py report --target synthetic                       # -> patch_between_*.md
"""
import argparse
import json
import os
import time

from scores import OUT, clips, load_patch_rows, order_effect, paths
import stats as S

GROUPS = ("all", "video", "markers", "timestamps", "question+options", "final", "head+tail")
SITES = ",".join(f"{L}@{g}" for L in range(0, 28, 2) for g in GROUPS)
PAIRS = {"tuned_into_base": ("base", "tuned"), "base_into_tuned": ("tuned", "base"), "shuffled_into_base": ("base", "shuffled-b")}


def prefix(pair, tuned, target, contrast):
    recipient, donor = (tuned if x == "tuned" else x for x in PAIRS[pair])
    return os.path.join(OUT, "patch_between", f"{pair}-{recipient}-{donor}-{target}-{contrast}")


def run(a):
    import torch
    import model_forward as M
    recipient_name, donor_name = (a.tuned if x == "tuned" else x for x in PAIRS[a.pair])
    recipient = M.Runner(paths.merged_dir(recipient_name))
    donor = M.Runner(paths.merged_dir(donor_name), processor=recipient.proc)
    donor.share_visual_cache(recipient)  # the vision encoder is frozen, so its output is the same in every model
    sites = [(s, int(s.split("@")[0]), s.split("@")[1]) for s in a.sites.split(",")]
    layers = sorted({L for _, L, _ in sites})
    p = prefix(a.pair, a.tuned, a.target, a.contrast) + (f"-{a.tag}" if a.tag else "") + ".jsonl"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    done = {r["uid"] for r in S.load_jsonl(p)} if S.jsonl_exists(p) else set()
    items = [it for it in M.load_items(a.target) if it["uid"] not in done][: a.limit or None]
    t0 = time.time()
    with open(p, "a") as f:
        for k, it in enumerate(items):
            row = dict(uid=it["uid"], y=it["y"], patched={})
            for order in ("orig", a.contrast):
                enc, states = recipient.encode(it, order), {}
                with donor.capture(layers, states):
                    donor.score(it, order, enc)
                for name, L, g in sites:
                    pos = torch.tensor(M.group_positions(enc["groups"], g), device=recipient.device)
                    with recipient.patch([(L, pos, states[L][pos])]):
                        row["patched"][f"{name}|{order}"] = recipient.score(it, order, enc)["s"]
            f.write(json.dumps(row) + "\n")
            f.flush()
            print(f"{a.pair} {a.target} {k + 1}/{len(items)} {(time.time() - t0) / (k + 1):.1f}s per clip", flush=True)


def report(a):
    c = a.contrast
    uids, y = clips(a.target)
    boot = S.Bootstrap(y)
    d_base, d_tuned = order_effect("base", a.target, c, uids), order_effect(a.tuned, a.target, c, uids)
    runs = {p: load_patch_rows(prefix(p, a.tuned, a.target, c)) for p in PAIRS}
    runs = {p: r for p, r in runs.items() if r}
    L = [f"# Copying hidden states between the base model and {a.tuned} ({a.target}, {len(uids)} clips)", "",
         f"d = s(original) − s({c}). Margin: base {S.margin(d_base, y):+.2f}, trained {S.margin(d_tuned, y):+.2f}. Cells: share of the gain that "
         "appears (tuned_into_base, shuffled_into_base) or disappears (base_into_tuned). 95% intervals: paired bootstrap over clips.",
         "", "| site | " + " | ".join(runs) + " |", "|---" * (len(runs) + 1) + "|"]
    sites = dict.fromkeys(k.rsplit("|", 1)[0] for r in runs.values() for k in r[uids[0]]["patched"])
    for s in sorted(sites, key=lambda s: int(s.split("@")[0])):
        cells = []
        for pair, rows in runs.items():
            if f"{s}|orig" not in rows[uids[0]]["patched"]:
                cells.append("–")
                continue
            d = [rows[u]["patched"][f"{s}|orig"] - rows[u]["patched"][f"{s}|{c}"] for u in uids]
            if pair == "base_into_tuned":
                d_from, d_to = d_tuned, d_base
            else:
                d_from, d_to = d_base, d_tuned
            cells.append(S.fmt_ci(*S.recovery(d, d_from, d_to, boot)))
        L.append(f"| {s} | " + " | ".join(cells) + " |")
    S.write_table(os.path.join(OUT, f"patch_between_{a.target}_{a.tuned}.md"), L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--pair", default="tuned_into_base", choices=list(PAIRS))
    ap.add_argument("--tuned", default="real-s0", help="which trained model")
    ap.add_argument("--target", default="synthetic", choices=["synthetic", "tomato"])
    ap.add_argument("--contrast", default="patchrev", choices=["patchrev", "reverse"])
    ap.add_argument("--sites", default=SITES)
    ap.add_argument("--tag", default="", help="name of an extra pass with other sites")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"run": run, "report": report}[args.cmd](args)
