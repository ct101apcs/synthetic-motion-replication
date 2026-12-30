"""Step 2: which layers' weight updates produce the order-based gain?

The base model gets the LoRA update only in the chosen layers (and module types). Recovery is the share of the full gain in
margin that this reproduces: 0 = base model, 1 = fully trained model.

  python part2_where_training_acts/layer_bands.py run --adapter real-s0 [--configs L0-13,L14-27]     # GPU
  python part2_where_training_acts/layer_bands.py report                                             # -> layer_bands.md

Configs: L0-13 = update only in layers 0 to 13; full-L0-13 = everywhere except there; a suffix picks modules
(:attn, :mlp, :qk, :vo).
"""
import argparse
import os
import time

from scores import OUT, REAL, TARGETS, clips, load_scores, order_effect, paths
import stats as S

ATTN, MLP = ("q_proj", "k_proj", "v_proj", "o_proj"), ("gate_proj", "up_proj", "down_proj")
MODULES = {"all": ATTN + MLP, "attn": ATTN, "mlp": MLP, "qk": ATTN[:2], "vo": ATTN[2:]}
MAIN = ["full", "L0-13", "L14-27", "L0-6", "L7-13", "L14-20", "L21-27", "full-L0-6", "full-L7-13", "full-L14-20",
        "full-L21-27", "L0-27:attn", "L0-27:mlp"]
# Chosen after the main configs had placed the gain in layers 0-13.
FINE = [f"L{k}" for k in range(14)] + ["L7-9", "L10-13", "L7-10", "L11-13", "L10-11", "L12-13", "L4-13", "L0-9", "L7-13:attn",
                                       "L7-13:mlp", "L7-13:qk", "L7-13:vo", "L0-13:attn", "L0-13:mlp", "full-L10-13",
                                       "full-L7-9", "full-L0-13"]


def parse(name):
    """-> (set of layers, tuple of module names)"""
    body, _, mods = name.partition(":")
    if body == "full":
        return set(range(28)), MODULES["all"]
    drop = body.startswith("full-")
    a, _, b = body.removeprefix("full-")[1:].partition("-")
    layers = set(range(int(a), int(b or a) + 1))
    return (set(range(28)) - layers if drop else layers), MODULES[mods or "all"]


def path(adapter, cfg, target, order):
    return os.path.join(OUT, "layer_bands", adapter, f"{cfg.replace(':', '_')}-{target}-{order}.jsonl")


def run(a):
    import model_forward as M
    runner = M.Runner()
    delta = M.LoraDelta(runner, paths.adapter_dir(a.adapter))
    for target in a.targets.split(","):
        items = M.load_items(target)[: a.limit or None]
        for cfg in FINE if a.configs == "fine" else a.configs.split(","):
            todo = [o for o in ("orig", "reverse") if not S.jsonl_exists(path(a.adapter, cfg, target, o))]
            if not todo:
                continue
            delta.set(delta.keys(*parse(cfg)))
            for order in todo:
                t0 = time.time()
                rows = [dict(uid=it["uid"], y=it["y"], s=runner.score(it, order)["s"]) for it in items]
                S.save_jsonl(path(a.adapter, cfg, target, order), rows)
                print(f"{a.adapter} {cfg} {target} {order}: {len(rows)} clips {time.time() - t0:.0f}s", flush=True)
    delta.set(set())


def report(a):
    L = ["# Weight update applied to some layers only", "",
         "Recovery of the gain in reversal margin (0 = base, 1 = fully trained), with 95% intervals from a paired bootstrap over "
         "clips. The layer groups were chosen before looking at TOMATO.", ""]
    for adapter in a.adapters.split(","):
        for target in TARGETS:
            if not S.jsonl_exists(path(adapter, "full", target, "orig")):
                continue
            uids, y = clips(target)
            boot = S.Bootstrap(y)

            def d_of(cfg):
                o, r = ({x["uid"]: x["s"] for x in S.load_jsonl(path(adapter, cfg, target, k))} for k in ("orig", "reverse"))
                return [o[u] - r[u] for u in uids]
            d_base, d_full = order_effect("base", target, "reverse", uids), d_of("full")
            merged = load_scores(adapter, target, "orig")
            full = {x["uid"]: x["s"] for x in S.load_jsonl(path(adapter, "full", target, "orig"))}
            L += [f"## {adapter}, {target} ({len(uids)} clips)", "",
                  f"Margin: base {S.margin(d_base, y):+.2f}, trained {S.margin(d_full, y):+.2f}. Largest difference between \"full\" "
                  f"and the merged model: {max(abs(full[u] - merged[u]['s']) for u in uids):.3f}.", "",
                  "| update applied in | margin | AUC | recovery [95% CI] |", "|---|---|---|---|"]
            for cfg in MAIN + FINE:
                if S.jsonl_exists(path(adapter, cfg, target, "reverse")):
                    d = d_of(cfg)
                    L.append(f"| {cfg} | {S.margin(d, y):+.2f} | {S.auc(d, y):.3f} | "
                             f"{S.fmt_ci(*S.recovery(d, d_base, d_full, boot))} |")
            L.append("")
    S.write_table(os.path.join(OUT, "layer_bands.md"), L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--adapter", default="real-s0", choices=list(paths.MODELS))
    ap.add_argument("--adapters", default=",".join(REAL), help="report: which adapters to include")
    ap.add_argument("--configs", default=",".join(MAIN), help='comma-separated, or "fine" for the follow-up list')
    ap.add_argument("--targets", default=",".join(TARGETS))
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"run": run, "report": report}[args.cmd](args)
