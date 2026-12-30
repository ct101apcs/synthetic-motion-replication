"""Step 3: where does one model carry the order signal?

Each clip is run twice, in the original order and with the frame pairs reversed. The hidden states of one run are written into the other at one
layer and one group of tokens. If the score then moves as if the order had changed, that place carries the order signal.

  python part2_where_training_acts/patch_within_model.py run --model base --target synthetic      # GPU
  python part2_where_training_acts/patch_within_model.py report --target synthetic                # -> patch_within_<target>.md

Token groups: video, patch0..patch7, markers, timestamps, head, question, options, tail, final, all; join groups with "+".
"""
import argparse
import json
import os
import time

from scores import OUT, load_patch_rows, paths
import stats as S

GROUPS = "video,markers,timestamps,question+options,final,head+tail"
DIRECTIONS = ("contrast_into_orig", "orig_into_contrast")


def prefix(model, target, contrast):
    return os.path.join(OUT, "patch_within", f"{model}-{target}-{contrast}")


def run(a):
    import torch
    import model_forward as M
    runner = M.Runner(paths.merged_dir(a.model))
    layers, groups = [int(x) for x in a.layers.split(",")], a.groups.split(",")
    p = prefix(a.model, a.target, a.contrast) + (f"-{a.tag}" if a.tag else "") + ".jsonl"
    os.makedirs(os.path.dirname(p), exist_ok=True)
    done = {r["uid"] for r in S.load_jsonl(p)} if S.jsonl_exists(p) else set()
    items = [it for it in M.load_items(a.target) if it["uid"] not in done][: a.limit or None]
    t0 = time.time()
    with open(p, "a") as f:
        for k, it in enumerate(items):
            eo, ec = runner.encode(it, "orig"), runner.encode(it, a.contrast)
            assert eo["ids"] == ec["ids"]  # same tokens, only the video content differs
            so, sc, patched = {}, {}, {}
            with runner.capture(layers, so):
                s_orig = runner.score(it, "orig", eo)["s"]
            with runner.capture(layers, sc):
                s_contrast = runner.score(it, a.contrast, ec)["s"]
            for L in layers:
                for g in groups:
                    pos = torch.tensor(M.group_positions(eo["groups"], g), device=runner.device)
                    with runner.patch([(L, pos, sc[L][pos])]):
                        patched[f"contrast_into_orig|{L}|{g}"] = runner.score(it, "orig", eo)["s"]
                    with runner.patch([(L, pos, so[L][pos])]):
                        patched[f"orig_into_contrast|{L}|{g}"] = runner.score(it, a.contrast, ec)["s"]
            f.write(json.dumps(dict(uid=it["uid"], y=it["y"], s_orig=s_orig, s_contrast=s_contrast, patched=patched)) + "\n")
            f.flush()
            print(f"{a.model} {a.target} {k + 1}/{len(items)} {(time.time() - t0) / (k + 1):.1f}s per clip", flush=True)


def report(a):
    L = [f"# Where one model carries the order signal ({a.target})", "",
         f"Share of the order signal, d = s(original) − s({a.contrast}), that disappears when the other run's hidden states are written in at "
         "the input of a layer and a token group. 95% intervals: paired bootstrap over clips.", ""]
    for model in a.models.split(","):
        rows = load_patch_rows(prefix(model, a.target, a.contrast))
        if not rows:
            continue
        uids = sorted(rows)
        y = [rows[u]["y"] for u in uids]
        boot = S.Bootstrap(y)
        keys = [k.split("|") for k in rows[uids[0]]["patched"]]
        groups = list(dict.fromkeys(g for _, _, g in keys))
        layers = sorted({int(x) for _, x, _ in keys})
        d = [rows[u]["s_orig"] - rows[u]["s_contrast"] for u in uids]
        L += [f"## {model} ({len(uids)} clips, margin {S.margin(d, y):+.2f})", ""]
        for direction in DIRECTIONS:
            L += [f"{direction}:", "", "| layer | " + " | ".join(groups) + " |", "|---" * (len(groups) + 1) + "|"]
            for lay in layers:
                cells = []
                for g in groups:
                    k = f"{direction}|{lay}|{g}"
                    if k not in rows[uids[0]]["patched"]:
                        cells.append("–")
                        continue
                    if direction == DIRECTIONS[0]:
                        dp = [rows[u]["patched"][k] - rows[u]["s_contrast"] for u in uids]
                    else:
                        dp = [rows[u]["s_orig"] - rows[u]["patched"][k] for u in uids]
                    share = 1 - S.margin(dp, y) / S.margin(d, y)
                    cells.append(S.fmt_ci(share, S.ci(1 - boot.margins(dp) / boot.margins(d)), "{:.2f}"))
                L.append(f"| {lay} | " + " | ".join(cells) + " |")
            L.append("")
    S.write_table(os.path.join(OUT, f"patch_within_{a.target}.md"), L)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("cmd", choices=["run", "report"])
    ap.add_argument("--model", default="base")
    ap.add_argument("--models", default="base,real-s0,shuffled-b", help="report: which models to include")
    ap.add_argument("--target", default="synthetic", choices=["synthetic", "tomato"])
    ap.add_argument("--contrast", default="patchrev", choices=["reverse", "patchrev", "pairswap"])
    ap.add_argument("--layers", default=",".join(str(x) for x in range(0, 28, 2)))
    ap.add_argument("--groups", default=GROUPS)
    ap.add_argument("--tag", default="", help="name of an extra pass with other layers or groups")
    ap.add_argument("--limit", type=int, default=0)
    args = ap.parse_args()
    {"run": run, "report": report}[args.cmd](args)
