"""Is a training run usable? Reads runs/<name>/rollouts.jsonl.

A control only counts if the model learned the answer mix without collapsing onto one option letter. Rules, fixed before the control
runs, over the last 100 steps:
  shuffled_labels  accuracy reward >= 0.45 (always "Accelerating." gives 0.495) and no letter above half of the answers
  reversed_frames  accuracy reward >= 0.495 and no letter above half of the answers

  python part1_replication/train/check_run.py shuffled_labels-perm1-s0
  python part1_replication/train/check_run.py shuffled_labels-perm1-s0 --watch-pid <PID>
      Every 5 minutes: after step 100, stop training if one letter makes up more than 90% of the last 50 steps.
"""
import argparse
import collections
import json
import os
import signal
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import paths  # noqa: E402
import training_data as D  # noqa: E402

LET = "ABCDEFG"
ITEMS = {it["rec_idx"]: it for it in D.load_items()}


def load(run):
    p = os.path.join(run, "rollouts.jsonl")
    if not os.path.exists(p):
        return []
    out = []
    with open(p) as f:
        for line in f:
            try:
                out.append(json.loads(line))
            except json.JSONDecodeError:  # partial last line while training writes
                pass
    return out


def stats(R):
    n = len(R)
    if not n:
        return None
    lc = collections.Counter(r["letter"] for r in R)
    sc = collections.Counter()
    acc_orig = 0
    for r in R:
        it = ITEMS[r["rec_idx"]]
        s = it["options"][LET.index(r["letter"])] if r["letter"] and LET.index(r["letter"]) < len(it["options"]) else "NA"
        sc[s] += 1
        acc_orig += s == it["answer_str"]
    g = collections.defaultdict(list)
    for r in R:
        g[(r["step"], r["rec_idx"])].append(r["acc"])
    zv = sum(len(set(v)) == 1 for v in g.values()) / len(g)
    return dict(n=n, acc=sum(r["acc"] for r in R) / n, acc_orig=acc_orig / n,
                max_letter=max(lc.values()) / n, top_letter=lc.most_common(1)[0][0],
                mix={k: v / n for k, v in sc.most_common()}, zero_var=zv)


def verdict(R, kind):
    last = max(r["step"] for r in R)
    s = stats([r for r in R if r["step"] > last - 100])
    if kind == "shuffled_labels":
        ok = s["acc"] >= 0.45 and s["max_letter"] <= 0.5
        rule = "acc reward >= 0.45 and max letter <= 0.5"
    elif kind == "reversed_frames":
        ok = s["acc"] >= 0.495 and s["max_letter"] <= 0.5
        rule = "acc reward >= 0.495 and max letter <= 0.5"
    else:
        ok, rule = None, "none (not a control)"
    return ok, rule, s, last


def report(run, kind):
    R = load(run)
    if not R:
        print(f"{run}: no rollouts"); return
    by = collections.defaultdict(list)
    for r in R:
        by[r["step"] // 50].append(r)
    print(f"# {os.path.basename(run.rstrip('/'))} ({kind})\n")
    print("| steps | acc reward | acc vs original labels | max letter | zero-var groups | answer mix |")
    print("|---|---|---|---|---|---|")
    for b in sorted(by):
        s = stats(by[b])
        mix = ", ".join(f"{k.rstrip('.')} {v:.2f}" for k, v in list(s["mix"].items())[:4])
        print(f"| {b * 50}–{b * 50 + 49} | {s['acc']:.3f} | {s['acc_orig']:.3f} | {s['top_letter']} {s['max_letter']:.2f} "
              f"| {s['zero_var']:.2f} | {mix} |")
    ok, rule, s, last = verdict(R, kind)
    collapsed = os.path.exists(os.path.join(run, "COLLAPSED"))
    print(f"\nLast 100 steps (to step {last}): acc reward {s['acc']:.3f}, max letter {s['top_letter']} "
          f"{s['max_letter']:.2f}. Rule: {rule}. Verdict: "
          f"{'COLLAPSED (stopped by watcher)' if collapsed else {True: 'VALID', False: 'INVALID', None: 'n/a'}[ok]}")


def watch(run, pid):
    while True:
        try:
            os.kill(pid, 0)
        except OSError:
            return
        R = load(run)
        if R:
            last = max(r["step"] for r in R)
            if last >= 100:
                s = stats([r for r in R if r["step"] > last - 50])
                if s["max_letter"] > 0.9:
                    with open(os.path.join(run, "COLLAPSED"), "w") as f:
                        json.dump(dict(step=last, letter=s["top_letter"], share=s["max_letter"],
                                       time=time.strftime("%Y-%m-%d %H:%M:%S")), f)
                    print(f"{time.strftime('%H:%M:%S')} collapse at step {last}: letter {s['top_letter']} "
                          f"{s['max_letter']:.2f}; SIGTERM {pid}", flush=True)
                    try:  # training runs under setsid (own process group): stop vLLM workers too
                        os.killpg(os.getpgid(pid), signal.SIGTERM)
                    except OSError:
                        os.kill(pid, signal.SIGTERM)
                    return
        time.sleep(300)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("run")
    ap.add_argument("--condition", default="shuffled_labels", choices=["shuffled_labels", "reversed_frames", "real_labels"])
    ap.add_argument("--watch-pid", type=int, default=0)
    a = ap.parse_args()
    run = a.run if os.path.isabs(a.run) else os.path.join(paths.RUNS, a.run)
    if a.watch_pid:
        watch(run, a.watch_pid)
    else:
        report(run, a.condition)
