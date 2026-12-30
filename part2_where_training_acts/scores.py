"""Paths and small helpers shared by the part 2 scripts. No GPU or torch needed."""
import glob
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "shared"))
import paths  # noqa: E402
import stats as S  # noqa: E402

OUT = os.path.join(paths.RESULTS, "part2")
TARGETS = ("synthetic", "tomato")  # sites and layer groups were chosen on synthetic clips, then applied unchanged to TOMATO
REAL = ("real-s0", "real-s1", "real-s2")


def score_path(model, target, order):
    return os.path.join(OUT, "scores", f"{model}-{target}-{order}.jsonl")


def load_scores(model, target, order):
    return {r["uid"]: r for r in S.load_jsonl(score_path(model, target, order))}


def clips(target):
    """Clip ids (sorted) and labels: 1 = accelerating, 0 = decelerating."""
    base = load_scores("base", target, "orig")
    uids = sorted(base)
    return uids, [base[u]["y"] for u in uids]


def order_effect(model, target, contrast, uids):
    """d = s(original order) - s(contrast order), one value per clip."""
    a, b = load_scores(model, target, "orig"), load_scores(model, target, contrast)
    return [a[u]["s"] - b[u]["s"] for u in uids]


def load_patch_rows(prefix):
    """Merge every pass of one patching run (<prefix>.jsonl and <prefix>-<tag>.jsonl), keyed by clip."""
    rows = {}
    for p in sorted(glob.glob(prefix + ".jsonl*") + glob.glob(prefix + "-*.jsonl*")):
        for r in S.load_jsonl(p):
            if r["uid"] in rows:
                rows[r["uid"]]["patched"].update(r["patched"])
            else:
                rows[r["uid"]] = r
    return rows
