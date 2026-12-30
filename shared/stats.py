"""Statistics and file helpers. Only numpy is needed, so every results table can be rebuilt without a GPU."""
import gzip
import json
import os
import random

import numpy as np

ACC, DEC = "accelerating.", "decelerating."


def norm(s):
    return s.strip().lower()


def letters_for(n):
    return [chr(65 + i) for i in range(n)]


# ------------------------------------------------------------------------------------------------ files
def load_jsonl(path):
    """Reads path, or path + '.gz' if only the compressed file exists."""
    if not os.path.exists(path) and os.path.exists(path + ".gz"):
        path += ".gz"
    with (gzip.open if path.endswith(".gz") else open)(path, "rt", encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def jsonl_exists(path):
    return os.path.exists(path) or os.path.exists(path + ".gz")


def save_jsonl(path, rows):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")


def write_table(path, lines):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(lines) + "\n")
    print("\n".join(lines))


# ------------------------------------------------------------------------------------------------ scores
def acc_dec_score(r):
    """s = log p(letter of "Accelerating.") - log p(letter of "Decelerating."); None if an option is missing."""
    lab = {norm(o): L for L, o in zip(letters_for(len(r["options"])), r["options"])}
    if ACC not in lab or DEC not in lab or "letter_logprobs" not in r:
        return None
    return r["letter_logprobs"][lab[ACC]] - r["letter_logprobs"][lab[DEC]]


def _ranks(x):
    order = sorted(range(len(x)), key=lambda i: x[i])
    ranks, i = [0.0] * len(x), 0
    while i < len(order):
        j = i
        while j + 1 < len(order) and x[order[j + 1]] == x[order[i]]:
            j += 1
        for k in range(i, j + 1):
            ranks[order[k]] = (i + j) / 2 + 1
        i = j + 1
    return ranks


def auc(d, y):
    """P(d of an accelerating clip > d of a decelerating clip), ties count half."""
    y = [bool(v) for v in y]
    n1 = sum(y)
    n0 = len(y) - n1
    return (sum(r for r, v in zip(_ranks(d), y) if v) - n1 * (n1 + 1) / 2) / (n1 * n0)


def spearman(a, b):
    ra, rb = _ranks(a), _ranks(b)
    ma, mb = sum(ra) / len(ra), sum(rb) / len(rb)
    num = sum((x - ma) * (y - mb) for x, y in zip(ra, rb))
    return num / (sum((x - ma) ** 2 for x in ra) * sum((y - mb) ** 2 for y in rb)) ** 0.5


def margin(d, y):
    """Mean d over accelerating clips minus mean d over decelerating clips (log-prob units)."""
    d, y = np.asarray(d, float), np.asarray(y, bool)
    return float(d[y].mean() - d[~y].mean())


def mean_sd(xs):
    m = sum(xs) / len(xs)
    return m, (sum((x - m) ** 2 for x in xs) / (len(xs) - 1)) ** 0.5 if len(xs) > 1 else 0.0


# ------------------------------------------------------------------------------------------------ bootstrap
class Bootstrap:
    """2,000 resamples of the clips, stratified by the correct answer. One object is used for every model and condition in a table,
    so differences and ratios are paired."""

    def __init__(self, y, n=2000, seed=0):
        rng = random.Random(seed)
        self.y = np.asarray(y, bool)
        self.pos, self.neg = np.flatnonzero(self.y), np.flatnonzero(~self.y)
        self.c_pos = np.zeros((n, len(self.pos)))  # how often each clip is drawn in each resample
        self.c_neg = np.zeros((n, len(self.neg)))
        for b in range(n):
            for _ in self.pos:
                self.c_pos[b, rng.choice(range(len(self.pos)))] += 1
            for _ in self.neg:
                self.c_neg[b, rng.choice(range(len(self.neg)))] += 1

    def margins(self, d):
        d = np.asarray(d, float)
        return self.c_pos @ d[self.pos] / len(self.pos) - self.c_neg @ d[self.neg] / len(self.neg)

    def aucs(self, d):
        d = np.asarray(d, float)
        diff = d[self.pos][:, None] - d[self.neg][None]
        wins = (diff > 0) + 0.5 * (diff == 0)
        return ((self.c_pos @ wins) * self.c_neg).sum(1) / (len(self.pos) * len(self.neg))


def ci(vals):
    v = np.sort(vals)
    return float(v[int(0.025 * len(v))]), float(v[int(0.975 * len(v)) - 1])


def recovery(d_int, d_base, d_full, boot):
    """Share of the training gain in the margin that an intervention recovers, with its 95% interval:
    (margin(intervention) - margin(base)) / (margin(trained) - margin(base))."""
    y = boot.y
    p = (margin(d_int, y) - margin(d_base, y)) / (margin(d_full, y) - margin(d_base, y))
    b = boot.margins(d_base)
    return p, ci((boot.margins(d_int) - b) / (boot.margins(d_full) - b))


def fmt_ci(p, c, f="{:+.2f}"):
    return f"{f.format(p)} [{f.format(c[0])}, {f.format(c[1])}]"
