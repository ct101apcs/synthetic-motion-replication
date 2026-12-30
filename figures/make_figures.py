"""Draw both figures from the saved scores (no GPU).   python figures/make_figures.py"""
import os
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, d) for d in ("shared", "part1_replication/analyze", "part2_where_training_acts")]
import accuracy as A  # noqa: E402
import layer_bands as LB  # noqa: E402
import patch_between_models as PB  # noqa: E402
import reversal_paired as RP  # noqa: E402
import scores as Q  # noqa: E402
import stats as S  # noqa: E402

BLUE, ORANGE, GRAY = "#257de0", "#f47230", "#8a8a8a"
INK, INK2, GRID, AXIS = "#191919", "#666666", "#e7e7e7", "#c2c2c2"
plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.edgecolor": AXIS, "xtick.color": INK2, "ytick.color": INK,
                     "axes.labelcolor": INK2, "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 10.5,
                     "axes.titleweight": "bold", "axes.titlelocation": "left", "font.family": "DejaVu Sans"})
ROWS = [("base", "Base model", GRAY), ("real-s0", "Real labels, run 1", BLUE), ("real-s1", "Real labels, run 2", BLUE),
        ("real-s2", "Real labels, run 3", BLUE), ("shuffled-a", "Shuffled labels, run 1", ORANGE),
        ("shuffled-b", "Shuffled labels, run 2", ORANGE)]


def figure1():
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.3), sharey=True, gridspec_kw={"wspace": 0.12})
    vf = {m: S.mean_sd([A.acc([r for r in A.items(f"{m}_tomato_seed{e}_think") if r["dimension"] == A.VF]) for e in range(3)])
          for m, _, _ in ROWS}
    syn = {m: S.mean_sd([A.acc(A.items(f"{m}_synthetic_seed{e}_think")) for e in range(3)]) for m, _, _ in ROWS}
    first = A.items("base_tomato_seed0_think")
    gold = [S.norm(r["answer_str"]) == S.ACC for r in first if r["dimension"] == A.VF]
    gold_syn = [S.norm(r["answer_str"]) == S.ACC for r in A.items("base_synthetic_seed0_think")]
    panels = [(axes[0], vf, "Real videos (TOMATO)", 100 * sum(gold) / len(gold)),
              (axes[1], syn, "New synthetic clips", 100 * sum(gold_syn) / len(gold_syn))]
    for ax, D, title, const in panels:
        for i, (m, _, c) in enumerate(ROWS):
            v, sd = D[m]
            ax.barh(i, v, height=0.56, color=c, zorder=2)
            ax.errorbar(v, i, xerr=sd, color=INK, lw=1, capsize=2, zorder=3)
            ax.text(v + sd + 1.5, i, f"{v:.0f}", va="center", fontsize=9,
                    bbox=dict(facecolor="white", edgecolor="none", pad=0.6), zorder=4)
        ax.axvline(const, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
        ax.text(const, -0.62, f'always "Accelerating.": {const:.0f}', ha="center", va="bottom", fontsize=8.5, color=INK2)
        ax.set(xlim=(0, 85), xlabel="accuracy (%)")
        ax.set_title(title, pad=16)
    orig, rev = ({m: RP.scores(m, "tomato", o) for m, _, _ in ROWS} for o in ("orig", "reverse"))
    uids = sorted(set.intersection(*(set(x) for x in [*orig.values(), *rev.values()])))
    y = [orig["base"][u][1] for u in uids]
    boot = S.Bootstrap(y)
    ax = axes[2]
    for i, (m, _, c) in enumerate(ROWS):
        d = [orig[m][u][0] - rev[m][u][0] for u in uids]
        lo, hi = S.ci(boot.aucs(d))
        ax.plot([lo, hi], [i, i], color=c, lw=2, zorder=2)
        ax.plot(S.auc(d, y), i, "o", ms=8, color=c, mec="white", mew=1.5, zorder=3)
        ax.text(hi + 0.01, i, f"{S.auc(d, y):.2f}", va="center", fontsize=9)
    ax.axvline(0.5, color=INK, lw=1, ls=(0, (4, 3)), zorder=1)
    ax.text(0.5, -0.62, "guessing", ha="center", va="bottom", fontsize=8.5, color=INK2)
    ax.set(xlim=(0.45, 0.85), xlabel="AUC, reversal-paired score")
    ax.set_title("Use of frame order (TOMATO)", pad=16)
    axes[0].set_yticks(range(len(ROWS)), [r[1] for r in ROWS])
    axes[0].set_ylim(len(ROWS) - 0.5, -0.65)
    for ax in axes:
        ax.grid(axis="x", color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.spines["left"].set_visible(ax is not axes[2])
    fig.savefig(os.path.join(ROOT, "figures", "fig1_replication.png"), dpi=200, bbox_inches="tight")


def figure2():
    fig, (a1, a2) = plt.subplots(1, 2, figsize=(11, 3.5), gridspec_kw={"width_ratios": [1, 1.35], "wspace": 0.25})
    rows = [("L0-13", "synthetic"), ("L0-13", "tomato"), ("L14-27", "synthetic"), ("L14-27", "tomato")]
    names = {"synthetic": "synthetic clips", "tomato": "real videos"}
    for i, (cfg, target) in enumerate(rows):
        uids, y = Q.clips(target)
        vals = []
        for m in Q.REAL:
            def d_of(c):
                o, r = ({x["uid"]: x["s"] for x in S.load_jsonl(LB.path(m, c, target, k))} for k in ("orig", "reverse"))
                return [o[u] - r[u] for u in uids]
            b = S.margin(Q.order_effect("base", target, "reverse", uids), y)
            vals.append((S.margin(d_of(cfg), y) - b) / (S.margin(d_of("full"), y) - b))
        mean = sum(vals) / 3
        a1.barh(i, mean, height=0.5, color=BLUE, alpha=1 if cfg == "L0-13" else 0.55, zorder=2)
        a1.plot(vals, [i] * 3, "o", ms=5, color="white", mec=INK, mew=1, zorder=3)
        a1.text(max(vals) + 0.03, i, f"{mean:.2f}", va="center", fontsize=9)
    a1.set_yticks(range(4), [f"Layers {c[1:].replace('-', '–')}, {names[t]}" for c, t in rows])
    a1.set(xlim=(0, 1), ylim=(3.6, -0.6), xlabel="share of the order-based gain reproduced")
    a1.set_title("Weight update applied to half the layers", pad=8)
    uids, y = Q.clips("synthetic")
    c = "patchrev"
    d_base, d_tuned = (Q.order_effect(m, "synthetic", c, uids) for m in ("base", "real-s0"))
    for pair, color, label in [("base_into_tuned", BLUE, "base states into trained model: gain lost"),
                               ("tuned_into_base", "#00b894", "trained states into base model: gain added"),
                               ("shuffled_into_base", ORANGE, "shuffled-label states into base model (control)")]:
        R = Q.load_patch_rows(PB.prefix(pair, "real-s0", "synthetic", c))
        xs = sorted(int(k.split("@")[0]) for k in R[uids[0]]["patched"] if k.endswith("@all|orig"))
        ys = []
        for L in xs:
            d = [R[u]["patched"][f"{L}@all|orig"] - R[u]["patched"][f"{L}@all|{c}"] for u in uids]
            f, t = (d_tuned, d_base) if pair == "base_into_tuned" else (d_base, d_tuned)
            ys.append((S.margin(d, y) - S.margin(f, y)) / (S.margin(t, y) - S.margin(f, y)))
        a2.plot(xs, ys, "-o", color=color, lw=2, ms=5, mec="white", mew=1, label=label, zorder=3)
    a2.axvspan(14, 27, color="#f4f4f4", zorder=0)
    a2.text(14.2, 1.09, "layers 14–27", fontsize=8.5, color=INK2, va="top")
    a2.set(xlim=(-0.5, 27), ylim=(-0.15, 1.12), xlabel="layer at which all hidden states are copied", ylabel="share of the gain")
    a2.set_title("Copying hidden states between models (synthetic clips)", pad=8)
    a2.legend(frameon=False, fontsize=8.5, loc="upper left", bbox_to_anchor=(0.0, -0.17))
    for ax, axis in ((a1, "x"), (a2, "y")):
        ax.grid(axis=axis, color=GRID, lw=0.8, zorder=0)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
    fig.savefig(os.path.join(ROOT, "figures", "fig2_where_training_acts.png"), dpi=200, bbox_inches="tight")


if __name__ == "__main__":
    figure1()
    figure2()
    print("figures/fig1_replication.png, figures/fig2_where_training_acts.png")
