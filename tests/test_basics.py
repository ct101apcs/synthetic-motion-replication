"""Quick checks without a GPU, a model or the videos.   python -m pytest tests"""
import os
import sys

import pytest

ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")
sys.path[:0] = [os.path.join(ROOT, d) for d in ("shared", "part1_replication/train", "part2_where_training_acts")]
import layer_bands as LB  # noqa: E402
import scores as Q  # noqa: E402
import stats as S  # noqa: E402
import tomato_eval as TE  # noqa: E402
import training_data as TD  # noqa: E402

OPTIONS = ["Accelerating.", "Decelerating.", "Constant speed.", "Not moving at all."]


def test_auc_and_margin():
    y = [1, 1, 0, 0]
    assert S.auc([3, 2, 1, 0], y) == 1 and S.auc([1, 1, 1, 1], y) == 0.5
    assert S.margin([3, 1, 1, -1], y) == 2


def test_bootstrap_matches_direct_computation():
    y, d = [1, 0, 1, 0, 1, 0], [2.0, 1.5, 0.3, 0.3, -1.0, 0.1]
    boot = S.Bootstrap(y, n=50)
    for b in range(50):
        idx = [i for i, c in zip(boot.pos, boot.c_pos[b]) for _ in range(int(c))]
        idx += [i for i, c in zip(boot.neg, boot.c_neg[b]) for _ in range(int(c))]
        dd, yy = [d[i] for i in idx], [y[i] for i in idx]
        assert boot.margins(d)[b] == pytest.approx(S.margin(dd, yy)) and boot.aucs(d)[b] == pytest.approx(S.auc(dd, yy))


def test_recovery_endpoints():
    y = [1, 0] * 5
    boot = S.Bootstrap(y, n=20)
    base, full = [float(v) for v in y], [3.0 * v for v in y]
    assert S.recovery(base, base, full, boot)[0] == 0 and S.recovery(full, base, full, boot)[0] == 1


@pytest.mark.parametrize("text,letter", [("<thinking>x</thinking><answer>B</answer>", "B"), ("<answer>B. Decelerating.</answer>", "B"),
                                         ("<answer>A or B</answer>", None), ("The answer is B", None), ("<answer>G</answer>", None)])
def test_answer_parsing(text, letter):
    assert TE.parse_think(text, OPTIONS)["letter"] == letter


def test_rewards():
    good = "<thinking>x</thinking>\n<answer>A</answer>"
    assert TD.accuracy_reward([good, good], [OPTIONS] * 2, ["A", "B"]) == [1.0, 0.0]
    assert TD.format_reward([good, "<answer>A</answer>"], [OPTIONS] * 2) == [1.0, 0.0]


def test_frame_orders():
    assert list(TE.frame_order_index("patchrev", 6, "x")) == [4, 5, 2, 3, 0, 1]
    assert list(TE.frame_order_index("pairswap", 6, "x")) == [1, 0, 3, 2, 5, 4]
    assert sorted(TE.frame_order_index("shuffle", 16, "x")) == list(range(16))


def test_shuffled_labels_keep_the_answer_mix():
    items = [dict(rec_idx=i, options=OPTIONS[i % 4:] + OPTIONS[:i % 4], answer_str=OPTIONS[i % 3], answer_letter="?") for i in range(60)]
    out = TD.permute_labels(items, seed=0)
    assert sorted(i["answer_str"] for i in out) == sorted(i["answer_str"] for i in items)
    assert all(o["options"][ord(o["answer_letter"]) - 65] == o["answer_str"] for o in out)


def test_layer_groups():
    assert LB.parse("L0-13")[0] == set(range(14)) and LB.parse("full-L0-13")[0] == set(range(14, 28))
    assert LB.parse("L7-13:mlp")[1] == LB.MLP and LB.parse("L5")[0] == {5}


def test_saved_scores_are_complete():
    for target, n in (("tomato", 164), ("synthetic", 190)):
        for m in ("base", *Q.REAL, "shuffled-a", "shuffled-b"):
            for order in ("orig", "reverse", "patchrev", "pairswap", "shuffle"):
                assert len(Q.load_scores(m, target, order)) == n
