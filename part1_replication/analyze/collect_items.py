"""Keep only what the analysis needs from the evaluation output: results/raw/<name>/items.jsonl -> results/part1/items/<name>.jsonl.
Question texts and the models' full reasoning are left out.

  python part1_replication/analyze/collect_items.py [results/raw]
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import paths  # noqa: E402
import stats as S  # noqa: E402

KEEP = ("uid", "dimension", "options", "answer_str", "answer_letter", "parsed_letter", "correct", "letter_logprobs")


def slim(rows):
    return [{k: r[k] for k in KEEP if k in r} for r in {r["uid"]: r for r in rows}.values()]


if __name__ == "__main__":
    raw = sys.argv[1] if len(sys.argv) > 1 else os.path.join(paths.RESULTS, "raw")
    for name in sorted(os.listdir(raw)):
        p = os.path.join(raw, name, "items.jsonl")
        if os.path.exists(p):
            rows = slim(S.load_jsonl(p))
            S.save_jsonl(os.path.join(paths.RESULTS, "part1", "items", name + ".jsonl"), rows)
            print(name, len(rows))
