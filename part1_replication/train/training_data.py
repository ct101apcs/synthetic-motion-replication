"""Training data: items, prompts, frames, rewards and the control conditions.

Prompt and frame sampling are the ones used in evaluation (shared/tomato_eval.py). Synthetic videos are 512x512, which gives
2,048 video tokens for 16 frames.

Conditions (train_grpo.py --condition)
  real_labels      Lei et al.'s VELOCITY task.
  shuffled_labels  The 1,000 correct answers are permuted across records. Clips, prompts, option orders and the overall answer
                   mix stay the same, but the label no longer says anything about the clip.
  shuffled_frames  The frames of each clip are permuted. This run collapsed to one letter (see LIMITS.md).
  reversed_frames  The frames are played backwards with the original labels. No valid run (see LIMITS.md).

Rewards (Lei et al.): accuracy 1.0 if the answer tag holds the correct letter; format 0.3 if the completion is
<thinking>...</thinking><answer>X</answer> with a valid letter.
"""
import collections
import json
import os
import re
import sys
import threading

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import paths  # noqa: E402
import tomato_eval as TE  # noqa: E402

FRAME_SEEDS = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "data", "shuffled_frames_seeds.jsonl")
GEN_SUFFIX = re.compile(r"\s*Respond with only the letter \([A-Z](?:, [A-Z])*\) of the correct option\.\s*$")
N_FRAMES = 16


def load_items(path=paths.TRAIN_ITEMS):
    """One dict per record: rec_idx, record_id, video path, question (suffix removed), options, gold letter."""
    items = []
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        qa, vi = r["qa"], r["video_info"]
        q = GEN_SUFFIX.sub("", qa["question"])
        if q == qa["question"]:
            raise ValueError(f"line {i}: generator suffix not found in {qa['question']!r}")
        opts = list(qa["options"])
        gold = TE.letters_for(len(opts))[opts.index(qa["answer"])]
        items.append(dict(rec_idx=i, record_id=f"{vi['id']}:{qa['evidence']['object_id']}",
                          video=os.path.join(paths.TRAIN_DIR, vi["video_uri"]), question=q, options=opts,
                          answer_str=qa["answer"], answer_letter=gold, source=qa["evidence"].get("source")))
    return items


def permute_labels(items, seed=0):
    """Answer strings permuted across records (marginal kept exactly); gold letter recomputed per record."""
    import numpy as np
    perm = np.random.default_rng(seed).permutation(len(items))
    strs = [it["answer_str"] for it in items]
    out = []
    for it, j in zip(items, perm):
        new = strs[int(j)]
        if new not in it["options"]:
            raise ValueError(f"record {it['rec_idx']}: permuted answer {new!r} not among its options")
        d = dict(it, orig_answer_str=it["answer_str"], answer_str=new,
                 answer_letter=TE.letters_for(len(it["options"]))[it["options"].index(new)])
        out.append(d)
    return out


def load_frame_seeds(path=FRAME_SEEDS):
    out = {}
    for line in open(path):
        d = json.loads(line)
        out[d["record_id"]] = d["seed"]
    return out


def shuffle_perm(seed, n=N_FRAMES):
    import numpy as np
    rng = np.random.default_rng(seed)
    p = rng.permutation(n)
    while (p == np.arange(n)).all():
        p = rng.permutation(n)
    return p


def build_prompt(item):
    """Conversational prompt, identical to the evaluation's think prompt (one user turn: video, then Lei's text)."""
    return TE.build_messages(item["question"], item["options"], "think")


class VideoStore:
    """Frames per record (for vLLM) and processor outputs per record (for the training forward), with small caches."""

    def __init__(self, items, processor=None, perm_seeds=None, reverse=False, cache=256):
        self.items = {it["rec_idx"]: it for it in items}
        self.processor = processor
        self.perm_seeds = perm_seeds  # None = no shuffle
        self.reverse = reverse  # contents reversed, timestamps kept
        self.cache = cache
        self._frames = collections.OrderedDict()
        self._hf = collections.OrderedDict()
        self._lock = threading.Lock()

    def _put(self, d, k, v):
        with self._lock:
            d[k] = v
            d.move_to_end(k)
            while len(d) > self.cache:
                d.popitem(last=False)

    def frames(self, rec_idx):
        """-> (uint8 array 16 x H x W x 3, metadata dict for vLLM)."""
        if rec_idx in self._frames:
            return self._frames[rec_idx]
        it = self.items[rec_idx]
        arr, meta, info = TE.sample_frames(it["video"], N_FRAMES, jpeg=True)
        if self.perm_seeds is not None:
            arr = arr[shuffle_perm(self.perm_seeds[it["record_id"]])]
        if self.reverse:
            import numpy as np
            arr = np.ascontiguousarray(arr[::-1])
        out = (arr, meta)
        self._put(self._frames, rec_idx, out)
        return out

    def hf_inputs(self, rec_idx, prompt_text, device=None):
        """Processor outputs for one record and its chat-templated prompt text: dict(input_ids list[int],
        pixel_values_videos tensor, video_grid_thw tensor (1, 3))."""
        key = (rec_idx, prompt_text)
        if key in self._hf:
            return self._hf[key]
        from transformers.video_utils import VideoMetadata
        arr, meta = self.frames(rec_idx)
        vm = VideoMetadata(total_num_frames=meta["total_num_frames"], fps=meta["fps"], width=meta["width"],
                           height=meta["height"], duration=meta["duration"], video_backend="opencv",
                           frames_indices=list(meta["frames_indices"]))
        enc = self.processor(text=[prompt_text], videos=[arr], video_metadata=[vm], do_sample_frames=False,
                             return_tensors="pt")
        pv, grid = enc["pixel_values_videos"], enc["video_grid_thw"]
        if device is not None:
            pv, grid = pv.to(device), grid.to(device)
        out = dict(input_ids=enc["input_ids"][0].tolist(), pixel_values_videos=pv, video_grid_thw=grid)
        self._put(self._hf, key, out)
        return out


# ----------------------------------------------------------------------------------------------- rewards
FORMAT_RE = re.compile(r"\s*<thinking>.*?</thinking>\s*<answer>\s*([A-Z])\s*</answer>\s*", re.S)


def completion_text(c):
    return c[0]["content"] if isinstance(c, list) else c


def accuracy_reward(completions, options, answer_letter, **kw):
    out = []
    for c, opts, gold in zip(completions, options, answer_letter):
        p = TE.parse_think(completion_text(c), opts)
        out.append(1.0 if p["letter"] == gold else 0.0)
    return out


def format_reward(completions, options, **kw):
    out = []
    for c, opts in zip(completions, options):
        m = FORMAT_RE.fullmatch(completion_text(c))
        out.append(1.0 if m and m.group(1) in TE.letters_for(len(opts)) else 0.0)
    return out
