"""Qwen3-VL-2B with hooks: score clips, copy hidden states between runs or models, and apply the LoRA update to chosen layers.

Inputs are those of tomato_eval.py --mode letters. The score is s = log p("Accelerating." letter) - log p("Decelerating." letter).

"Layer L" always means the hidden states at the INPUT of decoder layer L (0..27). Qwen3-VL also adds vision features to the
outputs of layers 0-2, so replacing the video states replaces everything the video tokens carry only from L = 3 on.
"""
import contextlib
import json
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
import tomato_eval as TE  # noqa: E402
from stats import ACC, DEC, letters_for, norm  # noqa: E402

FRAME_CACHE = os.path.join(paths.DATA, "frame_cache")
N_LAYERS = 28
VIDEO_PAD, VISION_START, VISION_END = 151656, 151652, 151653


# ----------------------------------------------------------------------------------------------- items and frames
def load_items(target):
    """Clips whose correct answer is "Accelerating." or "Decelerating.". target: tomato (164 clips) | synthetic (190)."""
    if target == "tomato":
        its = TE.load_questions(os.path.join(paths.TOMATO, "questions"), ["velocity&frequency"])
    elif target == "synthetic":
        its = TE.load_synth(paths.HELDOUT_ITEMS)
    else:
        raise ValueError(target)
    out = []
    for it in its:
        n = [norm(o) for o in it["options"]]
        if ACC in n and DEC in n and n[it["answer"]] in (ACC, DEC):
            out.append(dict(it, target=target, y=int(n[it["answer"]] == ACC), acc_letter=letters_for(len(n))[n.index(ACC)],
                            dec_letter=letters_for(len(n))[n.index(DEC)]))
    return out


def _vpath(it):
    if it["dimension"] == "synth_velocity":
        return os.path.join(it["demonstration_type"], it["key"] + ".mp4")
    return TE.video_path(os.path.join(paths.TOMATO, "videos"), it)


def frames(it):
    """Sampled frames in original order (cached on disk, uint8 T x H x W x 3) and the processor metadata."""
    os.makedirs(os.path.join(FRAME_CACHE, it["target"]), exist_ok=True)
    p = os.path.join(FRAME_CACHE, it["target"], it["uid"].replace("/", "__").replace("&", "and") + ".npz")
    if os.path.exists(p):
        z = np.load(p)
        return z["arr"], json.loads(str(z["meta"]))
    arr, meta, info = TE.sample_frames(_vpath(it), frame_max_tokens=256)
    np.savez(p, arr=arr, meta=json.dumps(meta))
    return arr, meta


def reorder(arr, order, uid):
    if order == "orig":
        return arr
    return np.ascontiguousarray(arr[TE.frame_order_index(order, len(arr), uid)])


# ----------------------------------------------------------------------------------------------- positions
def position_map(ids):
    """Token positions by name: patch0..patch7 (video tokens of each frame pair), video (all of them), timestamps (the time
    text before each pair) and markers (vision start/end tokens)."""
    ids = list(ids)
    n = len(ids)
    vs = [i for i, t in enumerate(ids) if t == VISION_START]
    ve = [i for i, t in enumerate(ids) if t == VISION_END]
    assert len(vs) == len(ve) == 8, (len(vs), len(ve))
    G = {}
    prev_end = 2  # 0 <|im_start|>, 1 user, 2 \n
    for k, (a, b) in enumerate(zip(vs, ve)):
        G[f"patch{k}"] = list(range(a + 1, b))
        assert all(ids[i] == VIDEO_PAD for i in G[f"patch{k}"])
        G[f"ts{k}"] = list(range(prev_end + 1, a))
        prev_end = b
    G["video"] = sum((G[f"patch{k}"] for k in range(8)), [])
    G["timestamps"] = sum((G[f"ts{k}"] for k in range(8)), [])
    G["markers"] = vs + ve
    return G, prev_end, n


def text_groups(G, last_vend, ids, tok):
    """Split the text after the video: head (instruction line), question, options, tail ("Answer:" and the template) and
    final (the last position, where the answer is read)."""
    n = len(ids)
    pieces = [tok.decode([t]) for t in ids]
    starts = {}
    acc = ""
    for i in range(last_vend + 1, n):
        line_start = acc.endswith("\n") or acc == ""
        if line_start:
            for key, pre in (("question", "Question"), ("options", "Options"), ("tail", "Answer")):
                if key not in starts and pieces[i].startswith(pre):
                    starts[key] = i
        acc += pieces[i]
    q, o, t = starts["question"], starts["options"], starts["tail"]
    assert last_vend < q < o < t < n - 1, (q, o, t, n)
    G["head"] = list(range(last_vend + 1, q))
    G["question"] = list(range(q, o))
    G["options"] = list(range(o, t))
    G["tail"] = list(range(t, n - 1))
    G["final"] = [n - 1]
    G["text"] = list(range(last_vend + 1, n))
    return G


# ----------------------------------------------------------------------------------------------- model
class Runner:
    """One HF Qwen3-VL model on the GPU. encode() builds inputs; score() runs the forward pass and returns the letter
    log-probs and s; hooks capture or overwrite the residual stream at decoder-layer inputs."""

    def __init__(self, path=None, device=None, processor=None):
        from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
        path = path or paths.BASE_MODEL
        device = device or ("cuda" if torch.cuda.is_available() else "cpu")
        self.proc = processor or AutoProcessor.from_pretrained(paths.BASE_MODEL)
        self.tok = self.proc.tokenizer
        self.let_ids = TE.letter_token_ids(self.tok)
        self.model = Qwen3VLForConditionalGeneration.from_pretrained(
            path, dtype=torch.bfloat16, attn_implementation="sdpa").to(device).eval()
        self.device = device
        self.layers = self.model.model.language_model.layers
        self._enc = {}
        self._vis = {}  # (uid, order) -> visual features (vision tower is frozen and shared by every model)
        self._vis_key = None
        self._wrap_visual()

    # -- visual-feature cache: get_video_features calls self.visual(pixel_values, grid_thw=...)
    def _wrap_visual(self):
        vis = self.model.model.visual
        orig = vis.forward
        runner = self

        def fwd(*a, **k):
            key = runner._vis_key
            if key is not None and key in runner._vis:
                return runner._vis[key]
            out = orig(*a, **k)
            if key is not None:
                runner._vis[key] = out
                if len(runner._vis) > 8:
                    runner._vis.pop(next(iter(runner._vis)))
            return out
        vis.forward = fwd

    def share_visual_cache(self, other):
        """Use the same visual-feature cache as another Runner (identical frozen vision towers)."""
        self._vis = other._vis

    def encode(self, it, order="orig"):
        key = (it["uid"], it["target"], order)
        if key in self._enc:
            return self._enc[key]
        from transformers.video_utils import VideoMetadata
        arr, meta = frames(it)
        arr = reorder(arr, order, it["uid"])
        text = self.proc.apply_chat_template(TE.build_messages(it["question"], it["options"], "letters"),
                                             tokenize=False, add_generation_prompt=True)
        vm = VideoMetadata(total_num_frames=meta["total_num_frames"], fps=meta["fps"], width=meta["width"],
                           height=meta["height"], duration=meta["duration"], video_backend="opencv",
                           frames_indices=list(meta["frames_indices"]))
        enc = self.proc(text=[text], videos=[arr], video_metadata=[vm], do_sample_frames=False, return_tensors="pt")
        ids = enc["input_ids"][0].tolist()
        G, last_vend, n = position_map(ids)
        G = text_groups(G, last_vend, ids, self.tok)
        inp = {k: v.to(self.device) for k, v in enc.items()}
        out = dict(inputs=inp, groups=G, n=n, ids=ids)
        self._enc[key] = out
        if len(self._enc) > 4:
            self._enc.pop(next(iter(self._enc)))
        return out

    @torch.no_grad()
    def score(self, it, order="orig", enc=None):
        """-> dict(letter_lp {L: logprob}, s). Hooks registered on self.layers apply."""
        enc = enc or self.encode(it, order)
        self._vis_key = (it["uid"], it["target"], order)
        try:
            out = self.model(**enc["inputs"], use_cache=False, logits_to_keep=1)
        finally:
            self._vis_key = None
        lp = torch.log_softmax(out.logits[0, -1].float(), -1)
        valid = letters_for(len(it["options"]))
        letter_lp = {L: TE.logsumexp([lp[i].item() for i in self.let_ids[L].values()]) for L in valid}
        return dict(letter_lp=letter_lp, s=letter_lp[it["acc_letter"]] - letter_lp[it["dec_letter"]])

    # -- hooks
    @contextlib.contextmanager
    def capture(self, layers, store):
        """store[L] = residual stream (n x d, bf16, on GPU) at the input of decoder layer L (L = 28: last output)."""
        hs = []
        for L in layers:
            if L < N_LAYERS:
                hs.append(self.layers[L].register_forward_pre_hook(
                    lambda m, a, kw, L=L: store.__setitem__(L, _hid(a, kw)[0].detach().clone()), with_kwargs=True))
            else:
                hs.append(self.layers[N_LAYERS - 1].register_forward_hook(
                    lambda m, a, o, L=L: store.__setitem__(L, (o[0] if isinstance(o, tuple) else o)[0].detach().clone())))
        try:
            yield store
        finally:
            for h in hs:
                h.remove()

    @contextlib.contextmanager
    def patch(self, edits):
        """edits: list of (layer, positions LongTensor, values (len(positions) x d)) -> residual at the input of decoder
        layer L is overwritten at those positions. Several edits on one layer apply in order."""
        by = {}
        for L, pos, val in edits:
            by.setdefault(L, []).append((pos, val))
        hs = []
        for L, lst in by.items():
            def pre(m, a, kw, lst=lst):
                h = _hid(a, kw)
                for pos, val in lst:
                    h[0, pos] = val.to(h.dtype)
                return None
            hs.append(self.layers[L].register_forward_pre_hook(pre, with_kwargs=True))
        try:
            yield
        finally:
            for h in hs:
                h.remove()


def _hid(a, kw):
    return a[0] if a else kw["hidden_states"]


# ----------------------------------------------------------------------------------------------- LoRA by layer
MODULES_ATTN = ("q_proj", "k_proj", "v_proj", "o_proj")
MODULES_MLP = ("gate_proj", "up_proj", "down_proj")


class LoraDelta:
    """The LoRA update of one adapter, applied to the base model for a chosen set of (layer, module) pairs. With every pair
    chosen, the scores equal those of the merged model. Base weights are kept and copied back, so rounding does not add up."""

    def __init__(self, runner, adapter_dir):
        from safetensors import safe_open
        cfg = json.load(open(os.path.join(adapter_dir, "adapter_config.json")))
        assert not cfg.get("use_rslora") and not cfg.get("use_dora")
        self.scale = cfg["lora_alpha"] / cfg["r"]
        self.runner = runner
        f = safe_open(os.path.join(adapter_dir, "adapter_model.safetensors"), "pt")
        self.ab = {}
        for k in f.keys():
            if ".lora_A." not in k:
                continue
            L = int(k.split(".layers.")[1].split(".")[0])
            mod = k.split(".lora_A.")[0].split(".")[-1]
            self.ab[(L, mod)] = (f.get_tensor(k), f.get_tensor(k.replace(".lora_A.", ".lora_B.")))
        self.base = {key: self._w(key).detach().clone() for key in self.ab}
        self.active = set()

    def _w(self, key):
        L, mod = key
        lay = self.runner.layers[L]
        return getattr(lay.self_attn if mod in MODULES_ATTN else lay.mlp, mod).weight

    @torch.no_grad()
    def set(self, keys):
        """Weights = base + delta on `keys` (iterable of (layer, module)), base elsewhere."""
        keys = set(keys)
        for key in self.ab:
            w = self._w(key)
            w.copy_(self.base[key])
            if key in keys:
                A, B = self.ab[key]
                d = (B.float() @ A.float()) * self.scale
                w.copy_((self.base[key].float() + d.to(w.device)).to(w.dtype))
        self.active = keys

    def keys(self, layers=range(N_LAYERS), modules=MODULES_ATTN + MODULES_MLP):
        layers, modules = set(layers), set(modules)
        return {k for k in self.ab if k[0] in layers and k[1] in modules}


def group_positions(G, name):
    """Positions of a group, or of several joined with "+" (e.g. question+options); "all" = the whole prompt."""
    if name == "all":
        return list(range(G["final"][0] + 1))
    return sorted(set(sum((G[x] for x in name.split("+")), [])))
