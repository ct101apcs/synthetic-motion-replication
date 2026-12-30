"""Evaluate one model on TOMATO, or on the held-out synthetic clips (--items), with Lei et al.'s prompt. Needs a GPU.

  python shared/tomato_eval.py --model <folder or id> --name base --mode think --seed 0
  python shared/tomato_eval.py --model <...> --name base --mode letters --dims "velocity&frequency"

Modes
  think    Lei Appendix A.2 prompt. The model reasons, then answers in <answer> tags. Sampling follows the Qwen3-VL model
           card (temperature 0.7, top_p 0.8, top_k 20, presence penalty 1.5); use several --seed values.
           An answer without a valid tag counts as wrong.
  letters  The same prompt without the thinking sentence. One forward step gives the log-probability of every option
           letter ("X" and " X" added up). This score has no sampling noise.

Video input follows TOMATO's own code: 16 evenly spaced frames, each saved as JPEG and read back. Frames are resized to at most
256 cells of 32x32 pixels (--frame-max-tokens), which is the training resolution. The clip's real times are passed on.

--frame-order changes the order of the frame contents and keeps the timestamps sorted. Qwen3-VL reads frames in pairs:
  reverse   all 16 frames backwards           patchrev  the 8 pairs backwards, order inside each pair kept
  shuffle   a fixed random order per clip     pairswap  the two frames inside each pair swapped, pair order kept

Output: results/raw/<name>_<mode>/items.jsonl. Finished items are skipped when the command is run again.
"""
import argparse
import concurrent.futures as cf
import io
import json
import math
import os
import re
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import paths  # noqa: E402
from stats import letters_for  # noqa: E402

DIMS = ["count", "direction", "rotation", "shape&trend", "velocity&frequency", "visual_cues"]  # TOMATO config.json
ABBR = {"count": "cnt", "direction": "dir", "rotation": "rot", "shape&trend": "s&t",
        "velocity&frequency": "v&f", "visual_cues": "vis"}  # Lei Table 2 column names

# ----------------------------------------------------------------------------------------------- prompt (Lei A.2)
LEI_HEAD = ("Select the best answer to the following multiple-choice question based on the video. "
            "Respond with only the letter ({letters}) of the correct option. The best answer is:")
LEI_THINK = ("Output your thinking in <thinking> </thinking> and final answer in <answer> </answer> tags. "
             "Your answer must be a single letter.")


def letter_list(n):
    """Lei: "(A, B, C or D)" for 4 options -> same pattern for n options: commas, "or" before the last letter."""
    ls = letters_for(n)
    return ", ".join(ls[:-1]) + " or " + ls[-1]


def build_text(question, options, mode):
    """Lei's A.2 prompt as one string, '<video>' marking where the video goes. Options as TOMATO writes them
    ("{letter}. {option}"); TOMATO option strings already carry their own period or not."""
    lines = ["<video>", LEI_HEAD.format(letters=letter_list(len(options))), f"Question: {question}", "Options:"]
    lines += [f"{L}. {o}" for L, o in zip(letters_for(len(options)), options)]
    lines.append("Answer:")
    if mode == "think":
        lines.append(LEI_THINK)
    elif mode != "letters":
        raise ValueError(mode)
    return "\n".join(lines)


def build_messages(question, options, mode):
    """One user turn, no system prompt (as in TOMATO's code). Lei's '<video>' line becomes the video item;
    the text that follows keeps its leading line break, so the prompt is Lei's string with <video> replaced."""
    text = build_text(question, options, mode)
    assert text.startswith("<video>")
    return [{"role": "user", "content": [{"type": "video"}, {"type": "text", "text": text[len("<video>"):]}]}]


# ----------------------------------------------------------------------------------------------- parsing (think)
TAG_RE = re.compile(r"<answer>(.*?)</answer>", re.S)          # Lei A.2: "parsed from the <answer> tag with a regex"
STRICT_RE = re.compile(r"\(?([A-Z])\)?(?:\s*[.:)]\s*(.*))?", re.S)   # "B", "(B)", "B.", "B. Constant speed."
LOOSE_LETTER_RE = re.compile(r"\(?([A-Za-z])\)?\s*[.:)]?", re.S)
OPEN_TAG_RE = re.compile(r"<answer>\s*\(?([A-Z])\b")  # only tried when no closed tag exists
ANSWER_IS_RE = re.compile(r"(?:answer|Answer|ANSWER)\s*(?:is|:)\s*:?\s*\(?\*{0,2}([A-Z])\b")
LEAD_RE = re.compile(r"\s*\(?([A-Z])\)?(?:[.:)]|\s*$)")
THINK_BLOCK_RE = re.compile(r"<thinking>.*?(?:</thinking>|$)", re.S)


def _norm(s):
    return re.sub(r"[\s.]+$", "", s.strip()).lower()


def parse_think(text, options):
    """-> dict(letter, rule, fallback_letter, fallback_rule, n_tags).

    Primary (the score): the first <answer>...</answer> block; its content, stripped, must be one upper-case option
    letter, optionally in parentheses and/or followed by '.', ':' or ')' and the option text. Anything else (two
    letters, lower case, a letter outside the item's options, no closed tag) is unparsable and counts as wrong.
    Fallback (reported separately): lower-case letter in the tag; option text in the tag; an unclosed <answer>X;
    "answer is X"/"Answer: X" (last); a leading letter; exactly one option string outside <thinking>."""
    valid = letters_for(len(options))
    tags = TAG_RE.findall(text)
    out = dict(letter=None, rule="none", fallback_letter=None, fallback_rule="none", n_tags=len(tags))
    if tags:
        inner = tags[0].strip()
        m = STRICT_RE.fullmatch(inner)
        if m and m.group(1) in valid:
            out.update(letter=m.group(1), rule="tag")
            return out
    # ---- fallback chain
    if tags:
        inner = tags[0].strip()
        m = LOOSE_LETTER_RE.fullmatch(inner)
        if m and m.group(1).upper() in valid:
            out.update(fallback_letter=m.group(1).upper(), fallback_rule="tag_loose_letter")
            return out
        hits = [L for L, o in zip(valid, options) if _norm(o) == _norm(inner)]
        if len(hits) == 1:
            out.update(fallback_letter=hits[0], fallback_rule="tag_option_text")
            return out
        return out  # a closed tag with something else in it (e.g. two letters): ambiguous, no fallback
    m = OPEN_TAG_RE.search(text)
    if m and m.group(1) in valid:
        out.update(fallback_letter=m.group(1), fallback_rule="open_tag")
        return out
    ms = [x for x in ANSWER_IS_RE.findall(text) if x in valid]
    if ms:
        out.update(fallback_letter=ms[-1], fallback_rule="answer_is")
        return out
    m = LEAD_RE.match(text)
    if m and m.group(1) in valid:
        out.update(fallback_letter=m.group(1), fallback_rule="leading_letter")
        return out
    rest = THINK_BLOCK_RE.sub(" ", text).lower()
    hits = [L for L, o in zip(valid, options) if _norm(o) and _norm(o) in rest]
    if len(hits) == 1:
        out.update(fallback_letter=hits[0], fallback_rule="option_text")
    return out


# ----------------------------------------------------------------------------------------------- letter tokens
def letter_token_ids(tokenizer, n=7):
    """{letter: {variant: token id}} for the variants "X" and " X"; each must be a single token."""
    out = {}
    for L in letters_for(n):
        out[L] = {}
        for v in (L, " " + L):
            ids = tokenizer.encode(v, add_special_tokens=False)
            if len(ids) != 1:
                raise RuntimeError(f"letter variant {v!r} is not one token: {ids}")
            out[L][v] = ids[0]
    return out


def logsumexp(xs):
    xs = [x for x in xs if x is not None and x > -math.inf]
    if not xs:
        return -math.inf
    m = max(xs)
    return m + math.log(sum(math.exp(x - m) for x in xs))


# ----------------------------------------------------------------------------------------------- data
def load_questions(qdir, dims=None):
    items = []
    for dim in DIMS:
        if dims and dim not in dims:
            continue
        path = os.path.join(qdir, f"{dim}.json")
        with open(path) as f:
            d = json.load(f)
        for qid, q in d.items():
            items.append(dict(uid=f"{dim}/{qid}", dimension=dim, qid=qid, key=q["key"],
                              demonstration_type=q["demonstration_type"], question=q["question"],
                              options=q["options"], answer=q["answer"]))
    return items


SYNTH_SUFFIX = re.compile(r"\s*Respond with only the letter \([A-Z](?:, [A-Z])*\) of the correct option\.\s*$")


def load_synth(path):
    """Generator records (jsonl) as evaluation items. The generator's own instruction line is removed from the question,
    as in training, because Lei's prompt already contains it."""
    items, base = [], os.path.dirname(os.path.abspath(path))
    for i, line in enumerate(open(path, encoding="utf-8")):
        r = json.loads(line)
        qa, vi = r["qa"], r["video_info"]
        q = SYNTH_SUFFIX.sub("", qa["question"])
        uri = vi["video_uri"]
        items.append(dict(uid=f"synth_velocity/{i}", dimension="synth_velocity", qid=str(i),
                          key=os.path.splitext(os.path.basename(uri))[0],
                          demonstration_type=os.path.join(base, os.path.dirname(uri)), question=q,
                          options=list(qa["options"]), answer=list(qa["options"]).index(qa["answer"]),
                          record_id=f"{vi['id']}:{qa['evidence']['object_id']}"))
    return items


def video_path(video_root, it):
    """videos/<demonstration_type>/<key>.mp4."""
    return os.path.join(video_root, it["demonstration_type"], it["key"] + ".mp4")


CELL = 32  # Qwen3-VL: patch size 16 x spatial merge 2


def _floor(x, f):
    return math.floor(x / f) * f


def _ceil(x, f):
    return math.ceil(x / f) * f


def resized_shape(h, w, max_pixels, min_pixels=128 * CELL ** 2, factor=CELL):
    """smart_resize from qwen_vl_utils 0.0.14."""
    hb, wb = max(factor, round(h / factor) * factor), max(factor, round(w / factor) * factor)
    if hb * wb > max_pixels:
        beta = math.sqrt(h * w / max_pixels)
        hb, wb = _floor(h / beta, factor), _floor(w / beta, factor)
    elif hb * wb < min_pixels:
        beta = math.sqrt(min_pixels / (h * w))
        hb, wb = _ceil(h * beta, factor), _ceil(w * beta, factor)
    return int(hb), int(wb)


def sample_frames(path, n_frames=16, jpeg=True, frame_max_tokens=None):
    """TOMATO's frame sampling, without holding every frame in memory: count the readable frames, then keep
    np.linspace(0, n - 1, n_frames, dtype=int). Returns (uint8 array T x H x W x 3, metadata for the model, info)."""
    import cv2
    import numpy as np
    from PIL import Image
    cap = cv2.VideoCapture(path)
    if not cap.isOpened():
        raise ValueError(f"could not open {path}")
    fps = cap.get(cv2.CAP_PROP_FPS)
    total = 0
    while cap.read()[0]:
        total += 1
    cap.release()
    if total == 0:
        raise ValueError(f"no readable frames in {path}")
    fps_ok = bool(fps and fps > 0 and math.isfinite(fps))
    idx = np.linspace(0, total - 1, n_frames, dtype=int).tolist()
    want = {}
    for j, i in enumerate(idx):
        want.setdefault(i, []).append(j)
    frames = [None] * n_frames
    cap = cv2.VideoCapture(path)
    i = 0
    while i <= idx[-1]:
        ok, fr = cap.read()
        if not ok:
            break
        if i in want:
            if jpeg:
                ok2, buf = cv2.imencode(".jpg", fr)
                img = np.asarray(Image.open(io.BytesIO(buf.tobytes())).convert("RGB"))
            else:
                img = cv2.cvtColor(fr, cv2.COLOR_BGR2RGB)
            for j in want[i]:
                frames[j] = img
        i += 1
    cap.release()
    if any(f is None for f in frames):
        raise ValueError(f"second pass read only {i} of {total} frames in {path}")
    if frame_max_tokens:
        h0, w0 = frames[0].shape[:2]
        rh, rw = resized_shape(h0, w0, frame_max_tokens * CELL ** 2)
        frames = [np.asarray(Image.fromarray(f).resize((rw, rh), Image.BICUBIC)) for f in frames]
    arr = np.stack(frames)
    fps_used = float(fps) if fps_ok else 24.0  # the processor's own default when the rate is unknown
    meta = dict(fps=fps_used, frames_indices=idx, total_num_frames=total, duration=total / fps_used,
                width=int(arr.shape[2]), height=int(arr.shape[1]), video_backend="opencv", do_sample_frames=False)
    info = dict(fps=fps_used, total_frames=total, frames_indices=idx, width=meta["width"], height=meta["height"])
    return arr, meta, info


def frame_order_index(order, n, uid):
    """Frame order for --frame-order (see the top of this file). The shuffle is seeded by the item id, so every model
    sees the same one."""
    import zlib

    import numpy as np
    if order == "reverse":
        return np.arange(n)[::-1].copy()
    if order in ("patchrev", "pairswap"):
        if n % 2:
            raise ValueError(f"{order} needs an even frame count, got {n}")
        pairs = np.arange(n).reshape(-1, 2)
        return (pairs[::-1] if order == "patchrev" else pairs[:, ::-1]).reshape(-1).copy()
    rng = np.random.default_rng(zlib.crc32(uid.encode()))
    p = rng.permutation(n)
    while (p == np.arange(n)).all():
        p = rng.permutation(n)
    return p


# ----------------------------------------------------------------------------------------------- run
def log(fh, msg):
    line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
    print(line, flush=True)
    if fh:
        fh.write(line + "\n")
        fh.flush()


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--mode", required=True, choices=["think", "letters"])
    ap.add_argument("--model", default=paths.BASE_MODEL)
    ap.add_argument("--name", required=True, help="output folder = results/raw/<name>_<mode>")
    ap.add_argument("--questions", default=os.path.join(paths.TOMATO, "questions"))
    ap.add_argument("--video-root", default=os.path.join(paths.TOMATO, "videos"))
    ap.add_argument("--out-dir", default=None)
    ap.add_argument("--dims", default=None, help="comma-separated subset of dimensions")
    ap.add_argument("--limit", type=int, default=0, help="only the first N items per dimension")
    ap.add_argument("--frame-max-tokens", type=int, default=256, help="resize each frame to at most this many 32x32 cells")
    ap.add_argument("--frame-order", default="orig", choices=["orig", "reverse", "shuffle", "patchrev", "pairswap"])
    ap.add_argument("--items", default=None, help="evaluate generator records instead of TOMATO, e.g. the held-out clips")
    ap.add_argument("--max-tokens", type=int, default=16384, help="think mode only")
    ap.add_argument("--seed", type=int, default=0, help="sampling seed (think mode)")
    ap.add_argument("--max-model-len", type=int, default=32768)
    ap.add_argument("--gpu-mem", type=float, default=0.75)
    ap.add_argument("--chunk", type=int, default=32, help="items per generate call")
    ap.add_argument("--decode-workers", type=int, default=8)
    ap.add_argument("--dry-run", action="store_true", help="CPU only: decode videos and build prompts, no model")
    a = ap.parse_args()
    out = a.out_dir or os.path.join(paths.RESULTS, "raw", f"{a.name}_{a.mode}")
    os.makedirs(out, exist_ok=True)
    if a.items:
        items = load_synth(a.items)
    else:
        items = load_questions(a.questions, a.dims.split(",") if a.dims else None)
    if a.limit:
        per = {}
        items = [it for it in items if per.setdefault(it["dimension"], []).append(1) or len(per[it["dimension"]]) <= a.limit]
    items_path = os.path.join(out, "items.jsonl")
    done = set()
    if os.path.exists(items_path):
        with open(items_path) as f:
            done = {json.loads(l)["uid"] for l in f if l.strip()}
    todo = [it for it in items if it["uid"] not in done]
    lf = open(os.path.join(out, "run.log"), "a")
    log(lf, f"start mode={a.mode} items={len(items)} done={len(done)} todo={len(todo)} out={out}")

    from transformers import AutoProcessor
    proc = AutoProcessor.from_pretrained(a.model)
    tok = proc.tokenizer
    let_ids = letter_token_ids(tok)
    if a.mode == "think":
        sampling = dict(temperature=0.7, top_p=0.8, top_k=20, repetition_penalty=1.0, presence_penalty=1.5,
                        max_tokens=a.max_tokens, seed=a.seed)
    else:
        sampling = dict(temperature=0.0, top_p=1.0, top_k=0, repetition_penalty=1.0, max_tokens=1, logprobs=-1,
                        detokenize=False, seed=0)
    config = dict(mode=a.mode, model=a.model, n_items=len(items), dims=a.dims, limit=a.limit, items=a.items,
                  frame_max_tokens=a.frame_max_tokens, frame_order=a.frame_order, sampling=sampling,
                  max_model_len=a.max_model_len)
    cpath = os.path.join(out, "config.json")
    if os.path.exists(cpath) and done:
        old = json.load(open(cpath))
        diff = [k for k in config if json.dumps(old.get(k), sort_keys=True) != json.dumps(config[k], sort_keys=True)]
        if diff:
            sys.exit(f"settings differ from the existing run in {diff}; use another --name")
    json.dump(config, open(cpath, "w"), indent=1)
    if not todo:
        log(lf, "nothing to do")
        return

    def prep(it):
        p = video_path(a.video_root, it)
        if not os.path.exists(p):
            return it, None, None, None, f"missing {p}"
        try:
            arr, meta, info = sample_frames(p, frame_max_tokens=a.frame_max_tokens)
        except Exception as e:
            return it, None, None, None, f"{type(e).__name__}: {e}"
        if a.frame_order != "orig":
            import numpy as np
            arr = np.ascontiguousarray(arr[frame_order_index(a.frame_order, len(arr), it["uid"])])
        text = proc.apply_chat_template(build_messages(it["question"], it["options"], a.mode), tokenize=False,
                                        add_generation_prompt=True)
        return it, arr, meta, info, text

    llm = None
    if not a.dry_run:
        from vllm import LLM, SamplingParams
        llm = LLM(model=a.model, max_model_len=a.max_model_len, gpu_memory_utilization=a.gpu_mem, seed=0,
                  limit_mm_per_prompt={"video": 1, "image": 0}, max_logprobs=-1)
        params = SamplingParams(**sampling)
        log(lf, "model loaded")

    pool = cf.ThreadPoolExecutor(a.decode_workers)
    chunks = [todo[i:i + a.chunk] for i in range(0, len(todo), a.chunk)]
    nxt = [pool.submit(prep, it) for it in chunks[0]]
    t0, n_done, n_skip, trunc_all = time.time(), 0, 0, 0
    with open(items_path, "a") as rf:
        for ci in range(len(chunks)):
            ready = [f.result() for f in nxt]
            nxt = [pool.submit(prep, it) for it in chunks[ci + 1]] if ci + 1 < len(chunks) else []
            ok = []
            for it, arr, meta, info, text in ready:
                if arr is None:
                    n_skip += 1
                    log(lf, f"skip {it['uid']}: {text}")
                else:
                    ok.append((it, arr, meta, info, text))
            if not ok:
                continue
            if a.dry_run:
                for it, arr, meta, info, text in ok:
                    log(lf, f"dry {it['uid']} frames {arr.shape} fps {info['fps']} idx {info['frames_indices']}")
                n_done += len(ok)
                continue
            inputs = [dict(prompt=text, multi_modal_data={"video": (arr, meta)}) for it, arr, meta, info, text in ok]
            tc = time.time()
            res = llm.generate(inputs, params, use_tqdm=False)
            trunc = unp = 0
            for (it, arr, meta, info, text), r in zip(ok, res):
                o = r.outputs[0]
                opts = it["options"]
                valid = letters_for(len(opts))
                gold = valid[it["answer"]]
                rec = dict(uid=it["uid"], dimension=it["dimension"], qid=it["qid"], key=it["key"],
                           demonstration_type=it["demonstration_type"], question=it["question"], options=opts,
                           answer=it["answer"], answer_letter=gold, answer_str=opts[it["answer"]],
                           n_options=len(opts), video=info, n_prompt_tokens=len(r.prompt_token_ids),
                           n_out_tokens=len(o.token_ids), finish_reason=o.finish_reason)
                if a.mode == "think":
                    p = parse_think(o.text, opts)
                    rec.update(raw_output=o.text, parsed_letter=p["letter"], parse_rule=p["rule"],
                               fallback_letter=p["fallback_letter"], fallback_rule=p["fallback_rule"],
                               n_answer_tags=p["n_tags"], correct=p["letter"] == gold,
                               correct_fallback=(p["letter"] or p["fallback_letter"]) == gold)
                    unp += p["letter"] is None
                else:
                    lp = o.logprobs[0]
                    tid = o.token_ids[0]
                    var = {L: {v: (lp[i].logprob if i in lp else None) for v, i in let_ids[L].items()} for L in valid}
                    letter_lp = {L: logsumexp(list(var[L].values())) for L in valid}
                    pred = max(valid, key=lambda L: letter_lp[L])
                    others = [letter_lp[L] for L in valid if L != gold]
                    gen_tok = tok.decode([tid])
                    rec.update(raw_output=gen_tok, generated_token_id=tid, generated_logprob=lp[tid].logprob,
                               letter_logprobs=letter_lp, letter_variant_logprobs=var,
                               letter_mass=sum(math.exp(x) for x in letter_lp.values() if x > -math.inf),
                               generated_is_option_letter=gen_tok.strip() in valid,
                               parsed_letter=pred, correct=pred == gold, margin=letter_lp[gold] - max(others))
                    unp += gen_tok.strip() not in valid
                trunc += o.finish_reason == "length" and a.mode == "think"
                rf.write(json.dumps(rec) + "\n")
            rf.flush()
            trunc_all += trunc
            n_done += len(ok)
            el = time.time() - t0
            log(lf, f"{len(done) + n_done}/{len(items)} chunk {time.time() - tc:.0f}s | {n_done / el:.2f} it/s | "
                    f"ETA {(len(todo) - n_done - n_skip) / max(n_done / el, 1e-9) / 60:.0f} min | truncated {trunc} "
                    f"{'unparsable' if a.mode == 'think' else 'top-1 not a letter'} {unp}")
    pool.shutdown()
    log(lf, f"finished: {n_done} items {'decoded (dry run, nothing written)' if a.dry_run else 'written'}, "
            f"{n_skip} skipped, {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
