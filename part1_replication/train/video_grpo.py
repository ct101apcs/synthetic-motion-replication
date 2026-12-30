"""GRPO with video input: a small subclass of TRL 0.26.2's GRPOTrainer, which only supports images.

What it changes, and nothing else:
1. Rollouts. TRL's rollout hook receives the prompts of the batch; this file looks up the matching videos, generates with
   the shared vLLM engine, and returns the Hugging Face processor's token ids, so generation and training see the same prompt.
2. Forward passes. _get_per_token_logps_and_entropies is TRL's own logic with video tensors passed in. The tensors travel
   with their rows when TRL shuffles and splits the batch.
3. Engine options. vLLM is told to accept one video per prompt at the training resolution.

It overrides private TRL methods, so it needs exactly trl==0.26.2.
"""
import torch
from trl import GRPOTrainer
from trl.trainer.utils import entropy_from_logits, selective_log_softmax

VIDEO_KEYS = ("pv_list", "grid_list")


def patch_vllm_llm(max_video_pixels, max_num_batched_tokens=8192):
    """Wrap trl.trainer.grpo_trainer.LLM so the colocated engine accepts one video per prompt at the training size.
    max_video_pixels = T*H*W budget of the Qwen3-VL video processor (size.longest_edge)."""
    import trl.trainer.grpo_trainer as GT
    orig = GT.LLM
    if getattr(orig, "_video_patched", False):
        return

    def LLM(**kw):  # noqa: N802
        kw["limit_mm_per_prompt"] = {"video": 1, "image": 0}
        kw["mm_processor_kwargs"] = {"size": {"longest_edge": int(max_video_pixels), "shortest_edge": 4096}}
        kw["max_num_batched_tokens"] = max_num_batched_tokens
        return orig(**kw)

    LLM._video_patched = True
    GT.LLM = LLM


def make_rollout_func(store, sampling_overrides=None):
    """rollout_func(prompts, trainer) -> dict(prompt_ids, completion_ids, logprobs, vllm_hf_prompt_match)."""
    from vllm import SamplingParams

    def rollout(prompts, trainer):
        rows = trainer._rows
        if rows is None or len(rows) != len(prompts):
            raise RuntimeError(f"rollout rows {None if rows is None else len(rows)} != prompts {len(prompts)}")
        kw = dict(n=1, temperature=trainer.temperature, top_p=trainer.top_p,
                  top_k=-1 if trainer.top_k is None else trainer.top_k,
                  repetition_penalty=trainer.repetition_penalty, max_tokens=trainer.max_completion_length,
                  logprobs=0)
        kw.update(sampling_overrides or {})
        reqs = []
        for p, i in zip(prompts, rows):
            arr, meta = store.frames(i)
            reqs.append({"prompt": p, "multi_modal_data": {"video": (arr, meta)}})
        outs = trainer.llm.generate(reqs, sampling_params=SamplingParams(**kw), use_tqdm=False)
        dev = trainer.accelerator.device
        hf = [store.hf_inputs(i, p, device=dev) for p, i in zip(prompts, rows)]
        trainer._side_video = [(h["pixel_values_videos"], h["video_grid_thw"]) for h in hf]
        prompt_ids = [h["input_ids"] for h in hf]
        match = [list(o.prompt_token_ids) == pid for o, pid in zip(outs, prompt_ids)]
        completion_ids = [list(o.outputs[0].token_ids) for o in outs]
        logprobs = [[next(iter(lp.values())).logprob for lp in o.outputs[0].logprobs] for o in outs]
        return dict(prompt_ids=prompt_ids, completion_ids=completion_ids, logprobs=logprobs,
                    vllm_hf_prompt_match=match)

    return rollout


class VideoGRPOTrainer(GRPOTrainer):
    _rows = None
    _side_video = None

    def _set_signature_columns_if_needed(self):
        if self._signature_columns is None:
            self._signature_columns = ["prompt", "rec_idx", "options", "answer_letter", "answer_str"]

    def _generate_and_score_completions(self, inputs):
        self._rows = [x["rec_idx"] for x in inputs]
        self._side_video = None
        try:
            out = super()._generate_and_score_completions(inputs)
            if self._side_video is None or len(self._side_video) != out["prompt_ids"].size(0):
                raise RuntimeError("video side list missing or misaligned after generation")
            out["pv_list"] = [pv for pv, _ in self._side_video]
            out["grid_list"] = [g for _, g in self._side_video]
            return out
        finally:
            self._rows = None
            self._side_video = None

    def _compute_loss(self, model, inputs):
        self._side_video = list(zip(inputs["pv_list"], inputs["grid_list"]))
        try:
            return super()._compute_loss(model, inputs)
        finally:
            self._side_video = None

    def _get_per_token_logps_and_entropies(self, model, input_ids, attention_mask, logits_to_keep, batch_size=None,
                                           compute_entropy=False, **unused_image_kwargs):
        """TRL 0.26.2's method with video tensors per chunk instead of image tensors."""
        side = self._side_video
        if side is None or len(side) != input_ids.size(0):
            raise RuntimeError(f"video side list {None if side is None else len(side)} != rows {input_ids.size(0)}")
        batch_size = batch_size or input_ids.size(0)
        all_logps, all_entropies = [], []
        for start in range(0, input_ids.size(0), batch_size):
            end = start + batch_size
            model_inputs = {"input_ids": input_ids[start:end], "attention_mask": attention_mask[start:end]}
            model_inputs["pixel_values_videos"] = torch.cat([pv for pv, _ in side[start:end]], dim=0)
            model_inputs["video_grid_thw"] = torch.cat([g for _, g in side[start:end]], dim=0)
            if "logits_to_keep" in self.model_kwarg_keys:
                model_inputs["logits_to_keep"] = logits_to_keep + 1
            model_inputs["use_cache"] = False
            logits = model(**model_inputs).logits
            logits = logits[:, :-1, :]
            logits = logits[:, -logits_to_keep:, :]
            logits = logits / self.temperature
            completion_ids = input_ids[start:end, -logits_to_keep:]
            all_logps.append(selective_log_softmax(logits, completion_ids))
            if compute_entropy:
                with torch.no_grad():
                    all_entropies.append(entropy_from_logits(logits))
        logps = torch.cat(all_logps, dim=0)
        entropies = torch.cat(all_entropies, dim=0) if compute_entropy else None
        return logps, entropies
