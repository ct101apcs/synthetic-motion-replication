"""Train Qwen3-VL-2B-Instruct with LoRA and GRPO on one condition (one GPU with about 46 GB, about 8.5 hours on an L40S).

  python part1_replication/train/train_grpo.py --condition real_labels --seed 0 --out real_labels-s0
  python part1_replication/train/train_grpo.py --condition shuffled_labels --permutation 1 --seed 0 --out shuffled_labels-perm1-s0

From Lei et al.: GRPO, 500 steps, 8 rollouts per prompt, accuracy reward 1.0 and format reward 0.3, vision encoder frozen.
Ours, because the paper does not give them or because of memory: LoRA (rank 32, alpha 64, dropout 0.05) on every linear layer of the
language model instead of updating all of it; learning rate 1e-5 with linear decay; 8 prompts x 8 rollouts per step.

Rollouts use temperature 0.7 without top-p or top-k. With them, vLLM renormalises its log-probabilities over the kept
tokens, TRL's importance ratio falls to about 0.04, and the gradients become about 25 times too small.
"""
import argparse
import json
import os
import sys
import time

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import paths  # noqa: E402
os.environ.setdefault("TRL_EXPERIMENTAL_SILENCE", "1")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

LORA_TARGET = r".*language_model.*\.(q_proj|k_proj|v_proj|o_proj|gate_proj|up_proj|down_proj)"
CONDITIONS = ["real_labels", "shuffled_labels", "shuffled_frames", "reversed_frames"]


class ListDataset:
    def __init__(self, rows):
        self.rows = rows

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        return self.rows[i]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--condition", required=True, choices=CONDITIONS)
    ap.add_argument("--out", required=True, help="folder under runs/, or an absolute path")
    ap.add_argument("--model", default=paths.BASE_MODEL)
    ap.add_argument("--max-steps", type=int, default=500)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--permutation", type=int, default=0, help="shuffled_labels: seed of the permutation")
    ap.add_argument("--lr", type=float, default=1e-5)
    ap.add_argument("--lora-r", type=int, default=32)
    ap.add_argument("--lora-alpha", type=int, default=64)
    ap.add_argument("--prompts-per-step", type=int, default=8)
    ap.add_argument("--num-generations", type=int, default=8)
    ap.add_argument("--micro-batch", type=int, default=4, help="completions per forward/backward")
    ap.add_argument("--max-completion", type=int, default=1024)
    ap.add_argument("--vllm-mem", type=float, default=0.3)
    ap.add_argument("--save-steps", type=int, default=100)
    ap.add_argument("--limit-items", type=int, default=0, help="use only the first N items (for a quick test)")
    a = ap.parse_args()

    out = a.out if os.path.isabs(a.out) else os.path.join(paths.RUNS, a.out)
    os.makedirs(out, exist_ok=True)

    import torch
    from peft import LoraConfig
    from transformers import AutoProcessor, Qwen3VLForConditionalGeneration
    from trl import GRPOConfig

    import training_data as D
    from video_grpo import VideoGRPOTrainer, make_rollout_func, patch_vllm_llm

    items = D.load_items()
    if a.limit_items:
        items = items[: a.limit_items]
    if a.condition == "shuffled_labels":
        items = D.permute_labels(items, seed=a.permutation)
    perm = D.load_frame_seeds() if a.condition == "shuffled_frames" else None
    proc = AutoProcessor.from_pretrained(a.model)
    store = D.VideoStore(items, processor=proc, perm_seeds=perm, reverse=a.condition == "reversed_frames")
    rows = [dict(prompt=D.build_prompt(it), rec_idx=it["rec_idx"], options=it["options"],
                 answer_letter=it["answer_letter"], answer_str=it["answer_str"]) for it in items]

    # rollout log: one line per completion (step, rec_idx, gold, parsed letter, rewards, text)
    flog = open(os.path.join(out, "rollouts.jsonl"), "a")
    import tomato_eval as TE

    def accuracy(completions, options, answer_letter, rec_idx, trainer_state=None, vllm_hf_prompt_match=None, **kw):
        r_acc = D.accuracy_reward(completions, options, answer_letter)
        r_fmt = D.format_reward(completions, options)
        step = trainer_state.global_step if trainer_state is not None else -1
        for j, c in enumerate(completions):
            t = D.completion_text(c)
            p = TE.parse_think(t, options[j])
            flog.write(json.dumps(dict(step=step, rec_idx=rec_idx[j], gold=answer_letter[j], letter=p["letter"],
                                       acc=r_acc[j], fmt=r_fmt[j], n_chars=len(t),
                                       prompt_match=None if vllm_hf_prompt_match is None else vllm_hf_prompt_match[j],
                                       text=t)) + "\n")
        flog.flush()
        return r_acc

    def fmt(completions, options, **kw):
        return D.format_reward(completions, options)

    patch_vllm_llm(max_video_pixels=D.N_FRAMES * 512 * 512)
    model = Qwen3VLForConditionalGeneration.from_pretrained(a.model, dtype=torch.bfloat16,
                                                            attn_implementation="sdpa")
    peft_config = LoraConfig(r=a.lora_r, lora_alpha=a.lora_alpha, lora_dropout=0.05, target_modules=LORA_TARGET,
                             task_type="CAUSAL_LM")
    grad_acc = a.prompts_per_step * a.num_generations // a.micro_batch
    cfg = GRPOConfig(
        output_dir=out, seed=a.seed, max_steps=a.max_steps, learning_rate=a.lr,
        per_device_train_batch_size=a.micro_batch, gradient_accumulation_steps=grad_acc,
        num_generations=a.num_generations, beta=0.0, loss_type="grpo", scale_rewards="group",
        temperature=0.7, top_p=1.0, top_k=None, max_completion_length=a.max_completion,
        use_vllm=True, vllm_mode="colocate", vllm_gpu_memory_utilization=a.vllm_mem, vllm_max_model_length=4096,
        reward_weights=[1.0, 0.3], bf16=True, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        logging_steps=1, save_steps=a.save_steps, report_to="none", remove_unused_columns=False,
        dataloader_num_workers=0,
    )
    trainer = VideoGRPOTrainer(model=model, reward_funcs=[accuracy, fmt], args=cfg, train_dataset=ListDataset(rows),
                               processing_class=proc, peft_config=peft_config,
                               rollout_func=make_rollout_func(store))
    n_train = sum(p.numel() for p in trainer.model.parameters() if p.requires_grad)
    vis_train = sum(p.numel() for n, p in trainer.model.named_parameters() if p.requires_grad and "visual" in n)
    meta = dict(args=vars(a), n_items=len(items), trainable_params=n_train,
                trainable_visual_params=vis_train, grad_acc=grad_acc, model=a.model,
                started=time.strftime("%Y-%m-%d %H:%M:%S"))
    json.dump(meta, open(os.path.join(out, "run_meta.json"), "w"), indent=1)
    print("run_meta", json.dumps(meta), flush=True)
    assert vis_train == 0, "vision tower must stay frozen"
    trainer.train()
    trainer.save_model(os.path.join(out, "final"))
    json.dump(trainer.state.log_history, open(os.path.join(out, "log_history.json"), "w"), indent=1)
    print("done", flush=True)


if __name__ == "__main__":
    main()
