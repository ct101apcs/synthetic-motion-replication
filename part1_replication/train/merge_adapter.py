"""Merge a LoRA adapter into the base model, for evaluation with vLLM and for patching between models.

  python part1_replication/train/merge_adapter.py real_labels-s0      # runs/<name>/final -> runs/<name>/merged
"""
import os
import sys

import torch
from peft import PeftModel
from transformers import AutoProcessor, GenerationConfig, Qwen3VLForConditionalGeneration

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "shared"))
import paths  # noqa: E402

run = os.path.join(paths.RUNS, sys.argv[1])
out = os.path.join(run, "merged")
base = Qwen3VLForConditionalGeneration.from_pretrained(paths.BASE_MODEL, dtype=torch.bfloat16, device_map="cpu")
model = PeftModel.from_pretrained(base, os.path.join(run, "final")).merge_and_unload()
model.save_pretrained(out, safe_serialization=True)
AutoProcessor.from_pretrained(paths.BASE_MODEL).save_pretrained(out)
GenerationConfig.from_pretrained(paths.BASE_MODEL).save_pretrained(out)
print("merged ->", out)
