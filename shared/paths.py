"""Where everything lives. Override with environment variables if your copies are elsewhere."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
BASE_MODEL = os.environ.get("BASE_MODEL", "Qwen/Qwen3-VL-2B-Instruct")  # Hugging Face id or a local folder
DATA = os.environ.get("DATA_DIR", os.path.join(ROOT, "data"))
RUNS = os.environ.get("RUNS_DIR", os.path.join(ROOT, "runs"))
RESULTS = os.environ.get("RESULTS_DIR", os.path.join(ROOT, "results"))

TOMATO = os.path.join(DATA, "tomato")                     # questions/*.json and videos/
TRAIN_DIR = os.path.join(DATA, "velocity")                # the 1,000 training records and their videos
HELDOUT_DIR = os.path.join(DATA, "velocity_heldout")      # new scenes from the same generator
TRAIN_ITEMS = os.path.join(TRAIN_DIR, "records_1000.jsonl")
HELDOUT_ITEMS = os.path.join(HELDOUT_DIR, "heldout.jsonl")
GENERATOR = os.environ.get("GENERATOR_DIR", os.path.join(DATA, "pandoras-motion-box"))  # Lei et al.'s released code

# Trained models. "real" = Lei's VELOCITY task; "shuffled" = the same clips and prompts with the answers permuted.
MODELS = {
    "real-s0": "real_labels-s0",
    "real-s1": "real_labels-s1",
    "real-s2": "real_labels-s2",
    "shuffled-a": "shuffled_labels-perm0-s2",
    "shuffled-b": "shuffled_labels-perm1-s0",
}


def adapter_dir(name):
    return os.path.join(RUNS, MODELS[name], "final")


def merged_dir(name):
    return BASE_MODEL if name == "base" else os.path.join(RUNS, MODELS[name], "merged")
