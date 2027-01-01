"""Run response-only QLoRA on Apple Silicon and save the trained writer adapter."""

import argparse
import hashlib
import shutil
import json
from pathlib import Path
from time import monotonic
from types import SimpleNamespace

import mlx.core as mx
import numpy as np
from mlx_lm import load
from mlx_lm.lora import CONFIG_DEFAULTS, train_model
from mlx_lm.tuner.callbacks import TrainingCallback
from mlx_lm.tuner.trainer import default_loss, evaluate


ROOT = Path("artifacts/qwen3-writer-lora")
BASE = ROOT / "base"
ADAPTER = ROOT / "adapter"
SEED = 3079


def digest(path):
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


class SupervisedRows(list):
    def process(self, row):
        return row


def examples(path, tokenizer):
    rows = SupervisedRows()
    for line in path.read_text().splitlines():
        example = json.loads(line)
        prompt = tokenizer.apply_chat_template(example["messages"], tokenize=True, return_dict=False,
                                               enable_thinking=False, add_generation_prompt=True)
        answer = tokenizer.encode(example["answer"], add_special_tokens=False)
        rows.append((list(prompt) + list(answer) + [tokenizer.eos_token_id], len(prompt)))
    return rows


class TrainingLog(TrainingCallback):
    def __init__(self):
        self.training = []
        self.validation = []

    def on_train_loss_report(self, info):
        self.training.append(info)
        print("Update", info["iteration"], "loss", round(info["train_loss"], 3),
              "peak GB", round(info["peak_memory"], 2), flush=True)

    def on_val_loss_report(self, info):
        self.validation.append(info)
        print("Validation", info["iteration"], round(info["val_loss"], 3), flush=True)


def main(round2=False):
    root = Path("artifacts/qwen3-writer-round2") if round2 else ROOT
    adapter = root / "adapter"
    seed = 42173 if round2 else SEED
    if (adapter / "adapters.safetensors").exists():
        raise FileExistsError("This run already has adapter weights.")
    frozen = json.loads((root / "freeze.json").read_text())
    for split in ("train", "validation"):
        if digest(root / f"{split}.jsonl") != frozen[f"{split}_sha256"]:
            raise ValueError(f"{split} data changed after freezing")
    if digest(BASE / "model.safetensors") != "e240c0bdc0ebb0681bf0da0f98d9719fd6ebe269a3633f81542c13e81345651d":
        raise ValueError("Unexpected Qwen3 checkpoint")
    np.random.seed(seed)
    mx.random.seed(seed)
    mx.set_cache_limit(1024**3)
    model, tokenizer = load(str(BASE))
    train = examples(root / "train.jsonl", tokenizer)
    validation = examples(root / "validation.jsonl", tokenizer)
    longest = max(len(t) for t, _ in [*train, *validation])
    steps = 2 * len(train)
    args = SimpleNamespace(**{**CONFIG_DEFAULTS, "model": str(BASE), "train": True,
        "adapter_path": str(adapter), "seed": seed, "num_layers": 12 if round2 else 8, "batch_size": 1,
        "iters": steps, "learning_rate": 5e-5 if round2 else 8e-5, "max_seq_length": ((longest+31)//32)*32,
        "steps_per_report": 5, "steps_per_eval": len(train), "val_batches": -1, "save_every": len(train),
        "mask_prompt": True, "lora_parameters": {"keys": ["self_attn.q_proj","self_attn.v_proj"],
                                                  "rank": 8, "scale": 8.0, "dropout": 0.05 if round2 else 0.0}})
    log = TrainingLog()
    print("Cases", len(train), len(validation), "maximum length", longest, "iterations", steps, flush=True)
    started = monotonic()
    train_model(args, model, train, validation, training_callback=log)
    # The library's in-loop validation runs before the update at the displayed step.
    model.eval()
    final = evaluate(model, validation, batch_size=1, num_batches=-1, max_seq_length=args.max_seq_length,
                     loss=default_loss)
    losses = {str(steps): float(final)}
    selected = steps
    if round2:
        first = adapter / f"{len(train):07d}_adapters.safetensors"
        model.load_weights(str(first), strict=False)
        model.eval()
        first_loss = evaluate(model, validation, batch_size=1, num_batches=-1,
                              max_seq_length=args.max_seq_length, loss=default_loss)
        losses[str(len(train))] = float(first_loss)
        if first_loss <= final + 0.001:
            selected = len(train)
            shutil.copyfile(first, adapter / 'adapters.safetensors')
    weights = mx.load(str(adapter / "adapters.safetensors"))
    b_weights = [w for name,w in weights.items() if name.endswith(".lora_b")]
    if not b_weights or any(not bool(mx.all(mx.isfinite(w))) for w in weights.values()) or not all(
            bool(mx.any(w != 0)) for w in b_weights):
        raise ValueError("Adapter has nonfinite values or projections with no update")
    record = {"base_revision": "4dcb3d101c2a062e5c1d4bb173588c54ea6c4d25", "freeze_sha256": digest(root/"freeze.json"),
              "adapter_sha256": digest(adapter/"adapters.safetensors"), "trained_parameters": sum(w.size for w in weights.values()),
              "seconds": round(monotonic()-started, 2), "train_cases": len(train), "validation_cases": len(validation),
              "training": log.training, "validation": log.validation, "final_validation_loss": final,
              "training_tokens_per_epoch": sum(len(t)-offset for t,offset in train),
              "longest_sequence": longest, "iterations": steps, "checkpoint_selection": "validation loss with 0.001 preference for earlier checkpoint" if round2 else "fixed final iteration",
              "selected_iteration": selected, "checkpoint_losses": losses, "selected_validation_loss": losses[str(selected)]}
    (root / "training.json").write_text(json.dumps(record, indent=2)+"\n")
    print("Final validation", final, "adapter", record["adapter_sha256"], flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--round2", action="store_true")
    main(parser.parse_args().round2)
