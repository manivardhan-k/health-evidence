"""Export the study's MLX query/value LoRA matrices as a Qwen3 GGUF adapter."""

import argparse
import hashlib
import json
from pathlib import Path

import gguf
import numpy as np
from safetensors.numpy import load_file

ROOT = Path("artifacts/qwen3-writer-lora")
OLLAMA_BASE_SHA256 = "3e4cb14174460404e7a233e531675303b2fbf7749c02f91864fe311ab6344e4f"


def digest(path):
    with path.open("rb") as source:
        return hashlib.file_digest(source, "sha256").hexdigest()


def export(root=ROOT, base_dir=ROOT / "base"):
    base = json.loads((base_dir / "config.json").read_text())
    config = json.loads((root / "adapter/adapter_config.json").read_text())
    settings = config["lora_parameters"]
    rank, scale = settings["rank"], settings["scale"]
    if base["model_type"] != "qwen3" or set(settings["keys"]) != {"self_attn.q_proj", "self_attn.v_proj"}:
        raise ValueError("This exporter requires Qwen3 query and value projections.")
    weights = root / "adapter/adapters.safetensors"
    receipt = json.loads((root / "training.json").read_text())
    with weights.open("rb") as f:
        if hashlib.file_digest(f, "sha256").hexdigest() != receipt["adapter_sha256"]:
            raise ValueError("Adapter does not match the completed training run.")
    tensors = load_file(weights)
    target = root / "writer-lora.gguf"
    writer = gguf.GGUFWriter(target, "qwen3")
    writer.add_type(gguf.GGUFType.ADAPTER)
    writer.add_string(gguf.Keys.Adapter.TYPE, "lora")
    writer.add_float32(gguf.Keys.Adapter.LORA_ALPHA, rank * scale)
    names = gguf.get_tensor_name_map(gguf.MODEL_ARCH.QWEN3, base["num_hidden_layers"])
    expected = {}
    for layer in range(base["num_hidden_layers"] - config["num_layers"], base["num_hidden_layers"]):
        for proj in settings["keys"]:
            stem = f"model.layers.{layer}.{proj}"
            mapped = names.get_name(stem)
            for suffix in ("lora_a", "lora_b"):
                key = f"{stem}.{suffix}"
                value = tensors[key]
                if value.shape[1 if suffix == "lora_a" else 0] != rank:
                    raise ValueError(f"Invalid rank for {key}")
                out_name = f"{mapped}.weight.{suffix}"
                # MLX applies x @ A @ B. GGUF linear weights have output channels first.
                expected[out_name] = np.ascontiguousarray(value.T, dtype=np.float32)
                writer.add_tensor(out_name, expected[out_name])
    if len(tensors) != len(expected):
        raise ValueError("Unexpected MLX adapter tensors")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    loaded = gguf.GGUFReader(target)
    if len(loaded.tensors) != len(expected) or any(
            not np.array_equal(t.data, expected[t.name]) for t in loaded.tensors):
        raise ValueError("GGUF round-trip failed")
    print(f"Verified {len(expected)} adapter tensors in {target}", flush=True)


def merge_base(base_path, root=ROOT):
    """Apply the trained update to the app's exact GGUF for Ollama versions without adapter support."""
    if digest(base_path) != OLLAMA_BASE_SHA256:
        raise ValueError("This experiment requires the recorded Ollama Qwen3-4B base.")
    base = gguf.GGUFReader(base_path)
    adapter = gguf.GGUFReader(root / "writer-lora.gguf")
    delta = {t.name: t.data for t in adapter.tensors}
    alpha = adapter.get_field(gguf.Keys.Adapter.LORA_ALPHA).contents()
    final = root / "writer-merged.gguf"
    partial = final.with_suffix(".partial")
    writer = gguf.GGUFWriter(partial, "qwen3", endianess=base.endianess)
    for field in base.fields.values():
        if field.name == gguf.Keys.General.ARCHITECTURE or field.name.startswith("GGUF."):
            continue
        dtype = field.types[0]
        subtype = field.types[-1] if dtype == gguf.GGUFValueType.ARRAY else None
        writer.add_key_value(field.name, field.contents(), dtype, sub_type=subtype)
    alignment = base.get_field(gguf.Keys.General.ALIGNMENT)
    if alignment:
        writer.data_alignment = alignment.contents()

    updated = {}
    for tensor in base.tensors:
        name = tensor.name
        data = tensor.data
        qtype = tensor.tensor_type
        if name + ".lora_a" in delta:
            a, b = delta[name + ".lora_a"], delta[name + ".lora_b"]
            weights = gguf.quants.dequantize(data, qtype)
            change = (alpha / a.shape[0]) * (b @ a)
            if change.shape != weights.shape or not np.isfinite(change).all() or not change.any():
                raise ValueError(f"Invalid learned weight change in {name}")
            data = (weights + change).astype(np.float16)
            updated[name] = data
            qtype = gguf.GGMLQuantizationType.F16
        writer.add_tensor(name, data, raw_dtype=qtype)
    if len(updated) * 2 != len(delta):
        raise ValueError("Some adapter projections did not match the base.")
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()

    merged = gguf.GGUFReader(partial)
    for original, written in zip(base.tensors, merged.tensors, strict=True):
        expected = updated.get(original.name, original.data)
        if original.name != written.name or not np.array_equal(written.data, expected):
            raise ValueError(f"Weight verification failed for {original.name}")
    partial.replace(final)
    receipt = {"base_sha256": OLLAMA_BASE_SHA256, "adapter_sha256": digest(root / "writer-lora.gguf"),
               "merged_sha256": digest(final), "changed_projections": sorted(updated),
               "unchanged_tensors": len(base.tensors) - len(updated)}
    (root / "merge.json").write_text(json.dumps(receipt, indent=2) + "\n")
    print(f"Verified {len(updated)} updated weights and {receipt['unchanged_tensors']} original tensors.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--merge-base", type=Path, help="Optional path to the original Ollama model blob.")
    parser.add_argument("--study-dir", default=ROOT, type=Path)
    args = parser.parse_args()
    export(args.study_dir)
    if args.merge_base:
        merge_base(args.merge_base, args.study_dir)
