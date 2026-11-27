"""Load and save Hugging Face checkpoints without holding the model in memory twice.

``Model.from_pretrained(path).to(device)`` keeps the mmapped checkpoint alive while the
device copy is built, so peak memory is about twice the checkpoint. On a unified-memory
device such as Jetson Thor (122 GiB shared by CPU and GPU) that kills a 67 GiB bf16
Qwen3.6-35B-A3B load. ``load_pretrained_streaming`` builds the model on the meta device and
reads the weights straight onto ``device`` one safetensors shard at a time, so the peak is one
copy plus one shard. The returned model matches ``from_pretrained``: eval mode, gradients left
enabled, and the checkpoint's generation config attached. ``save_pretrained_streaming`` is the
matching writer.
"""
from __future__ import annotations

import glob
import json
import os
import re
from pathlib import Path

import torch

SHARD_BYTES = 4 * 2**30


def load_pretrained_streaming(model_dir, device="cuda:0", dtype=torch.bfloat16):
    from transformers import AutoConfig, AutoModelForImageTextToText, GenerationConfig

    model_cls = AutoModelForImageTextToText
    device = str(torch.device(device))
    model_dir = str(model_dir)
    config = AutoConfig.from_pretrained(model_dir)
    shards = sorted(glob.glob(os.path.join(model_dir, "*.safetensors")))
    if getattr(config, "quantization_config", None) is not None or not shards:
        raise ValueError(f"{model_dir}: expected an unquantized safetensors checkpoint")

    from accelerate import init_empty_weights
    from safetensors import safe_open

    with init_empty_weights(include_buffers=False):
        model = model_cls.from_config(config, dtype=dtype)
    expected = set(model.state_dict())
    ignored = [re.compile(p) for p in (getattr(model, "_keys_to_ignore_on_load_unexpected", None) or [])]
    unexpected = []
    for path in shards:
        shard = {}
        with safe_open(path, framework="pt", device=device) as f:
            for key in f.keys():
                if key in expected:
                    t = f.get_tensor(key)
                    shard[key] = t.to(dtype) if t.is_floating_point() else t
                elif not key.startswith("mtp.") and not any(p.search(key) for p in ignored):
                    unexpected.append(key)
        model.load_state_dict(shard, strict=False, assign=True)
        del shard
    if unexpected:
        raise RuntimeError(f"{model_dir}: {len(unexpected)} checkpoint tensors have no slot in "
                           f"{model_cls.__name__}, e.g. {unexpected[:3]}")

    model.tie_weights()
    missing = [n for n, p in model.named_parameters() if p.device.type == "meta"]
    if missing:
        raise RuntimeError(f"{model_dir}: {len(missing)} weights missing from the checkpoint, "
                           f"e.g. {missing[:3]}")

    model.to(device)
    # from_pretrained records the key conversions it applied; none were needed here. Without the
    # record, save_pretrained reverses every registered Qwen3.5-MoE conversion and splits each fused
    # expert tensor per expert, which stalls for hours on this model.
    model._weight_conversions = []
    if os.path.exists(os.path.join(model_dir, "generation_config.json")):
        model.generation_config = GenerationConfig.from_pretrained(model_dir)
    return model.eval()


@torch.no_grad()
def save_pretrained_streaming(model, save_directory) -> None:
    """Write the checkpoint shard by shard straight from the resident tensors.

    transformers' save_pretrained materializes a host copy of the whole state dict, which on a
    unified-memory device (model already resident, 67 GB) exceeds RAM and is OOM-killed.  This keeps the
    peak at one shard.  Keys and dtypes are the model's own state_dict, so the layout matches the
    fused-expert checkpoints this pipeline reads and vLLM loads.
    """
    from safetensors.torch import save_file

    out = Path(save_directory)
    out.mkdir(parents=True, exist_ok=True)
    model.config.save_pretrained(out)
    if getattr(model, "generation_config", None) is not None:
        model.generation_config.save_pretrained(out)
    state = model.state_dict()
    seen_storage: dict[tuple[int, int], str] = {}
    names = []
    for name, tensor in state.items():
        key = (tensor.untyped_storage().data_ptr(), int(tensor.storage_offset()))
        if key in seen_storage:
            continue  # tied weight; HF also stores it once
        seen_storage[key] = name
        names.append(name)
    shards: list[list[str]] = [[]]
    size = 0
    for name in names:
        nbytes = state[name].numel() * state[name].element_size()
        if shards[-1] and size + nbytes > SHARD_BYTES:
            shards.append([])
            size = 0
        shards[-1].append(name)
        size += nbytes
    weight_map = {}
    total = 0
    for index, shard in enumerate(shards, 1):
        filename = f"model-{index:05d}-of-{len(shards):05d}.safetensors"
        tensors = {name: state[name].detach().to("cpu", copy=True).contiguous() for name in shard}
        total += sum(v.numel() * v.element_size() for v in tensors.values())
        temporary = out / (filename + ".tmp")
        save_file(tensors, str(temporary), metadata={"format": "pt"})
        os.replace(temporary, out / filename)
        weight_map.update({name: filename for name in shard})
        del tensors
        print(f"[save] shard {index}/{len(shards)} written", flush=True)
    (out / "model.safetensors.index.json").write_text(
        json.dumps({"metadata": {"total_size": total}, "weight_map": weight_map}, indent=2) + "\n"
    )
