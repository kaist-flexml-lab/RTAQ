#!/usr/bin/env python3
"""Stage I bank files: one decoder layer's 256 routed experts at one level K per safetensors file.

``<bank>/layer_LL/level_KK.safetensors`` holds, for ``gate_up`` (the fused gate+up matrix) and ``down``:

  {p}_codes_u4                 4-bit packed codes (two per byte, low nibble first; K <= 15)
  {p}_mu, {p}_alpha            bf16 row offset and scale
  {p}_codebook, {p}_codebook_priors, {p}_rotation_left, {p}_rotation_right
                               K >= 4 only: the fp16 codebook, its cluster priors and the (identity) rotation pair

and K = 3 files decode as ``mu + alpha * (code - 1)``. The header metadata records the packed format tag, the level
and the variant. ``bank_sources.json`` (written by stage1_build_bank.py) maps every (layer, K) to its file.
Decoding here is the one arithmetic every consumer uses (the base checkpoint, the cost table, candidate installs,
Stage III and the verifiers), so a materialized expert equals the one any other stage sees.
"""

from __future__ import annotations

import json
import os
from collections import defaultdict
from functools import lru_cache
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from stage1_codebook import decode_codebook_experts

NUM_LAYERS = 40
NUM_EXPERTS = 256
PROJECTIONS = ("gate_up", "down")
# On-disk tags, kept verbatim so banks built before the module renames stay readable.
RUN_ID = "qwen_glmstyle_proxy_v1"
PACKED_FORMAT = "qwen_glmstyle_proxy_v1_u4_codes"
TERNARY_VARIANT = "symmetric_twla"
CODEBOOK_VARIANT = "asymmetric_dp_codebook_norot"
BANK_SCHEME = "hybrid_symmetric_ternary_asymmetric_dp_codebook_norot"


def atomic_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def bank_path(bank_dir: Path, layer: int, level: int) -> Path:
    return Path(bank_dir) / f"layer_{layer:02d}" / f"level_{level:02d}.safetensors"


@lru_cache(maxsize=8)
def _sources(bank_dir: str) -> dict:
    path = Path(bank_dir) / "bank_sources.json"
    if not path.exists():
        return {}
    layers = json.loads(path.read_text())["layers"]
    return {(int(layer), int(level)): Path(source) for layer, levels in layers.items() for level, source in levels.items()}


def bank_path_resolved(bank_dir: Path, layer: int, level: int) -> Path:
    """The file bank_sources.json names for (layer, level), else the default layout path."""
    return _sources(str(bank_dir)).get((int(layer), int(level))) or (
        Path(bank_dir) / f"layer_{layer:02d}" / f"level_{level:02d}.safetensors"
    )


def pack_u4(codes: torch.Tensor) -> torch.Tensor:
    if codes.dtype != torch.uint8 or codes.shape[-1] % 2:
        raise ValueError(f"cannot nibble-pack {codes.dtype} codes of shape {tuple(codes.shape)}")
    if int(codes.max()) > 15:
        raise ValueError("codes do not fit in 4 bits")
    return (codes[..., 0::2] | (codes[..., 1::2] << 4)).contiguous()


def unpack_u4(packed: torch.Tensor) -> torch.Tensor:
    return torch.stack((packed & 15, packed >> 4), dim=-1).reshape(
        *packed.shape[:-1], packed.shape[-1] * 2
    )


def save_variant(path: Path, buffers: dict[str, torch.Tensor], level: int, variant: str) -> None:
    tensors = {}
    for key, value in buffers.items():
        if key.endswith("_codes"):
            tensors[f"{key}_u4"] = pack_u4(value)
        else:
            tensors[key] = value.contiguous()
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    save_file(tensors, str(temporary), metadata={
        "format": PACKED_FORMAT, "level": str(level), "variant": variant, "run_id": RUN_ID,
    })
    os.replace(temporary, path)


def _require_packed(path: Path, handle) -> dict:
    metadata = handle.metadata() or {}
    if metadata.get("format") != PACKED_FORMAT:
        raise ValueError(f"{path} is not a {PACKED_FORMAT} bank file")
    return metadata


def describe_variant(path: Path, level: int) -> dict:
    """Read a variant header and confirm both projections store ``level``."""
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        keys = set(handle.keys())
        metadata = _require_packed(path, handle)
        codebook = "gate_up_codebook" in keys
        projection_levels = {}
        for prefix in PROJECTIONS:
            codes_key = f"{prefix}_codes_u4"
            missing = {codes_key, f"{prefix}_mu", f"{prefix}_alpha"} - keys
            if missing:
                raise ValueError(f"{path} lacks {sorted(missing)}")
            experts = int(handle.get_slice(codes_key).get_shape()[0])
            if experts != NUM_EXPERTS:
                raise ValueError(f"{path} holds {experts} experts, expected {NUM_EXPERTS}")
            if codebook:
                projection_levels[prefix] = int(handle.get_slice(f"{prefix}_codebook").get_shape()[1])
            else:
                projection_levels[prefix] = int(metadata["level"])
        if int(metadata["level"]) != level:
            raise ValueError(f"{path} records level {metadata['level']}, expected {level}")
    if any(value != level for value in projection_levels.values()):
        raise ValueError(f"{path} stores levels {projection_levels}, expected {level}")
    return {
        "path": str(path),
        "level": level,
        "packed": True,
        "codebook": codebook,
        "projection_levels": projection_levels,
    }


@torch.no_grad()
def decode_range(path: Path, level: int, start: int, end: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    """Decode experts [start, end) of one variant to bf16 gate_up and down weights on ``device``."""
    center = (level - 1) / 2.0
    decoded = []
    with safe_open(str(path), framework="pt", device="cpu") as handle:
        _require_packed(path, handle)
        codebook = "gate_up_codebook" in handle.keys()
        for prefix in PROJECTIONS:
            codes = unpack_u4(handle.get_slice(f"{prefix}_codes_u4")[start:end].to(device))
            mu = handle.get_slice(f"{prefix}_mu")[start:end].to(device).float()
            alpha = handle.get_slice(f"{prefix}_alpha")[start:end].to(device).float()
            if codebook:
                reconstructed = decode_codebook_experts(
                    codes,
                    handle.get_slice(f"{prefix}_codebook")[start:end].to(device).float(),
                    mu,
                    alpha,
                    handle.get_slice(f"{prefix}_rotation_left")[start:end].to(device).float(),
                    handle.get_slice(f"{prefix}_rotation_right")[start:end].to(device).float(),
                )
            else:
                reconstructed = mu[:, :, None] + alpha[:, :, None] * (codes.float() - center)
            decoded.append(reconstructed.to(torch.bfloat16))
            del codes, mu, alpha, reconstructed
    return decoded[0], decoded[1]


def contiguous_runs(values: list[int]) -> list[tuple[int, int]]:
    if not values:
        return []
    ordered = sorted(set(values))
    runs = []
    start = previous = ordered[0]
    for value in ordered[1:]:
        if value != previous + 1:
            runs.append((start, previous + 1))
            start = value
        previous = value
    runs.append((start, previous + 1))
    return runs


@torch.no_grad()
def install_range(experts, path: Path, level: int, start: int, end: int, device: str) -> None:
    """Decode experts [start, end) of one variant into a live Qwen3.5-MoE experts module, 32 at a time."""
    for chunk_start in range(start, end, 32):
        chunk_end = min(chunk_start + 32, end)
        gate_up, down = decode_range(Path(path), level, chunk_start, chunk_end, device)
        experts.gate_up_proj.data[chunk_start:chunk_end].copy_(gate_up.to(experts.gate_up_proj.dtype))
        experts.down_proj.data[chunk_start:chunk_end].copy_(down.to(experts.down_proj.dtype))
        del gate_up, down


@torch.no_grad()
def install_assignments(
    text_model,
    assignments: dict[tuple[int, int], int],
    bank_dir: Path,
    device: str,
) -> None:
    """Install {(layer, expert): K} from the bank into ``text_model`` (the language model of Qwen3.6)."""
    grouped: dict[tuple[int, int], list[int]] = defaultdict(list)
    for (layer, expert), level in assignments.items():
        grouped[(int(layer), int(level))].append(int(expert))
    for (layer, level), experts_to_set in sorted(grouped.items()):
        path = bank_path_resolved(bank_dir, layer, level)
        if not path.exists():
            raise FileNotFoundError(f"missing bank entry: {path}")
        module = text_model.layers[layer].mlp.experts
        for start, end in contiguous_runs(experts_to_set):
            install_range(module, path, level, start, end, device)
    torch.cuda.empty_cache()
