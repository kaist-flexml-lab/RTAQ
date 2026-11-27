#!/usr/bin/env python3
"""Stage I: build the routed-expert codebook bank for every level K, plus activation-weighted proxy costs.

The BF16 master is replayed layer by layer over the packed calibration rows. For each decoder layer, the second
moments of every routed expert's BF16 inputs are collected (gate_up: the routed hidden states; down: act(gate) * up),
and each expert matrix is quantized from its untouched BF16 weight at every K:

  K = 3   the symmetric ternary path (stage1_ternary.py)
  K >= 4  the row-affine DP codebook (stage1_codebook.py); the histogram and the DP (run once at the largest K,
          backtracked for every K) are shared across levels

Variants are stored with 4-bit packed codes (stage1_bank_io.py). Every routed expert then gets one proxy cost per
level,

    C[e,K] = sum_{p in gate_up, down} tr((W_p - Q_K(W_p)) S_p (W_p - Q_K(W_p))^T) / T

where S_p is the second moment of the expert's routed BF16 inputs, T is the number of calibration tokens and Q_K
is the stored variant decoded exactly as the materializer installs it. gate_up is the fused gate+up matrix, so its
cost already covers both halves. Resumable per layer and level.
"""

from __future__ import annotations

import argparse
import gc
import json
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from stage1_bank_io import (
    BANK_SCHEME,
    CODEBOOK_VARIANT,
    NUM_EXPERTS,
    NUM_LAYERS,
    RUN_ID,
    TERNARY_VARIANT,
    atomic_json,
    bank_path,
    decode_range,
    describe_variant,
    save_variant,
)
from stage1_codebook import fit_codebook_levels, kronecker_factorize
from stage1_ternary import fit_ternary
from util_model_io import load_pretrained_streaming

COST_DEFINITION = (
    "C[e,K] = sum over gate_up_proj and down_proj of tr((W - Q_K) S (W - Q_K)^T) / T, "
    "S = sum of outer products of the routed BF16 inputs of that projection over the calibration "
    "tokens (collect_layer_moments), T = calibration tokens, Q_K = stored bank variant decoded to bf16"
)


def cost_path(bank_dir: Path, layer: int) -> Path:
    return bank_dir / "proxy_costs_by_layer" / f"layer_{layer:02d}.json"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument("--bank-dir", type=Path, required=True)
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--calibset", type=Path, required=True, help="packed jsonl with input_ids per row")
    parser.add_argument("--levels", default="3,4,5,6,7,8,9")
    parser.add_argument("--nsamples", type=int, default=115)
    parser.add_argument("--seqlen", type=int, default=2048)
    parser.add_argument("--seed", type=int, default=260910)
    parser.add_argument("--histogram-bins", type=int, default=2048)
    parser.add_argument("--histogram-clip-quantile", type=float, default=1e-4)
    parser.add_argument("--assignment-iters", type=int, default=5)
    parser.add_argument("--euclidean-iters", type=int, default=15, help="K = 3 warm-start iterations")
    parser.add_argument("--reg-lambda", type=float, default=1e-4)
    parser.add_argument("--degenerate-tau", type=float, default=1e-8)
    parser.add_argument("--cost-chunk", type=int, default=16)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--num-threads", type=int, default=20)
    args = parser.parse_args()
    args.levels = tuple(sorted({int(item) for item in args.levels.split(",") if item.strip()}))
    if not args.levels or args.levels[0] < 3 or args.levels[-1] > 15:
        raise ValueError("levels must lie within 3..15")
    return args


# ------------------------------------------------------------------------------------- calibration replay

def load_calibration_blocks(path: str, nsamples, seed: int, seqlen: int):
    """Items of the packed calibration jsonl split into non-overlapping ``seqlen`` blocks (shorter items are
    skipped), shuffled with ``random.seed(seed)`` and truncated to ``nsamples``."""
    trainloader = []
    n_skipped = 0
    with open(path) as f:
        for line in f:
            item = json.loads(line)
            ids = torch.tensor(item["input_ids"], dtype=torch.long).unsqueeze(0)
            length = ids.shape[1]
            if length < seqlen:
                n_skipped += 1
                continue
            n_chunks = length // seqlen
            for c in range(n_chunks):
                inp = ids[:, c * seqlen : (c + 1) * seqlen]
                trainloader.append((inp, None))
    if n_skipped:
        print(f"[calibration] skipped {n_skipped} item(s) shorter than seqlen={seqlen}", flush=True)

    random.seed(seed)
    random.shuffle(trainloader)
    if nsamples is not None and 0 < nsamples < len(trainloader):
        trainloader = trainloader[:nsamples]
    return trainloader


class MomentCollectingExperts:
    """Bound-method replacement for ``Qwen3_5MoeExperts.forward``, installed per layer during calibration.

    The forward is a copy of the module's own per-expert loop (byte-identical output) that also accumulates, per
    hit expert, the second moments of its two matrices' inputs: ``accum[expert] = [S_gate_up (hidden x hidden),
    S_down (inter x inter), routed token count]``, fp32 on the activations' device.
    """

    def __init__(self, real_module, accum: dict):
        self.real = real_module
        self.accum = accum

    @torch.no_grad()
    def __call__(self, hidden_states, top_k_index, top_k_weights):
        m = self.real
        final_hidden_states = torch.zeros_like(hidden_states)
        expert_mask = F.one_hot(top_k_index, num_classes=m.num_experts)
        expert_mask = expert_mask.permute(2, 1, 0)
        expert_hit = torch.greater(expert_mask.sum(dim=(-1, -2)), 0).nonzero()

        for expert_idx_t in expert_hit:
            expert_idx = int(expert_idx_t[0])
            if expert_idx == m.num_experts:
                continue
            top_k_pos, token_idx = torch.where(expert_mask[expert_idx])
            current_state = hidden_states[token_idx]  # X: input to gate_up_proj
            gate, up = F.linear(current_state, m.gate_up_proj[expert_idx]).chunk(2, dim=-1)
            current_hidden_states = m.act_fn(gate) * up  # Y: input to down_proj
            out = F.linear(current_hidden_states, m.down_proj[expert_idx])
            out = out * top_k_weights[token_idx, top_k_pos, None]
            final_hidden_states.index_add_(0, token_idx, out.to(final_hidden_states.dtype))

            Xf = current_state.reshape(-1, current_state.shape[-1]).float()
            Yf = current_hidden_states.reshape(-1, current_hidden_states.shape[-1]).float()
            if expert_idx not in self.accum:
                # Accumulators live on the activations' device: a per-hit .cpu() copy would synchronize every
                # expert of every sample and leave the GPU idle.
                self.accum[expert_idx] = [
                    torch.zeros(Xf.shape[1], Xf.shape[1], dtype=torch.float32, device=Xf.device),
                    torch.zeros(Yf.shape[1], Yf.shape[1], dtype=torch.float32, device=Yf.device),
                    0,
                ]
            entry = self.accum[expert_idx]
            entry[0] += Xf.t() @ Xf
            entry[1] += Yf.t() @ Yf
            entry[2] += int(Xf.shape[0])

        return final_hidden_states


def model_forward_kwargs(text_model, sample_inputs_embeds: torch.Tensor, device: str) -> dict:
    from transformers.masking_utils import create_causal_mask

    config = text_model.config
    seqlen = sample_inputs_embeds.shape[1]
    position_ids = torch.arange(seqlen, device=device).view(1, 1, -1).expand(4, 1, -1)
    text_position_ids = position_ids[0]
    mrope_position_ids = position_ids[1:]
    causal_mask = create_causal_mask(
        config=config,
        inputs_embeds=sample_inputs_embeds,
        attention_mask=None,
        past_key_values=None,
        position_ids=text_position_ids,
    )
    return {
        "causal_mask": causal_mask,
        "linear_attn_mask": None,
        "text_position_ids": text_position_ids,
        "position_embeddings": text_model.rotary_emb(sample_inputs_embeds, mrope_position_ids),
    }


@torch.no_grad()
def run_layer(layer, hidden_states, common_kwargs, device: str) -> list[torch.Tensor]:
    mask_key = "linear_attn_mask" if (getattr(layer, "block_type", None) or layer.layer_type) == "linear_attention" else "causal_mask"
    outputs = []
    for hidden in hidden_states:
        output = layer(
            hidden.to(device),
            position_embeddings=common_kwargs["position_embeddings"],
            attention_mask=common_kwargs[mask_key],
            position_ids=common_kwargs["text_position_ids"],
            past_key_values=None,
            use_cache=False,
        )
        outputs.append(output.cpu())
    return outputs


@torch.no_grad()
def collect_layer_moments(layer, hidden_states, common_kwargs, device: str) -> dict:
    experts = layer.mlp.experts
    accum: dict = {}
    calibrating = MomentCollectingExperts(experts, accum)
    original_forward = experts.forward
    experts.forward = calibrating
    try:
        run_layer(layer, hidden_states, common_kwargs, device)
    finally:
        experts.forward = original_forward
    return accum


# ------------------------------------------------------------------------------------------ variants

def allocate_codebook_buffers(experts, level: int) -> dict[str, torch.Tensor]:
    gate_up = experts.gate_up_proj
    down = experts.down_proj
    gu_n1, gu_n2 = kronecker_factorize(int(gate_up.shape[-1]))
    dn_n1, dn_n2 = kronecker_factorize(int(down.shape[-1]))
    count = int(experts.num_experts)
    return {
        "gate_up_codes": torch.empty(tuple(gate_up.shape), dtype=torch.uint8),
        "gate_up_codebook": torch.empty((count, level), dtype=torch.float16),
        "gate_up_codebook_priors": torch.empty((count, level), dtype=torch.float16),
        "gate_up_mu": torch.empty((count, gate_up.shape[1]), dtype=torch.bfloat16),
        "gate_up_alpha": torch.empty((count, gate_up.shape[1]), dtype=torch.bfloat16),
        "gate_up_rotation_left": torch.empty((count, gu_n1, gu_n1), dtype=torch.float16),
        "gate_up_rotation_right": torch.empty((count, gu_n2, gu_n2), dtype=torch.float16),
        "down_codes": torch.empty(tuple(down.shape), dtype=torch.uint8),
        "down_codebook": torch.empty((count, level), dtype=torch.float16),
        "down_codebook_priors": torch.empty((count, level), dtype=torch.float16),
        "down_mu": torch.empty((count, down.shape[1]), dtype=torch.bfloat16),
        "down_alpha": torch.empty((count, down.shape[1]), dtype=torch.bfloat16),
        "down_rotation_left": torch.empty((count, dn_n1, dn_n1), dtype=torch.float16),
        "down_rotation_right": torch.empty((count, dn_n2, dn_n2), dtype=torch.float16),
    }


def store_codebook_fit(buffers: dict[str, torch.Tensor], prefix: str, expert: int, fit) -> None:
    buffers[f"{prefix}_codes"][expert].copy_(fit.codes.cpu())
    buffers[f"{prefix}_codebook"][expert].copy_(fit.codebook.to(torch.float16).cpu())
    buffers[f"{prefix}_codebook_priors"][expert].copy_(fit.codebook_priors.to(torch.float16).cpu())
    buffers[f"{prefix}_mu"][expert].copy_(fit.mu.to(torch.bfloat16).cpu())
    buffers[f"{prefix}_alpha"][expert].copy_(fit.alpha.to(torch.bfloat16).cpu())
    buffers[f"{prefix}_rotation_left"][expert].copy_(fit.rotation_left.to(torch.float16).cpu())
    buffers[f"{prefix}_rotation_right"][expert].copy_(fit.rotation_right.to(torch.float16).cpu())


def allocate_ternary_buffers(experts) -> dict[str, torch.Tensor]:
    gu = experts.gate_up_proj
    dn = experts.down_proj
    return {
        "gate_up_codes": torch.empty(tuple(gu.shape), dtype=torch.uint8),
        "gate_up_mu": torch.empty((gu.shape[0], gu.shape[1]), dtype=torch.bfloat16),
        "gate_up_alpha": torch.empty((gu.shape[0], gu.shape[1]), dtype=torch.bfloat16),
        "down_codes": torch.empty(tuple(dn.shape), dtype=torch.uint8),
        "down_mu": torch.empty((dn.shape[0], dn.shape[1]), dtype=torch.bfloat16),
        "down_alpha": torch.empty((dn.shape[0], dn.shape[1]), dtype=torch.bfloat16),
    }


@torch.no_grad()
def build_codebook_variants(paths: dict, experts, moments: dict, levels, args) -> dict:
    """Build every pending K >= 4 level of one layer in a single expert pass."""
    started = time.time()
    count = int(experts.num_experts)
    levels = sorted(int(level) for level in levels)
    buffers = {level: allocate_codebook_buffers(experts, level) for level in levels}
    for expert in range(count):
        entry = moments.get(expert)
        for index, prefix, weights in ((0, "gate_up", experts.gate_up_proj), (1, "down", experts.down_proj)):
            fits = fit_codebook_levels(
                weights.data[expert], None if entry is None else entry[index], levels, device=args.device,
                histogram_bins=args.histogram_bins, histogram_clip_quantile=args.histogram_clip_quantile,
                assignment_iters=args.assignment_iters, reg_lambda=args.reg_lambda,
                degenerate_tau=args.degenerate_tau,
            )
            for level, fit in fits.items():
                store_codebook_fit(buffers[level], prefix, expert, fit)
            del fits
        if (expert + 1) % 64 == 0:
            print(f"[bank] codebook levels={levels} experts={expert + 1}/{count} seconds={time.time() - started:.1f}", flush=True)
    stats = {}
    for level in levels:
        save_variant(paths[level], buffers[level], level, CODEBOOK_VARIANT)
        stats[str(level)] = {
            "level": level,
            "variant": CODEBOOK_VARIANT,
            "path": str(paths[level]),
            "bytes": paths[level].stat().st_size,
            "zero_hit_experts": count - len(moments),
            "seconds": (time.time() - started) / len(levels),
        }
    del buffers
    gc.collect()
    torch.cuda.empty_cache()
    return stats


@torch.no_grad()
def build_ternary_variant(path: Path, experts, moments: dict, args) -> dict:
    """Build the K = 3 level of one layer."""
    started = time.time()
    count = int(experts.num_experts)
    buffers = allocate_ternary_buffers(experts)
    for expert in range(count):
        entry = moments.get(expert)
        for index, prefix, weights in ((0, "gate_up", experts.gate_up_proj), (1, "down", experts.down_proj)):
            weight = weights.data[expert].float()
            moment = (
                torch.zeros((weight.shape[1], weight.shape[1]), dtype=torch.float32, device=weight.device)
                if entry is None else entry[index]
            )
            codes, mu, alpha = fit_ternary(weight, moment, args.euclidean_iters)
            buffers[f"{prefix}_codes"][expert].copy_(codes.cpu())
            buffers[f"{prefix}_mu"][expert].copy_(mu.to(torch.bfloat16).cpu())
            buffers[f"{prefix}_alpha"][expert].copy_(alpha.to(torch.bfloat16).cpu())
            del weight, moment, codes, mu, alpha
    save_variant(path, buffers, 3, TERNARY_VARIANT)
    del buffers
    gc.collect()
    torch.cuda.empty_cache()
    return {
        "level": 3,
        "variant": TERNARY_VARIANT,
        "path": str(path),
        "bytes": path.stat().st_size,
        "zero_hit_experts": count - len(moments),
        "seconds": time.time() - started,
    }


# --------------------------------------------------------------------------------------- proxy costs

@torch.no_grad()
def layer_costs(experts, moments: dict, sources: dict[int, Path], levels, tokens: int, args) -> dict:
    count = int(experts.num_experts)
    projection = {str(expert): {} for expert in range(count)}
    clamped = 0
    for level in levels:
        for start in range(0, count, args.cost_chunk):
            end = min(start + args.cost_chunk, count)
            decoded = decode_range(sources[level], level, start, end, args.device)
            parts = {expert: {} for expert in range(start, end)}
            for index, prefix, weights in ((0, "gate_up", experts.gate_up_proj), (1, "down", experts.down_proj)):
                error = weights.data[start:end].float() - decoded[index].float()
                width = error.shape[-1]
                metric = torch.stack([
                    moments[expert][index].float() if expert in moments
                    else torch.zeros((width, width), dtype=torch.float32, device=error.device)
                    for expert in range(start, end)
                ])
                values = (torch.bmm(error, metric) * error).sum(dim=(1, 2)).double().cpu().tolist()
                for expert, value in zip(range(start, end), values):
                    if value < 0:
                        clamped += 1
                        value = 0.0
                    parts[expert][prefix] = value / tokens
                del error, metric
            for expert, value in parts.items():
                projection[str(expert)][str(level)] = value
            del decoded
    costs = {
        expert: {level: value["gate_up"] + value["down"] for level, value in by_level.items()}
        for expert, by_level in projection.items()
    }
    hits = {str(expert): int(moments[expert][2]) if expert in moments else 0 for expert in range(count)}
    return {"costs": costs, "projection_costs": projection, "hits": hits, "negative_values_clamped": clamped}


def cost_file_complete(path: Path, levels, sources: dict[int, Path]) -> bool:
    try:
        payload = json.loads(path.read_text())
    except (OSError, ValueError):
        return False
    return (
        payload.get("levels") == list(levels)
        and payload.get("sources") == {str(level): str(sources[level]) for level in levels}
        and len(payload.get("costs", {})) == NUM_EXPERTS
    )


def assemble(args, sources: dict, tokens: int) -> None:
    costs = {}
    for layer in range(NUM_LAYERS):
        payload = json.loads(cost_path(args.bank_dir, layer).read_text())
        if payload["levels"] != list(args.levels) or len(payload["costs"]) != NUM_EXPERTS:
            raise RuntimeError(f"layer {layer} proxy costs are incomplete")
        for expert in range(NUM_EXPERTS):
            costs[f"{layer}:{expert}"] = payload["costs"][str(expert)]
    for (layer, level), path in sources.items():
        info = describe_variant(path, level)
        if info["codebook"] != (level >= 4):
            raise RuntimeError(f"{path} has the wrong quantizer for layer {layer} level {level}")
    metadata = {
        "model": str(args.model_dir.resolve()),
        "num_hidden_layers": NUM_LAYERS,
        "first_sparse_layer": 0,
        "num_experts": NUM_EXPERTS,
        "levels": list(args.levels),
        "nsamples": args.nsamples,
        "seqlen": args.seqlen,
        "symmetric": False,
        "routed_experts_only": True,
        "three_projections_tied": True,
        "scheme": BANK_SCHEME,
        "rotation": "none (identity; Stage I code assignment + Stage II relocation only)",
        "run_id": RUN_ID,
        "calibset": str(args.calibset.resolve()),
        "calibration_tokens": tokens,
        "cost_definition": COST_DEFINITION,
        "gate_up_fused": True,
        "bank_dir": str(args.bank_dir.resolve()),
        "bank_sources": "bank_sources.json",
        "created_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_json(args.bank_dir / "proxy_costs.json", {"metadata": metadata, "costs": costs})
    atomic_json(args.bank_dir / "bank_sources.json", {
        "scheme": metadata["scheme"],
        "layers": {
            str(layer): {str(level): str(sources[(layer, level)]) for level in args.levels}
            for layer in range(NUM_LAYERS)
        },
    })


def main() -> None:
    args = parse_args()
    torch.set_num_threads(args.num_threads)
    sources, origin = {}, {}
    for layer in range(NUM_LAYERS):
        for level in args.levels:
            sources[(layer, level)] = bank_path(args.bank_dir, layer, level)
            origin[(layer, level)] = "written" if sources[(layer, level)].exists() else "build"
    for (layer, level), kind in sorted(origin.items()):
        if kind != "build":
            info = describe_variant(sources[(layer, level)], level)
            if info["codebook"] != (level >= 4):
                raise RuntimeError(f"{sources[(layer, level)]} has the wrong quantizer for this scheme")
    print(f"[plan] bank={args.bank_dir}", flush=True)
    for level in args.levels:
        kinds = [origin[(layer, level)] for layer in range(NUM_LAYERS)]
        print(f"[plan] level={level} written={kinds.count('written')} to_build={kinds.count('build')}", flush=True)

    config = {
        "run_id": RUN_ID,
        "scheme": BANK_SCHEME,
        "model_dir": str(args.model_dir.resolve()),
        "calibset": str(args.calibset.resolve()),
        "levels": list(args.levels),
        "nsamples": args.nsamples,
        "seqlen": args.seqlen,
        "seed": args.seed,
        "histogram_bins": args.histogram_bins,
        "histogram_clip_quantile": args.histogram_clip_quantile,
        "assignment_iters": args.assignment_iters,
        "euclidean_iters": args.euclidean_iters,
        "reg_lambda": args.reg_lambda,
        "degenerate_tau": args.degenerate_tau,
        "cost_definition": COST_DEFINITION,
        "code_storage": "4-bit packed",
    }
    args.bank_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = args.bank_dir / "bank_manifest.json"
    manifest = {"status": "building", "run_config": config, "layers": {}}
    if manifest_path.exists():
        previous = json.loads(manifest_path.read_text())
        if previous.get("run_config") != config:
            raise ValueError(f"incompatible existing manifest: {manifest_path}")
        manifest = previous
        manifest["status"] = "building"
    atomic_json(manifest_path, manifest)

    print(f"[load] master={args.model_dir} device={args.device}", flush=True)
    model = load_pretrained_streaming(args.model_dir, args.device, dtype=torch.bfloat16)
    model.eval()
    text_model = model.model.language_model
    text_model.config.use_cache = False
    if len(text_model.layers) != NUM_LAYERS:
        raise RuntimeError(f"expected {NUM_LAYERS} decoder layers, found {len(text_model.layers)}")
    trainloader = load_calibration_blocks(str(args.calibset), args.nsamples, args.seed, args.seqlen)
    if len(trainloader) != args.nsamples:
        raise RuntimeError(f"expected {args.nsamples} blocks, got {len(trainloader)}")
    hidden_states = [text_model.embed_tokens(input_ids.to(args.device)).cpu() for input_ids, _ in trainloader]
    tokens = sum(int(hidden.shape[0] * hidden.shape[1]) for hidden in hidden_states)
    common_kwargs = model_forward_kwargs(text_model, hidden_states[0].to(args.device), args.device)

    started = time.time()
    for layer_idx, layer in enumerate(text_model.layers):
        experts = layer.mlp.experts
        if int(experts.num_experts) != NUM_EXPERTS:
            raise RuntimeError(f"layer {layer_idx} has {experts.num_experts} routed experts")
        layer_sources = {level: sources[(layer_idx, level)] for level in args.levels}
        pending = [level for level in args.levels if not layer_sources[level].exists()]
        if not pending and cost_file_complete(cost_path(args.bank_dir, layer_idx), args.levels, layer_sources):
            hidden_states = run_layer(layer, hidden_states, common_kwargs, args.device)
            print(f"[bank] layer={layer_idx}/39 resumed", flush=True)
            continue

        layer_started = time.time()
        print(f"[bank] layer={layer_idx}/39 collecting BF16 routed moments", flush=True)
        moments = collect_layer_moments(layer, hidden_states, common_kwargs, args.device)
        built = {}
        codebook_levels = [level for level in pending if level >= 4]
        if codebook_levels:
            built.update(build_codebook_variants({level: layer_sources[level] for level in codebook_levels}, experts,
                                                 moments, codebook_levels, args))
            print(f"[bank] layer={layer_idx}/39 levels={codebook_levels} built "
                  f"seconds={sum(built[str(level)]['seconds'] for level in codebook_levels):.1f}", flush=True)
        if 3 in pending:
            built["3"] = build_ternary_variant(layer_sources[3], experts, moments, args)
            print(f"[bank] layer={layer_idx}/39 level=3 built seconds={built['3']['seconds']:.1f}", flush=True)
        cost_started = time.time()
        payload = layer_costs(experts, moments, layer_sources, args.levels, tokens, args)
        atomic_json(cost_path(args.bank_dir, layer_idx), {
            "layer": layer_idx,
            "levels": list(args.levels),
            "calibration_tokens": tokens,
            "sources": {str(level): str(layer_sources[level]) for level in args.levels},
            **payload,
            "cost_seconds": time.time() - cost_started,
        })
        hidden_states = run_layer(layer, hidden_states, common_kwargs, args.device)
        del moments
        torch.cuda.empty_cache()
        manifest["layers"][str(layer_idx)] = {
            "built": built,
            "origins": {str(level): origin[(layer_idx, level)] for level in args.levels},
            "experts_hit": sum(1 for hits in payload["hits"].values() if hits),
            "negative_values_clamped": payload["negative_values_clamped"],
            "cost_seconds": time.time() - cost_started,
            "elapsed_seconds": time.time() - layer_started,
        }
        atomic_json(manifest_path, manifest)
        print(f"[bank] layer={layer_idx}/39 complete layer_seconds={time.time() - layer_started:.1f} "
              f"elapsed_seconds={time.time() - started:.1f}", flush=True)

    assemble(args, sources, tokens)
    manifest["status"] = "complete"
    manifest["completed_at"] = time.strftime("%Y-%m-%dT%H:%M:%S%z")
    atomic_json(manifest_path, manifest)
    (args.bank_dir / ".bank_done").touch()
    print(f"[complete] bank={args.bank_dir} elapsed_seconds={time.time() - started:.1f}", flush=True)


if __name__ == "__main__":
    main()
