#!/usr/bin/env python3
"""Stage II cost table: BF16-anchored diagonal empirical-Fisher cost of every (routed expert, level K).

For routed expert e of layer l stored at bank level K, the loss increase is estimated around the BF16 model, where
the expected loss gradient vanishes, as

    C[l, e, K] = mean over rows r of 0.5 * T_r * sum_{t in r} sum_d (g_{t,d} * delta_{t,d})^2,
    delta_t    = w_{t,e} * (f_e^K(x_t) - f_e^BF16(x_t)),

with g_t = dL_r/dh_t the gradient of row r's mean next-token loss at the output of the sparse MoE block, x_t the
routed input, w_{t,e} the router weight and T_r the row's loss tokens.  This is the second-order Taylor term
evaluated at the BF16 weights for every level at once, so no first-order term (pure sampling noise at the optimum)
enters the ranking and moves in both directions are costed on one scale.

Subcommands (each resumable from its outputs):
  collect   one BF16 forward+backward per calibration row; per layer stores x, g*T_r, top-k index/weight
  costs     per layer: decode every level of the bank once and accumulate C, the plain output error and the BF16
            first-order term (diagnostic only); --gamma measures the cost after a least-squares output scalar per
            (expert, level), the "output gain only" ablation
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import time
from pathlib import Path


def atomic_json(path: Path, payload) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name(path.name + ".tmp")
    temporary.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    os.replace(temporary, path)


def log(message: str) -> None:
    print(f"[{time.strftime('%H:%M:%S')}] {message}", flush=True)


# --------------------------------------------------------------------------------------------- collect

def cmd_collect(args) -> None:
    import torch
    from safetensors.torch import save_file

    dtype = getattr(torch, args.dtype)
    store = getattr(torch, args.store_dtype)
    payload = torch.load(args.data, map_location="cpu", weights_only=False)
    rows = list(range(0, min(args.rows, int(payload["input_ids"].shape[0]))))
    args.out_dir.mkdir(parents=True, exist_ok=True)
    pending = [row for row in rows if not (args.out_dir / f"row_{row:04d}.safetensors").exists()]
    log(f"collect rows={rows[0]}..{rows[-1]} pending={len(pending)} max_tokens={args.max_tokens}")
    if pending:
        from transformers import AutoModelForImageTextToText

        model = AutoModelForImageTextToText.from_pretrained(
            str(args.model_dir), dtype=dtype, device_map=args.device_map, low_cpu_mem_usage=True)
        input_device = model.get_input_embeddings().weight.device
        log(f"sharded master across devices with device_map={args.device_map}; inputs on {input_device}")
        model.eval()
        text = model.model.language_model
        text.config.use_cache = False
        for parameter in model.parameters():
            parameter.requires_grad_(False)
        model.enable_input_require_grads()
        # Recompute activations in the backward pass: the master does not leave room for 40 layers of stored
        # activations.
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        log("gradient checkpointing enabled")

    for row in pending:
        started = time.time()
        length = min(int(payload["attention_mask"][row].sum()), args.max_tokens)
        ids = payload["input_ids"][row, :length].to(input_device).unsqueeze(0)
        loss_mask = payload["loss_mask"][row, 1:length].to(input_device).bool()
        positions = loss_mask.nonzero(as_tuple=False).flatten()
        token_count = int(positions.numel())
        if token_count == 0:
            # Truncating to --max-tokens can cut a row's whole assistant span; skip it instead of failing the run.
            log(f"row {row}: no loss tokens within {length} tokens, skipped")
            continue
        captured: dict[tuple[int, str], torch.Tensor] = {}
        handles = []

        for layer, decoder in enumerate(text.layers):
            def gate_hook(_module, _inputs, output, layer=layer):
                _, weights, indices = output
                captured[(layer, "w")] = weights.detach().to(store)
                captured[(layer, "idx")] = indices.detach().to(torch.int32)

            def block_hook(_module, hook_args, hook_kwargs, output, layer=layer):
                hidden = hook_args[0] if hook_args else hook_kwargs["hidden_states"]
                captured[(layer, "x")] = hidden.detach().reshape(-1, hidden.shape[-1]).to(store)
                if not output.requires_grad:
                    raise RuntimeError("MoE block output does not require grad; input grads are not enabled")

                def grad_hook(grad, layer=layer):
                    captured[(layer, "g")] = (grad.detach().float().reshape(-1, grad.shape[-1]) * token_count).to(store)

                output.register_hook(grad_hook)

            handles.append(decoder.mlp.gate.register_forward_hook(gate_hook))
            handles.append(decoder.mlp.register_forward_hook(block_hook, with_kwargs=True))
        try:
            output = model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False, return_dict=True)
            logits = output.logits[0, :-1]
            labels = ids[0, 1:]
            loss_sum = None
            for start in range(0, token_count, 64):
                chosen = positions[start:start + 64]
                scores = logits.index_select(0, chosen).float()
                targets = labels.index_select(0, chosen)
                term = (torch.logsumexp(scores, dim=1) - scores.gather(1, targets[:, None]).squeeze(1)).sum()
                loss_sum = term if loss_sum is None else loss_sum + term
            loss = loss_sum / token_count
            loss.backward()
            loss_value = float(loss.detach().cpu())
        finally:
            for handle in handles:
                handle.remove()
        tensors = {}
        for layer in range(len(text.layers)):
            for name in ("x", "g", "idx", "w"):
                tensors[f"layer{layer}.{name}"] = captured[(layer, name)].cpu().contiguous()
        temporary = args.out_dir / f"row_{row:04d}.safetensors.tmp"
        save_file(tensors, str(temporary), metadata={
            "row": str(row), "tokens": str(length), "loss_tokens": str(token_count), "nll": repr(loss_value),
            "gradient_scale": "g is dL/dh multiplied by loss_tokens", "store_dtype": args.store_dtype,
        })
        os.replace(temporary, args.out_dir / f"row_{row:04d}.safetensors")
        del captured, tensors, output, logits, labels, loss_sum, loss, ids, loss_mask, positions
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"row {row}: tokens={length} loss_tokens={token_count} nll={loss_value:.4f} "
            f"elapsed={time.time() - started:.1f}s")
    (args.out_dir / ".done").touch()


# ----------------------------------------------------------------------------------------------- costs

def cmd_costs(args) -> None:
    import torch
    import torch.nn.functional as F
    from safetensors import safe_open
    from safetensors.torch import save_file
    from transformers import AutoConfig
    from transformers.activations import ACT2FN

    from stage1_bank_io import bank_path_resolved, decode_range

    config = AutoConfig.from_pretrained(args.model_dir)
    text_config = getattr(config, "text_config", config)
    act = ACT2FN[text_config.hidden_act]
    num_layers, num_experts = int(text_config.num_hidden_layers), int(text_config.num_experts)
    levels = [int(value) for value in args.levels.split(",")]
    row_files = sorted(glob.glob(str(args.moments / "row_*.safetensors")))
    if not row_files:
        raise FileNotFoundError(f"no moment rows in {args.moments}")
    weight_map = json.loads((args.model_dir / "model.safetensors.index.json").read_text())["weight_map"] \
        if (args.model_dir / "model.safetensors.index.json").exists() else None
    prefix = "model.language_model.layers"
    compute = torch.float32
    log(f"costs bank={args.bank_dir} levels={levels} rows={len(row_files)} layers={num_layers} experts={num_experts}")

    def bf16_expert_weights(layer: int):
        tensors = {}
        for name in ("gate_up_proj", "down_proj"):
            key = f"{prefix}.{layer}.mlp.experts.{name}"
            shard = args.model_dir / weight_map[key] if weight_map else next(args.model_dir.glob("*.safetensors"))
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                tensors[name] = handle.get_tensor(key).to(args.device)
        return tensors["gate_up_proj"], tensors["down_proj"]

    def expert_forward(inputs, gate_up, down):
        gate, up = F.linear(inputs, gate_up.to(compute)).chunk(2, dim=-1)
        return F.linear(act(gate) * up, down.to(compute))

    args.out_dir.mkdir(parents=True, exist_ok=True)

    for layer in range(num_layers):
        target = args.out_dir / f"layer_{layer:02d}.safetensors"
        if target.exists():
            continue
        started = time.time()
        xs, gs, idxs, ws, scales = [], [], [], [], []
        for row_file in row_files:
            with safe_open(row_file, framework="pt", device="cpu") as handle:
                loss_tokens = int((handle.metadata() or {})["loss_tokens"])
                x = handle.get_tensor(f"layer{layer}.x")
                xs.append(x)
                gs.append(handle.get_tensor(f"layer{layer}.g"))
                idxs.append(handle.get_tensor(f"layer{layer}.idx"))
                ws.append(handle.get_tensor(f"layer{layer}.w"))
                # Per-token factor that turns sum_d (g*T_r * delta)^2 into 0.5 * T_r * sum_d (dL/dh * delta)^2 / rows.
                scales.append(torch.full((x.shape[0],), 0.5 / (loss_tokens * len(row_files)), dtype=torch.float64))
        x = torch.cat(xs).to(args.device, compute)
        g = torch.cat(gs).to(args.device, compute)
        idx = torch.cat(idxs).to(args.device, torch.long)
        w = torch.cat(ws).to(args.device, compute)
        token_scale = torch.cat(scales).to(args.device)
        row_of_token = torch.cat([torch.full((xs[i].shape[0],), i, dtype=torch.long) for i in range(len(xs))]).to(args.device)
        loss_tokens_of_row = []
        for row_file in row_files:
            with safe_open(row_file, framework="pt", device="cpu") as handle:
                loss_tokens_of_row.append(int((handle.metadata() or {})["loss_tokens"]))
        first_scale = (1.0 / (torch.tensor(loss_tokens_of_row, dtype=torch.float64, device=args.device)
                              * len(row_files)))[row_of_token]
        del xs, gs, idxs, ws, scales
        top_k = idx.shape[1]
        token_of_route = torch.arange(x.shape[0], device=args.device).repeat_interleave(top_k)
        expert_of_route = idx.reshape(-1)
        weight_of_route = w.reshape(-1)
        order = torch.argsort(expert_of_route, stable=True)
        token_of_route, expert_of_route, weight_of_route = token_of_route[order], expert_of_route[order], weight_of_route[order]
        counts = torch.bincount(expert_of_route, minlength=num_experts)
        bounds = torch.cat([torch.zeros(1, dtype=torch.long, device=args.device), counts.cumsum(0)]).tolist()
        gate_sum = torch.zeros(num_experts, dtype=torch.float64, device=args.device).index_add_(
            0, expert_of_route, weight_of_route.double())

        gate_up_ref, down_ref = bf16_expert_weights(layer)
        reference = torch.empty(token_of_route.numel(), x.shape[1], dtype=compute, device=args.device)
        for expert in range(num_experts):
            start, end = bounds[expert], bounds[expert + 1]
            if start < end:
                reference[start:end] = expert_forward(x[token_of_route[start:end]], gate_up_ref[expert], down_ref[expert])
        del gate_up_ref, down_ref

        fisher = torch.zeros(num_experts, len(levels), dtype=torch.float64)
        first = torch.zeros(num_experts, len(levels), dtype=torch.float64)
        output_error = torch.zeros(num_experts, len(levels), dtype=torch.float64)
        gamma = torch.ones(num_experts, len(levels), dtype=torch.float64)
        for level_index, level in enumerate(levels):
            gate_up_k, down_k = decode_range(bank_path_resolved(args.bank_dir, layer, level), level,
                                             0, num_experts, args.device)
            for expert in range(num_experts):
                start, end = bounds[expert], bounds[expert + 1]
                if start == end:
                    continue
                tokens = token_of_route[start:end]
                weighted = expert_forward(x[tokens], gate_up_k[expert], down_k[expert]) \
                    * weight_of_route[start:end, None]
                weighted_reference = reference[start:end] * weight_of_route[start:end, None]
                if args.gamma:
                    # Least-squares output scalar: the quantizer projects away what it cannot represent,
                    # so the surviving output is systematically short. One scalar per (expert, level)
                    # restores the magnitude the router already assumes.
                    denominator = float(weighted.double().square().sum())
                    scale = float((weighted.double() * weighted_reference.double()).sum()) / max(denominator, 1e-30)
                    gamma[expert, level_index] = scale
                    weighted = weighted * scale
                delta = weighted - weighted_reference
                product = g[tokens] * delta
                fisher[expert, level_index] = float((product.double().square().sum(1) * token_scale[tokens]).sum())
                first[expert, level_index] = float((product.double().sum(1) * first_scale[tokens]).sum())
                output_error[expert, level_index] = float(delta.double().square().sum()) / x.shape[0]
            del gate_up_k, down_k
        temporary = args.out_dir / f"layer_{layer:02d}.safetensors.tmp"
        save_file({
            "fisher": fisher, "first_order": first, "output_error": output_error,
            "routing_count": counts.cpu(), "gate_sum": gate_sum.cpu(), "gamma": gamma,
        }, str(temporary), metadata={"levels": ",".join(map(str, levels)), "rows": str(len(row_files)),
                                      "tokens": str(int(x.shape[0])), "bank": str(args.bank_dir)})
        os.replace(temporary, target)
        del x, g, idx, w, reference, token_scale, first_scale
        if args.device.startswith("cuda"):
            torch.cuda.empty_cache()
        log(f"layer {layer}: routes={int(counts.sum())} elapsed={time.time() - started:.1f}s")

    atomic_json(args.out_dir / "costs_meta.json", {
        "bank": str(args.bank_dir), "levels": levels, "rows": len(row_files), "moments": str(args.moments),
        "layers": num_layers, "experts": num_experts,
        "definition": "fisher[l,e,K] = mean_rows 0.5*T_r*sum_t sum_d (dL/dh * w*(f_K(x)-f_BF16(x)))^2",
        "gamma_corrected": bool(args.gamma),
    })
    (args.out_dir / ".done").touch()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    collect = sub.add_parser("collect")
    collect.add_argument("--model-dir", type=Path, required=True)
    collect.add_argument("--data", type=Path, required=True)
    collect.add_argument("--out-dir", type=Path, required=True)
    collect.add_argument("--rows", type=int, default=16)
    collect.add_argument("--max-tokens", type=int, default=2048)
    collect.add_argument("--device", default="cuda:0")
    collect.add_argument("--dtype", default="bfloat16")
    collect.add_argument("--store-dtype", default="bfloat16")
    collect.add_argument("--device-map", default="balanced",
                         help="how the master is sharded across the visible GPUs (transformers device_map)")

    costs = sub.add_parser("costs")
    costs.add_argument("--model-dir", type=Path, required=True)
    costs.add_argument("--moments", type=Path, required=True)
    costs.add_argument("--bank-dir", type=Path, required=True)
    costs.add_argument("--levels", default="3,4,5,6,7,8,9")
    costs.add_argument("--out-dir", type=Path, required=True, help="the cost directory (one table per layer)")
    costs.add_argument("--device", default="cuda:0")
    costs.add_argument("--gamma", action="store_true",
                       help="fit a least-squares output scalar per (expert, level) and measure the cost with it applied")

    args = parser.parse_args()
    {"collect": cmd_collect, "costs": cmd_costs}[args.command](args)


if __name__ == "__main__":
    main()
