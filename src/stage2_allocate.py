#!/usr/bin/env python3
"""Stage II allocation: per-expert levels from the Fisher cost table, then held-out NLL selection.

Subcommands (each resumable from its outputs):
  allocate  multiple-choice knapsack at the target average log2(K) (Lagrangian bisection on lambda plus a greedy
            exact fill) for several trust regions around the initial level, and an exchange search from the uniform
            initial level; termination experts given with --pin are held at --pin-level, outside the bit budget
            unless --pin-in-budget
  select    install each candidate from the bank into the uniform base checkpoint, measure the convergence-split
            NLL, keep the best selectable candidate and save it as a checkpoint with its final-split NLL
"""

from __future__ import annotations

import argparse
import json
import math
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


# -------------------------------------------------------------------------------------------- allocate

def load_cost_table(directory: Path):
    import numpy as np
    from safetensors.numpy import load_file

    meta = json.loads((directory / "costs_meta.json").read_text())
    tables = {"fisher": [], "output_error": [], "first_order": [], "routing_count": []}
    for layer in range(meta["layers"]):
        data = load_file(str(directory / f"layer_{layer:02d}.safetensors"))
        for key in tables:
            tables[key].append(data[key])
    return meta, {key: np.stack(value) for key, value in tables.items()}


def knapsack(cost, bits, allowed, target: float):
    """Per-expert argmin of cost + lambda*bits hitting the average-bit target, then greedy exact fill."""
    import numpy as np

    masked = np.where(allowed, cost, np.inf)

    def assign(lam):
        return np.argmin(masked + lam * bits[None, None, :], axis=2)

    def average(index):
        return float(bits[index].mean())

    lo, hi = 0.0, 1.0
    while average(assign(hi)) > target and hi < 1e12:
        hi *= 4.0
    for _ in range(200):
        mid = 0.5 * (lo + hi)
        if average(assign(mid)) > target:
            lo = mid
        else:
            hi = mid
    index = assign(hi)
    flat = index.reshape(-1)
    cost_flat = masked.reshape(-1, len(bits))
    total_bits_budget = target * flat.size
    used = float(bits[flat].sum())
    # Greedy fill: raise the experts with the best cost reduction per added bit while the budget allows.
    for _ in range(flat.size):
        upper = flat + 1
        valid = upper < len(bits)
        gain = np.full(flat.size, -np.inf)
        rows = np.nonzero(valid)[0]
        extra = bits[upper[rows]] - bits[flat[rows]]
        reduction = cost_flat[rows, flat[rows]] - cost_flat[rows, upper[rows]]
        ok = np.isfinite(reduction) & (used + extra <= total_bits_budget + 1e-9)
        gain[rows[ok]] = reduction[ok] / extra[ok]
        best = int(np.argmax(gain))
        if not np.isfinite(gain[best]) or gain[best] <= 0:
            break
        used += float(bits[flat[best] + 1] - bits[flat[best]])
        flat[best] += 1
    return flat.reshape(index.shape), hi


def exchange_from_initial(cost, bits, init: int, target: float, max_moves: int | None = None):
    """Start from the uniform initial level and apply one-level up/down moves only where they pay.

    Ups are ranked by cost reduction per added bit, downs by cost increase per freed bit.  For every
    number of ups the cheapest downs that keep the average at the target are taken; the split with the
    lowest total cost wins.  Unlike the global knapsack this never moves an expert whose move does not
    pay, so it cannot polarise a non-convex cost curve away from the initial level.  ``max_moves`` caps the
    number of experts that leave the initial level (a trust region on the additive cost model).
    """
    import numpy as np

    num_layers, num_experts, _ = cost.shape
    flat = cost.reshape(-1, len(bits))
    total = flat.shape[0]
    base_bits = bits[init] * total
    budget = target * total - base_bits  # bits that ups may add net of downs (negative: net downs required)
    up_ok = init + 1 < len(bits)
    down_ok = init - 1 >= 0
    up_gain = flat[:, init] - flat[:, init + 1] if up_ok else np.full(total, -np.inf)
    up_bits = bits[init + 1] - bits[init] if up_ok else 1.0
    down_cost = flat[:, init - 1] - flat[:, init] if down_ok else np.full(total, np.inf)
    down_bits = bits[init] - bits[init - 1] if down_ok else 1.0
    up_order = np.argsort(-up_gain, kind="stable")
    down_order = np.argsort(down_cost, kind="stable")
    up_cum_gain = np.concatenate([[0.0], np.cumsum(up_gain[up_order])])
    down_cum_cost = np.concatenate([[0.0], np.cumsum(down_cost[down_order])])
    best = (np.inf, 0, 0)
    max_ups = int(np.sum(up_gain > 0)) if up_ok else 0
    for n_up in range(0, max_ups + 1):
        needed = n_up * up_bits - budget  # bits the downs must free
        n_down = max(0, int(math.ceil(needed / down_bits - 1e-9))) if needed > 0 else 0
        if n_down > total - n_up or (n_down > 0 and not down_ok):
            continue
        if max_moves is not None and n_up + n_down > max_moves:
            if n_up == 0:
                max_moves = None  # the target alone needs more moves than the cap allows
            else:
                break
        change = -up_cum_gain[n_up] + down_cum_cost[n_down]
        if change < best[0]:
            best = (change, n_up, n_down)
    _, n_up, n_down = best
    index = np.full(total, init, dtype=np.int64)
    chosen_up = up_order[:n_up]
    index[chosen_up] = init + 1
    taken = set(chosen_up.tolist())
    downs = [unit for unit in down_order.tolist() if unit not in taken][:n_down]
    index[downs] = init - 1
    # If overlap left the average above the target, add the next cheapest downs.
    extra = [unit for unit in down_order.tolist() if unit not in taken and index[unit] == init]
    while bits[index].mean() > target + 1e-9 and extra:
        index[extra.pop(0)] = init - 1
    return index.reshape(num_layers, num_experts)


def cmd_allocate(args) -> None:
    import numpy as np

    meta, table = load_cost_table(args.costs)
    levels = meta["levels"]
    pinned = None
    if getattr(args, "pin", None):
        pin_list = json.loads(Path(args.pin).read_text())
        pinned = np.zeros(table["fisher"].shape[:2], dtype=bool)
        for layer, expert in pin_list:
            pinned[int(layer), int(expert)] = True
        log(f"pinning {int(pinned.sum())} experts at level K={args.pin_level} ({math.log2(args.pin_level):.2f} bits)")
    extra_pin_index = None
    if pinned is not None and args.pin_level not in levels:
        # A pin level the cost table never measured (e.g. K = 10 built into the bank only for pinning). Pinned
        # experts never compete in the knapsack, so their cost column is irrelevant: append the level with zero
        # cost, and below forbid it for every expert that is not pinned.
        levels = list(levels) + [args.pin_level]
        extra_pin_index = len(levels) - 1
        for key, value in list(table.items()):
            if getattr(value, "ndim", 0) == 3:
                table[key] = np.concatenate([value, np.zeros(value.shape[:2] + (1,), dtype=value.dtype)], axis=2)
        log(f"pin level K={args.pin_level} is not in the cost table; added for pinned experts only")
    bits = np.log2(np.array(levels, dtype=np.float64))
    level_index = {level: i for i, level in enumerate(levels)}
    init = level_index[args.initial_level]
    shape = table["fisher"].shape
    variants = {
        "fisher_full": ("fisher", 0, len(levels) - 1),
        "fisher_trust1": ("fisher", max(0, init - 1), min(len(levels) - 1, init + 1)),
        "fisher_trust2": ("fisher", max(0, init - 1), min(len(levels) - 1, init + 2)),
        "outerr_trust1": ("output_error", max(0, init - 1), min(len(levels) - 1, init + 1)),
    }
    effective_target = args.target_bits
    if pinned is not None and not args.pin_in_budget:
        n_total = int(pinned.size)
        n_pin = int(pinned.sum())
        effective_target = (args.target_bits * (n_total - n_pin) + math.log2(args.pin_level) * n_pin) / n_total
        log(f"pinned experts are excluded from the budget: the other {n_total - n_pin} experts still average "
            f"{args.target_bits:.4f} bits, so the whole-model target becomes {effective_target:.4f}")
    candidates = []
    variants["fisher_exchange1"] = ("fisher", None, None)
    # Trust-region caps on the share of experts that may leave the uniform initial level: 12% and 27%, how far an
    # earlier validation-NLL level search moved from uniform K = 4.
    caps = {"fisher_exchange_cap12": 0.12, "fisher_exchange_cap27": 0.27}
    for name in caps:
        variants[name] = ("fisher", None, None)
    for name, (metric, low, high) in variants.items():
        if low is None:
            if pinned is not None:
                log(f"skipping {name}: the exchange search starts from uniform K and cannot honour pinned experts")
                continue
            cap = int(caps[name] * shape[0] * shape[1]) if name in caps else None
            index, lam = exchange_from_initial(table[metric], bits, init, effective_target, max_moves=cap), None
            low, high = max(0, init - 1), min(len(levels) - 1, init + 1)
        else:
            allowed = np.zeros(shape, dtype=bool)
            allowed[:, :, low:high + 1] = True
            if pinned is not None:
                allowed[pinned, :] = False
                allowed[pinned, level_index[args.pin_level]] = True
                if extra_pin_index is not None:
                    allowed[~pinned, extra_pin_index] = False
            index, lam = knapsack(table[metric], bits, allowed, effective_target)
        levels_out = np.array(levels)[index]
        depth = np.arange(shape[0])
        layer_bits = bits[index].mean(1)
        free_bits = float(bits[index][~pinned].mean()) if pinned is not None else float(bits[index].mean())
        row = {
            "name": name, "selectable": True, "metric": metric, "allowed_levels": levels[low:high + 1],
            "average_bits_excluding_pinned": free_bits,
            "lambda": lam, "average_bits": float(bits[index].mean()),
            "counts": {str(k): int((levels_out == k).sum()) for k in levels},
            "depth_bits_pearson": float(np.corrcoef(depth, layer_bits)[0, 1]) if layer_bits.std() > 0 else None,
            "predicted_fisher_cost": float(np.take_along_axis(table["fisher"], index[:, :, None], 2).sum()),
            "levels": levels_out.tolist(),
        }
        candidates.append(row)
        log(f"{name}: bits={row['average_bits']:.4f} counts={row['counts']} depth_r={row['depth_bits_pearson']}")
    # --include carries a previously solved allocation into this run as a selectable candidate, so "same
    # allocation, new correction" competes on equal footing with a fresh knapsack.
    for item in args.include or []:
        name, path = item.split("=", 1)
        payload = json.loads(Path(path).read_text())
        raw = payload["levels"] if isinstance(payload, dict) and "levels" in payload else payload
        inc_index = np.vectorize(level_index.get)(np.array(raw))
        candidates.append({"name": f"included_{name}", "selectable": True,
                           "average_bits": float(bits[inc_index].mean()), "levels": np.array(levels)[inc_index].tolist()})
        log(f"included_{name}: bits={float(bits[inc_index].mean()):.4f} (selectable)")
    uniform = np.full(shape[:2], args.initial_level)
    candidates.append({"name": f"uniform_K{args.initial_level}", "selectable": False,
                       "average_bits": float(math.log2(args.initial_level)), "levels": uniform.tolist()})
    # Diagnostics: size of the BF16-anchored first-order term relative to the second-order cost, and how
    # often the Fisher cost of the initial level lies above the chord of its neighbours in log2(K).
    ratio = np.abs(table["first_order"]).sum() / max(table["fisher"].sum(), 1e-30)
    nonconvex = None
    if 0 < init < len(levels) - 1:
        f = table["fisher"]
        chord = f[:, :, init - 1] + (f[:, :, init + 1] - f[:, :, init - 1]) * (
            (bits[init] - bits[init - 1]) / (bits[init + 1] - bits[init - 1]))
        nonconvex = float((f[:, :, init] > chord).mean())
    atomic_json(args.out, {"costs": str(args.costs), "target_bits": args.target_bits, "initial_level": args.initial_level,
                           "pinned_experts": int(pinned.sum()) if pinned is not None else 0,
                           "pinned_in_budget": bool(getattr(args, "pin_in_budget", False)),
                           "effective_target_bits": effective_target,
                           "pin_level": args.pin_level if pinned is not None else None,
                           "levels": levels, "first_order_abs_to_fisher_ratio": float(ratio),
                           "initial_level_nonconvex_fraction": nonconvex, "candidates": candidates})
    log(f"wrote {len(candidates)} candidates to {args.out}; |first|/fisher={ratio:.3f} "
        f"initial-level non-convex fraction={nonconvex}")


# ---------------------------------------------------------------------------------------------- select

def load_validation(path: Path) -> dict:
    import torch

    payload = torch.load(path, map_location="cpu", weights_only=False)
    required = {"input_ids", "attention_mask", "loss_mask"}
    if not required.issubset(payload):
        raise ValueError(f"{path} lacks {sorted(required - set(payload))}")
    return payload


def validation_nll(model, payload: dict, device: str) -> tuple[float, int]:
    """Mean next-token NLL over the loss-masked (assistant) tokens of a validation split."""
    import torch

    total_nll = 0.0
    total_tokens = 0
    rows = int(payload["input_ids"].shape[0])
    with torch.inference_mode():
        for row_idx in range(rows):
            length = int(payload["attention_mask"][row_idx].sum())
            ids = payload["input_ids"][row_idx, :length].to(device).unsqueeze(0)
            loss_mask = payload["loss_mask"][row_idx, 1:length].to(device).bool()
            output = model(
                input_ids=ids,
                attention_mask=torch.ones_like(ids),
                use_cache=False,
                return_dict=True,
            )
            logits = output.logits[0, :-1]
            labels = ids[0, 1:]
            positions = loss_mask.nonzero(as_tuple=False).flatten()
            for start in range(0, int(positions.numel()), 128):
                chosen = positions[start : start + 128]
                scores = logits.index_select(0, chosen).float()
                targets = labels.index_select(0, chosen)
                selected = scores.gather(1, targets[:, None]).squeeze(1)
                total_nll += float((torch.logsumexp(scores, dim=1) - selected).double().sum().cpu())
                total_tokens += int(chosen.numel())
                del scores, targets, selected
            del ids, loss_mask, output, logits, labels, positions
            if (row_idx + 1) % 8 == 0 or row_idx + 1 == rows:
                print(
                    f"[validation] documents={row_idx + 1}/{rows} loss_tokens={total_tokens}",
                    flush=True,
                )
    if total_tokens == 0:
        raise RuntimeError("validation split has zero selected loss tokens")
    return total_nll / total_tokens, total_tokens


def cmd_select(args) -> None:
    import torch
    from transformers import AutoTokenizer

    from stage1_bank_io import install_assignments
    from util_model_io import load_pretrained_streaming, save_pretrained_streaming

    plan = json.loads(args.candidates.read_text())
    results_path = args.work_dir / "select_evaluations.jsonl"
    args.work_dir.mkdir(parents=True, exist_ok=True)
    done = {}
    if results_path.exists():
        for line in results_path.read_text().splitlines():
            if line.strip():
                record = json.loads(line)
                done[record["name"]] = record
    convergence = load_validation(args.data_dir / "convergence_validation.pt")
    final = load_validation(args.data_dir / "final_validation.pt")
    log(f"select: {len(plan['candidates'])} candidates, {len(done)} already measured")
    model = load_pretrained_streaming(args.physical_base, args.device, dtype=torch.bfloat16)
    model.eval()
    text = model.model.language_model
    text.config.use_cache = False

    gamma_levels, gamma_tables = None, {}
    if args.gamma_dir:
        from safetensors.torch import load_file as load_safetensors
        gamma_levels = json.loads((args.gamma_dir / "costs_meta.json").read_text())["levels"]
        for layer in range(len(text.layers)):
            gamma_tables[layer] = load_safetensors(str(args.gamma_dir / f"layer_{layer:02d}.safetensors"))["gamma"]
        log(f"gamma: loaded {len(gamma_tables)} layer tables from {args.gamma_dir} for levels {gamma_levels}")

    def install(levels):
        assignments = {(layer, expert): int(level) for layer, row in enumerate(levels) for expert, level in enumerate(row)}
        install_assignments(text, assignments, args.bank_dir, args.device)
        if not args.gamma_dir:
            return
        # install_assignments always rewrites down_proj from the bank, so gamma is never applied twice.
        with torch.no_grad():
            for layer, row in enumerate(levels):
                table = gamma_tables[layer]
                factors = torch.tensor([float(table[expert, gamma_levels.index(int(level))])
                                        for expert, level in enumerate(row)],
                                       device=args.device, dtype=torch.float32)
                data = text.layers[layer].mlp.experts.down_proj.data
                for start in range(0, data.shape[0], 32):
                    end = min(start + 32, data.shape[0])
                    # Multiply in float32 and round back once; a bf16 multiply loses ~2e-4 per element.
                    data[start:end] = (data[start:end].float() * factors[start:end, None, None]).to(data.dtype)

    for candidate in plan["candidates"]:
        if candidate["name"] in done:
            continue
        started = time.time()
        install(candidate["levels"])
        nll, tokens = validation_nll(model, convergence, args.device)
        record = {"name": candidate["name"], "selectable": candidate["selectable"],
                  "average_bits": candidate["average_bits"], "convergence_nll": nll, "convergence_tokens": tokens,
                  "elapsed_seconds": time.time() - started}
        with results_path.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        done[record["name"]] = record
        log(f"candidate {record['name']}: bits={record['average_bits']:.4f} convergence_nll={nll:.6f}")

    selectable = [done[c["name"]] for c in plan["candidates"] if c["selectable"]]
    best = min(selectable, key=lambda record: record["convergence_nll"])
    chosen = next(c for c in plan["candidates"] if c["name"] == best["name"])
    install(chosen["levels"])
    final_nll, final_tokens = validation_nll(model, final, args.device)
    log(f"selected {best['name']}: convergence_nll={best['convergence_nll']:.6f} final_nll={final_nll:.6f}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    save_pretrained_streaming(model, args.out_dir)
    AutoTokenizer.from_pretrained(args.physical_base).save_pretrained(args.out_dir)
    levels = chosen["levels"]
    summary = {
        "status": "complete", "method": "bf16_anchored_fisher_knapsack", "selected_candidate": best["name"],
        "levels": levels, "cycles_completed": 0, "convergence_nll": best["convergence_nll"],
        "final_validation_nll": final_nll, "final_validation_loss_tokens": final_tokens,
        "final_average_logical_bits": chosen["average_bits"], "target_average_bits": plan["target_bits"],
        "initial_level": plan["initial_level"], "bank_dir": str(args.bank_dir), "costs": plan["costs"],
        "gamma_dir": str(args.gamma_dir) if args.gamma_dir else None,
        "candidates": list(done.values()), "completed_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
    }
    atomic_json(args.out_dir / "optimization_summary.json", summary)
    atomic_json(args.out_dir / "precision_map.json", {
        "scheme": "bf16_anchored_fisher_knapsack_twla",  # on-disk tag, kept verbatim
        "levels": levels, "bank_dir": str(args.bank_dir),
        "selection": "lowest convergence-split NLL among selectable knapsack candidates at the target bits",
        "routed_experts_only": True, "activation_bits": 16, "packed": False,
    })
    (args.out_dir / ".quant_done").touch()
    log(f"saved {args.out_dir}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    allocate = sub.add_parser("allocate")
    allocate.add_argument("--costs", type=Path, required=True, help="cost directory written by stage2_fisher_cost.py")
    allocate.add_argument("--target-bits", type=float, required=True)
    allocate.add_argument("--initial-level", type=int, required=True)
    allocate.add_argument("--include", action="append",
                          help="name=json with 40x256 levels, added as a SELECTABLE candidate (repeatable)")
    allocate.add_argument("--out", type=Path, required=True)
    allocate.add_argument("--pin", type=Path, help="json list of [layer, expert] to hold at --pin-level")
    allocate.add_argument("--pin-level", type=int, default=8, help="level the pinned experts are held at")
    allocate.add_argument("--pin-in-budget", action="store_true",
                          help="charge the pinned experts to the average-bit target (default: exclude them, so the "
                               "remaining experts still average --target-bits and nothing is downgraded to pay)")

    select = sub.add_parser("select")
    select.add_argument("--candidates", type=Path, required=True)
    select.add_argument("--bank-dir", type=Path, required=True)
    select.add_argument("--physical-base", type=Path, required=True)
    select.add_argument("--data-dir", type=Path, required=True)
    select.add_argument("--work-dir", type=Path, required=True)
    select.add_argument("--out-dir", type=Path, required=True)
    select.add_argument("--device", default="cuda:0")
    select.add_argument("--gamma-dir", type=Path, default=None,
                        help="cost directory built with costs --gamma; its scalars are folded into down_proj")

    args = parser.parse_args()
    {"allocate": cmd_allocate, "select": cmd_select}[args.command](args)


if __name__ == "__main__":
    main()
