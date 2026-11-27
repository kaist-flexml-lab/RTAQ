#!/usr/bin/env python3
"""Stage II termination probe: which layers/experts fire when the model decides to stop reasoning?

Teacher-forces saved responses (prompt + generated text) through the model in chunks and records, for every
position, which of the 256 routed experts each of the 40 layers' top-8 gate selected (a forward hook on the
Qwen3_5MoeTopKRouter at model.model.language_model.layers[i].mlp.gate), so a sweep over a benchmark is one forward
pass per response.

Positions are split into classes and compared:
  close_think  : the position that predicts </think> (the decision to stop reasoning)
  pre_eos      : the last position of the response (the one that predicts the EOS the run actually emitted)
  reasoning    : sampled positions inside the thinking block, as the baseline
Per (layer, expert) it reports the selection frequency in each class and the lift over the reasoning baseline.
The .npz written next to --out (counts_*, raw_*, rawids_*, totals in the order close_think, pre_eos, loop_onset,
reasoning) is what stage2_pins.py reads; the loop_onset slot is always empty in this release and is kept so the
layout stays fixed.

Sources:
  math_suite  <source_dir>/<benchmark>/generations/*.json written by eval_math.py (scripts/05)
  sampled     <source_dir>/generations/*.json written by eval_sampled.py (one record per problem and sample;
              prompts rebuilt with its prepare_items for --benchmark), e.g. the GPQA-Diamond runs of 08_evaluate.sh
"""

from __future__ import annotations

import argparse
import json
import random
import types
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch

THINK_CLOSE_ID = 248069
CLASSES = ("close_think", "pre_eos", "loop_onset", "reasoning")
RAW_CLASSES = ("close_think", "pre_eos", "loop_onset")


class RoutingTracer:
    """Collects router_indices for EVERY position of each forward call, one entry per layer call."""

    def __init__(self, n_layers: int):
        self.n_layers = n_layers
        self.calls: list[np.ndarray] = []

    def hook(self, module, args, output):
        _, _, router_indices = output
        self.calls.append(router_indices.detach().to(torch.int16).cpu().numpy())

    def reset(self):
        self.calls = []

    def finalize(self, n_tokens: int) -> np.ndarray:
        """-> (n_tokens, n_layers, top_k) int16."""
        assert len(self.calls) == self.n_layers, f"{len(self.calls)} router calls != {self.n_layers} layers"
        stacked = np.stack(self.calls, axis=1)          # (tokens, layers, top_k)
        assert stacked.shape[0] == n_tokens, f"{stacked.shape[0]} routed positions != {n_tokens} tokens"
        return stacked


def load_records(source_dir: Path, name: str) -> dict:
    out = {}
    for path in (source_dir / name / "generations").glob("*.json"):
        record = json.loads(path.read_text())
        out[record["id"]] = record
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model_dir", required=True)
    parser.add_argument("--source_dir", type=Path, required=True, help="output dir of the run holding the generations")
    parser.add_argument("--benchmark", default="math500")
    parser.add_argument("--source_format", choices=("math_suite", "sampled"), default="math_suite")
    parser.add_argument("--gpqa_doc_cache", default=None, help="sampled + gpqa198: the cached GPQA docs of the eval run")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--reasoning_samples", type=int, default=200, help="baseline positions per response")
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    from transformers import AutoTokenizer
    from transformers.models.qwen3_5_moe.modeling_qwen3_5_moe import Qwen3_5MoeTopKRouter

    import eval_math
    from util_model_io import load_pretrained_streaming

    tokenizer = AutoTokenizer.from_pretrained(args.model_dir)
    if args.source_format == "sampled":
        import eval_sampled

        ns = types.SimpleNamespace(benchmark=args.benchmark, gpqa_doc_cache=args.gpqa_doc_cache,
                                   lcb_problems=eval_sampled.DEFAULT_LCB_PROBLEMS)
        contexts = {item["id"]: item["context"] for item in eval_sampled.prepare_items(ns, tokenizer)}
        items, records = {}, {}
        for path in sorted((args.source_dir / "generations").glob("*.json")):
            record = json.loads(path.read_text())
            key = f"{record['id']}#{record['sample']}"
            items[key] = {"id": key, "context": contexts[record["id"]]}
            records[key] = record
    else:
        _, problems = eval_math.prepare([args.benchmark], args.model_dir, 70000)
        items = {item["id"]: item for item in problems[args.benchmark]}
        records = load_records(args.source_dir, args.benchmark)

    print(f"loading {args.model_dir} on {args.device} (bf16)", flush=True)
    model = load_pretrained_streaming(args.model_dir, args.device, dtype=torch.bfloat16)
    model.eval()
    text_model = model.model.language_model
    n_layers = text_model.config.num_hidden_layers
    routers = [text_model.layers[i].mlp.gate for i in range(n_layers)]
    for router in routers:
        assert isinstance(router, Qwen3_5MoeTopKRouter)
    n_experts, top_k = 256, 8
    input_device = next(model.parameters()).device
    tracer = RoutingTracer(n_layers)
    handles = [router.register_forward_hook(tracer.hook) for router in routers]

    rng = random.Random(args.seed)
    counts = {cls: np.zeros((n_layers, n_experts), dtype=np.int64) for cls in CLASSES}
    # Keep the raw per-position selections (layers x top_k) so the maps can be plotted unaggregated.
    raw_selections = {cls: [] for cls in RAW_CLASSES}
    raw_ids = {cls: [] for cls in RAW_CLASSES}
    totals = Counter()
    per_problem = []

    for problem_id in sorted(records):
        record = records[problem_id]
        item = items[problem_id]
        prompt_ids = tokenizer(item["context"], add_special_tokens=False)["input_ids"]
        response_ids = tokenizer(record["text"], add_special_tokens=False)["input_ids"]
        ids = prompt_ids + response_ids
        offset = len(prompt_ids)

        positions: dict[str, list[int]] = defaultdict(list)
        think_positions = [i for i, t in enumerate(response_ids) if t == THINK_CLOSE_ID]
        if think_positions:
            positions["close_think"].append(offset + think_positions[0] - 1)
        if record["finish_reason"] != "length":
            positions["pre_eos"].append(len(ids) - 1)
        think_end = offset + (think_positions[0] if think_positions else len(response_ids))
        pool = range(offset + 32, max(offset + 33, think_end - 1))
        positions["reasoning"] = rng.sample(list(pool), min(args.reasoning_samples, max(len(pool), 1))) if len(pool) > 1 else []

        wanted = {p for ps in positions.values() for p in ps if 0 <= p < len(ids)}
        if not wanted:
            print(f"  {problem_id}: no usable positions, skipped", flush=True)
            continue

        selections: dict[int, np.ndarray] = {}
        past = None
        with torch.no_grad():
            for start in range(0, len(ids), args.chunk):
                block = ids[start:start + args.chunk]
                tracer.reset()
                out = model(input_ids=torch.tensor([block], device=input_device), past_key_values=past, use_cache=True)
                past = out.past_key_values
                routed = tracer.finalize(len(block))
                for pos in wanted:
                    if start <= pos < start + len(block):
                        selections[pos] = routed[pos - start]
        del past
        torch.cuda.empty_cache()

        for cls, cls_positions in positions.items():
            for pos in cls_positions:
                sel = selections.get(pos)
                if sel is None:
                    continue
                for layer in range(n_layers):
                    counts[cls][layer, sel[layer]] += 1
                totals[cls] += 1
                if cls in raw_selections:
                    raw_selections[cls].append(sel.astype(np.int16))
                    raw_ids[cls].append(problem_id)
        per_problem.append({"id": problem_id, "finish_reason": record["finish_reason"],
                            "tokens": record["num_generated_tokens"],
                            "positions": {cls: ps for cls, ps in positions.items() if cls != "reasoning"},
                            "reasoning_sampled": len(positions["reasoning"])})
        print(f"  {problem_id}: {len(ids)} tokens, classes " +
              ", ".join(f"{cls}={len(ps)}" for cls, ps in positions.items() if ps), flush=True)

    for handle in handles:
        handle.remove()

    args.out.parent.mkdir(parents=True, exist_ok=True)
    raw = {f"raw_{cls}": (np.stack(v) if v else np.zeros((0, n_layers, top_k), dtype=np.int16))
           for cls, v in raw_selections.items()}
    np.savez_compressed(args.out.with_suffix(".npz"), **{f"counts_{cls}": counts[cls] for cls in counts}, **raw,
                        **{f"rawids_{cls}": np.array(v, dtype=object) for cls, v in raw_ids.items()},
                        totals=np.array([totals[cls] for cls in CLASSES]))
    report = {"model_dir": args.model_dir, "benchmark": args.benchmark, "arch": "qwen36", "n_layers": n_layers,
              "n_experts": n_experts, "top_k": top_k, "totals": dict(totals), "per_problem": per_problem}

    base = counts["reasoning"] / max(totals["reasoning"], 1)
    for cls in RAW_CLASSES:
        if not totals[cls]:
            continue
        freq = counts[cls] / totals[cls]
        lift = np.where(base > 0, freq / np.maximum(base, 1e-9), np.where(freq > 0, np.inf, 0.0))
        ranked = [(int(l), int(e), float(freq[l, e]), float(base[l, e]), float(lift[l, e]))
                  for l, e in zip(*np.where(freq >= 0.5))]
        ranked.sort(key=lambda r: (-r[4], -r[2]))
        report[f"top_{cls}"] = [{"layer": l, "expert": e, "freq": f, "baseline": b, "lift": (None if np.isinf(li) else li)}
                                for l, e, f, b, li in ranked[:40]]
        layer_shift = [float(np.abs(freq[l] - base[l]).sum() / 2) for l in range(n_layers)]
        report[f"layer_shift_{cls}"] = layer_shift
        order = np.argsort(layer_shift)[::-1][:10]
        print(f"[{cls}] positions={totals[cls]} | layers with the largest routing shift vs reasoning: " +
              ", ".join(f"L{int(i)}={layer_shift[int(i)]:.2f}" for i in order), flush=True)
    args.out.write_text(json.dumps(report, indent=2))
    print(f"wrote {args.out} and {args.out.with_suffix('.npz')}", flush=True)


if __name__ == "__main__":
    main()
