<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="assets/readme/rtaq-logo-dark.svg">
    <img src="assets/readme/rtaq-logo.svg" alt="RTAQ" width="300">
  </picture>
</p>

<p align="center">
  <a href="https://minjaechoics.github.io/rtaq-project">
    <picture>
      <source media="(prefers-color-scheme: dark)" srcset="assets/readme/button-project-page-dark.svg">
      <img src="assets/readme/button-project-page.svg" alt="Project Page" height="44">
    </picture>
  </a>
</p>

# RTAQ - Termination-Aware Extreme Low-Bit Quantization for Mixture of Experts Architectures

Training-free quantization of the routed experts of a Mixture-of-Experts reasoning model to about 2 bits, without
losing the model's ability to *stop thinking*.

Long-reasoning models fail under extreme quantization in a way average accuracy hides: the quantized model keeps
reasoning past the point where the BF16 model would emit `</think>`, hits the token cap, and scores zero on a problem
it was solving correctly. RTAQ finds the small set of experts the router selects at that closing token, keeps them at
higher precision *outside* the bit budget, and spends the remaining budget with a BF16-anchored Fisher allocation.
A final codebook-constrained correction keeps every expert on its allocated grid.

Reference configuration: **Qwen3.6-35B-A3B** (40 layers x 256 routed experts, top-8). The routed experts hold 91.8% of
the parameters; quantizing them to 2.02 bits brings the whole model to about 3 bits/weight.

## Method in one paragraph

**Stage I - codebook bank** (`src/stage1_*.py`). For every routed expert matrix and every level count K in {3,...,9}, a
row-affine scalar codebook `W_ij ~ mu_i + alpha_i * c[q_ij]` is fitted to an activation-weighted histogram of the
row-normalised weights: the codebook is the exact weighted 1-D k-means solution (one dynamic program, backtracked for
every K), codes and row affine pairs are refined by five rounds of coordinate descent, and the affine pair is finally
re-solved against the full routed-input second moment. K = 3 takes the symmetric ternary path.
**Stage II - termination-aware allocation** (`src/stage2_*.py`). The cost of each (expert, K) is the BF16-anchored
diagonal empirical-Fisher loss increase of its output perturbation on 16 calibration documents. Experts selected at
>= 80% of the closing positions of recorded reasoning traces and at < 30% of ordinary reasoning positions are pinned at
K = 8 outside the budget; the rest are allocated by a multiple-choice knapsack (Lagrangian bisection plus greedy fill)
inside a trust region around K = 4, and the candidate with the lowest held-out calibration NLL is kept.
**Stage III - correction** (`src/stage3_*.py`). Per expert, routing-weighted curvature from the routed inputs, GPTQ code
reassignment inside the fixed codebook, an H-weighted refit of each row's (mu, alpha), and one least-squares output gain
folded into `down_proj`. Nothing about the bit width, codebooks or storage layout changes.

## Running it

Three environment variables describe your machine; everything else is derived.

```bash
export RTAQ_ROOT=/path/to/this/repo          # default: the repository itself
export MODEL_DIR=Qwen/Qwen3.6-35B-A3B        # a Hub id (downloaded once) or a local snapshot directory
export PYTHON=python                         # any interpreter with requirements.txt installed
export GPUS=0,1,2,3                          # default: every GPU nvidia-smi lists
bash scripts/01_prepare_corpus.sh            # then 02 ... 07 in order
```

| # | Script | What it does | Runs (`src/`) | Produces |
|---|---|---|---|---|
| 1 | `01_prepare_corpus.sh` | downloads the public source datasets (pinned revisions) and builds the GPQA-free document pool | `data_corpus.py` | `data/corpus/` |
| 2 | `02_build_calibration_set.sh` | validation splits; 128 calibration documents chosen by routed-expert coverage, packed into 2048-token rows | `data_calibration.py`, `data_onpolicy.py` | `data/calibration/` |
| 3 | `03_bank_and_costs.sh` | **Stage I** bank for K = 3..9; a uniform-K=5 base checkpoint; Fisher moments and the **Stage II** cost table | `stage1_build_bank.py`, `stage1_materialize.py`, `stage2_fisher_cost.py` | `checkpoints/bank`, `checkpoints/base_k5`, `logs/costs/bank` |
| 4 | `04_allocate_unpinned.sh` | **Stage II** without pins (also the "no pins" ablation and a routing-trace source for step 5) | `stage2_allocate.py` | `checkpoints/stage12_unpinned` |
| 5 | `05_find_termination_experts.sh` | MATH-500 traces of the BF16 and unpinned 2-bit models, routing probe at `</think>`, the pin rule | `eval_math.py`, `stage2_probe_termination.py`, `stage2_pins.py` | `logs/pins/pin_math500.json` |
| 6 | `06_allocate_pinned.sh` | **Stage II** with the termination experts pinned at K = 8 outside the budget (the "Stage I+II" ablation) | `stage2_allocate.py`, `stage2_verify_pins.py` | `checkpoints/stage12_pinned` |
| 7 | `07_stage3_gptq_affine_gamma.sh` | **Stage III** on the pinned allocation, then a grid check | `stage3_collect_inputs.py`, `stage3_correct.py`, `stage3_verify.py` | `checkpoints/rtaq_final` |
| 8 | `08_evaluate.sh TAG MODEL [bench...]` | the paper's sampled avg@3 protocol on GSM8K, AIME 2025/2026, GPQA-Diamond, LiveCodeBench v6 | `eval_sampled.py`, `eval_gpqa.py`, `eval_lcb.py` | `results/TAG_*` |
| 9 | `09_ablation_gamma_only.sh` | ablation: the output gain without GPTQ reassignment | `stage2_fisher_cost.py`, `stage2_allocate.py`, `stage3_verify_gamma_only.py` | `checkpoints/ablation_gamma_only` |

Every script is resumable: a stage that finished leaves a marker and is skipped on the next run, so an interrupted
driver can simply be started again. Logs go to `logs/<stage>.log`; `logs/driver.log` has the stage timeline.

Rough costs on 4 x 96 GB GPUs: step 1 is dominated by downloads (about 250 GB); step 3 takes a few hours (the bank is
the main preprocessing cost and is reused for every budget and allocation); steps 4 and 6 take about an hour each;
step 5 is two MATH-500 runs plus two probes; step 7 finishes in about half an hour. Disk: about 150 GB for the bank
and each bf16 checkpoint.

Knobs read from the environment: `TARGET_BITS` (2.0), `PIN_LEVEL` (8), `PIN_IN_BUDGET=1` to charge the pins to the
budget, `LEVELS` (3,4,5,6,7,8,9), `PIN` to allocate with a different pin file, `TEMPLATE`/`OUT` for step 7.

## Layout

```
src/                           the pipeline (flat: modules import each other as top-level names, drivers run from src/)
  data_corpus.py               step 1: the GPQA-free document pool
  data_calibration.py          step 2: validation splits, candidate pool, routing scan, coverage selection, packing
  data_onpolicy.py             step 2: the target model re-answers the candidate pool's prompts
  stage1_codebook.py           Stage I, K >= 4: histogram, exact DP codebook, code assignment, affine relocation, decode
  stage1_ternary.py            Stage I, K = 3: the symmetric ternary path
  stage1_build_bank.py         Stage I: per-layer routed moments, the bank for every K, proxy costs
  stage1_bank_io.py            Stage I: bank file format (4-bit packed codes), decode, install into a live model
  stage1_materialize.py        Stage I: a level allocation decoded from the bank as a bf16 checkpoint
  stage2_fisher_cost.py        Stage II: BF16-anchored Fisher moments (collect) and the cost table (costs)
  stage2_probe_termination.py  Stage II: routing probe at the </think> closing position
  stage2_pins.py               Stage II: the termination-expert pin rule
  stage2_allocate.py           Stage II: knapsack / trust-region candidates (allocate) and held-out NLL selection (select)
  stage2_verify_pins.py        Stage II: pinned levels and bank decode of the selected checkpoint
  stage3_collect_inputs.py     Stage III: BF16 routed inputs and router weights per calibration row
  stage3_correct.py            Stage III: GPTQ code reassignment, H-weighted affine refit, output gain gamma
  stage3_verify.py             Stage III: every corrected weight on its level's grid, non-expert tensors untouched
  stage3_verify_gamma_only.py  ablation check: down_proj = bank decode x gamma
  eval_math.py                 MATH-500 / GSM8K / AIME problems, prompts and scorer; greedy runner for step 5
  eval_sampled.py              the sampled avg@k protocol on one vLLM engine
  eval_gpqa.py                 GPQA-Diamond prompt cache and grading rules
  eval_lcb.py                  LiveCodeBench problem file, official prompt and grader
  util_model_io.py             streaming checkpoint load / save
scripts/                       the drivers above, plus _common.sh (environment and the resumable `stage` helper)
assets/                        gpqa198_choice_order.json; readme/ holds the logo and button images of this page
requirements.txt               tested versions in the header
```

## License

MIT (see `LICENSE`).
