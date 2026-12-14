# Submission

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Best-use tracks: `openrouter`, `nebius`, `modal`
- Team lead: `@mkhi238`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

I post-trained `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` with Halo in two stages to formulate optimization word problems into executable Python code using `scipy.optimize.milp` (HiGHS) and `ortools.sat.python.cp_model` (CP-SAT). All project code lives under `src/` with `halo/` untouched.

Stage 1 runs 1-epoch SFT on 12,113 solver-verified examples (7,664 MILP, 4,449 CP) with 100% chain-of-thought traces, 1,626 paired MILP+CP problems across 15 NP-Hard integer families plus 3 continuous LP families, and 2,242 leak-checked `OptMATH-Train` prose problems (deduplicated at word Jaccard < 0.45 against all eval sets). Stage 2 runs 1-epoch Halo Offline GRPO (`kl_beta=0.05`) on 426 mixed-reward groups from 600 unseen `OptMATH-Train` prompts graded in a bubblewrap sandbox.

## Result

Evaluated on all 1,383 public MILP benchmarks (greedy CoT, `scipy==1.17.1`, `1e-4` relative tolerance):
- **3-Hard Weighted Avg (IndustryOR, Mamo-Complex, OptMATH-Bench):** `0.2%` bare base (`9.6%` API-hinted base) → **`41.9%`** (IndustryOR `29.3%`, Mamo-Complex `51.4%`, OptMATH-Bench `35.9%`; 3-Hard Unweighted `38.9%`).
- **All-6 Weighted Avg (1,383):** `0.1%` bare base (`32.9%` API-hinted base) → **`61.8%`** (LogiOR `24.0%`, Mamo-EasyLP `79.0%`, NL4Opt `64.0%`; All-6 Unweighted `47.3%`).

## How to reproduce

```bash
python -c 'from huggingface_hub import hf_hub_download; import pathlib, subprocess, sys; d = pathlib.Path("/tmp/halo-eval"); d.mkdir(exist_ok=True); p = hf_hub_download("mkhi238/formulation-cross-paradigm-dataset", "eval_benchmarks/prompts.jsonl", repo_type="dataset"); e = hf_hub_download("mkhi238/formulation-cross-paradigm-dataset", "eval_benchmarks/eval_data.jsonl", repo_type="dataset"); subprocess.run([sys.executable, "-m", "src.eval.vllm_answers", "--model", "mkhi238/nemotron-3.5-lightning-formulation-grpo", "--prompts", p, "--out", str(d / "answers.jsonl"), "--thinking", "--temperature", "0.0"], check=True); subprocess.run([sys.executable, "-m", "src.eval.score_benchmarks", "run", "--data", e, "--answers", str(d / "answers.jsonl"), "--out", str(d / "results.jsonl")], check=True)'
```

- Checkpoint: https://huggingface.co/mkhi238/nemotron-3.5-lightning-formulation-grpo
- Dataset & trajectories: https://huggingface.co/datasets/mkhi238/formulation-cross-paradigm-dataset
- Writeup Space: https://huggingface.co/spaces/mkhi238/halo-formulation-writeup
- X post: https://x.com/MukundHari0/status/2132307774428094714

## What it builds on

White Circle Halo, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, OptiMind cleaned test benchmarks (IndustryOR, Mamo-Complex, OptMATH-Bench), LogiOR, Mamo-EasyLP, NL4Opt, DCP-Bench-Open, `OptMATH-Train` (translated & deduplicated), SciPy HiGHS, OR-Tools CP-SAT, PySAT RC2.

## Limits

Single-round offline GRPO (Halo blocks online RL weight sync for Nemotron-H); public evaluation scores MILP via `scipy.optimize.milp` under `bwrap`; general-capability regression benchmarks outside optimization have not yet been run.

## Acknowledgment

- Rules read and accepted by: @mkhi238, 2026-12-02
