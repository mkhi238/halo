# Submission

<!-- One page at most. Keep this file in step with competition/submission.yaml and state no number here that
submission.yaml does not hold. -->

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it`
- Category: not applicable, post-training track
- Reference row: not applicable
- Best-use tracks: pending final selection in `partner_tracks`
- Team lead: `@mkhi238`
- Branch of the public fork that holds the final code: `work`

## What changed and why

We post-train `google/gemma-4-26B-A4B-it` with unmodified Halo to write executable Python optimization models. All project code lives under `src/` and `halo/` is untouched. The target models solve mixed-integer linear programs with `scipy.optimize.milp` and constraint programs with `ortools.sat.python.cp_model`.

Stage 1 runs supervised fine-tuning on a solver-verified dataset that pairs two data sources. The synthetic half covers 15 integer families and 3 continuous LP families, verified against stored instances and rule-mutated discriminating instances. The second half translates native-prose MILP problems from `OptMATH-Train` into `scipy.optimize.milp` and checks them for zero lexical or 5-gram overlap against every public evaluation table. Each training target writes a short markdown formulation using `**Variables**`, `**Objective**`, and `**Constraints**`, followed by an in-code analysis docstring and executable solver code.

Stage 2 runs Halo Offline GRPO on paradigm-agnostic optimization prompts with solver-checked rewards. Candidate code runs behind an AST safety allowlist and Linux bubblewrap isolation. This setup rewards exact optimal objectives across multi-sample rollouts without needing an online rollout server.

## Result

<!-- Populate once final SFT and Offline GRPO benchmark runs complete; every number must mirror competition/submission.yaml. -->

Final benchmark numbers are pending the completed SFT and Offline GRPO runs across IndustryOR, Mamo-Complex, OptMATH-Bench, LogiOR, Mamo-EasyLP, NL4Opt, and the held-out cross-paradigm test set.

## How to reproduce

```bash
# Final single-command evaluation and training commands will mirror run.command and finetune.eval_command
# in competition/submission.yaml once the public checkpoint and eval bundle are published.
```

Training runs on 8× H200 GPUs through Halo using `src/posttraining/sft/` and `src/posttraining/grpo/`. Benchmark generation runs on 1× H200 GPU with vLLM via `src/eval/vllm_answers.py`, and grading runs on CPU with `scipy.optimize.milp` via `src/eval/score_benchmarks.py`. Exact hardware runtime in minutes will be filled alongside the final measurements.

## What it builds on

- Halo (`https://github.com/whitecircle/halo`) for distributed MoE SFT and Offline GRPO training.
- `google/gemma-4-26B-A4B-it` base model.
- OptiMind (`https://arxiv.org/abs/2509.22979`) for cleaned IndustryOR, Mamo-Complex, and OptMATH-Bench evaluation sets and structured modeling methodology.
- Public evaluation benchmarks: LogiOR, Mamo-EasyLP, NL4Opt, and DCP-Bench-Open.
- `OptMATH-Train` problem statements, translated to `scipy.optimize.milp`, verified against gold optimal values, and deduplicated against every evaluation table before training.

## Limits

- Stock-image evaluation scores MILP formulations with `scipy.optimize.milp`. Public CP evaluation on `dcp_bench_open` requires a Docker-enabled worker for the official DCP grader and is not scored inside the stock Halo container.
- The synthetic generator covers 18 problem families: 15 integer and 3 continuous LP. Broader industrial structures rely on the translated `OptMATH-Train` blend and Offline GRPO rollouts.
- Local candidate scoring requires Linux bubblewrap (`bwrap`) and `scipy==1.17.1` to isolate untrusted candidate code and avoid HiGHS presolve crashes seen in other versions.
- General-capability regression benchmarks outside optimization formulation have not yet been measured.

## Acknowledgment

- Rules read and accepted by: @mkhi238, 2026-12-02
