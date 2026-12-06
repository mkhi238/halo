# Project Brief: Paradigm-Agnostic Optimization Formulation

## Idea
Post-train one language model with SFT → GRPO to formulate combinatorial optimization problems across exact mathematical paradigms, initially MILP and constraint programming (CP), with possible extensions to pseudo-Boolean optimization, SAT and MaxSAT.

The model is free to explore and generate formulations in any supported paradigm. If a user requests a particular output paradigm, that constrains only the final answer: the model may reason or search in another paradigm, then produce and verify an equivalent formulation in the requested one.

The goal is mathematical formulation correctness and generalization, not solver speed or formulation efficiency.

## Approach
The working hypothesis is that training on related problems and equivalent formulations across paradigms can teach more general constraint semantics than training on one solver representation alone. Solver-grounded GRPO may further improve this capability by rewarding correctness across paradigms.

Explore three complementary data directions:
- **Composition:** combine familiar constraints in new combinations.
- **Counterfactuals:** make small changes to problem requirements and update the correct formulation.
- **Cross-paradigm alignment:** express the same underlying problem in multiple valid paradigms.

Use SFT to establish the formulation capability, then GRPO to improve it using solver-backed verification. A structured problem specification may help generate and check data, but it is not a mandatory model output or a restriction on the model's internal formulation choices.

## Working principles
- Judge formulations against the intended mathematical problem, not their paradigm.
- Do not reward runtime, memory, variable count or solver choice.
- Distinguish syntax/execution, solution feasibility, objective correctness and formulation semantics. A successful run or matching objective on one instance does not prove semantic correctness.
- Treat timeouts and resource limits as unverified outcomes, not proof of an incorrect formulation. In GRPO, drop timed-out samples from their group rather than scoring them 0.
- Start with paradigms and problem families that can be generated and checked reliably. Expand only when the added paradigm contributes useful training data and a credible verifier.

## Competition constraints
- Read Halo's `AGENTS.md` first.
- All training runs through `whitehalo` 1.3.0 on Halo. The judged eval must run in the stock image, with no installs and no API calls.
- Open-source code, datasets, models and agent trajectories by the cutoff (Dec 13, 11:59 PM CET; moved from Dec 10 on 2026-12-04). Keep session logs, and never commit secrets.

## How to approach the work
Inspect the Halo track, training path, evaluator and available solver tooling before committing to an implementation. Read relevant papers beyond their abstracts, focusing on their actual output formats, data, post-training objectives, verifiers and experiments.

Build a small end-to-end experiment early. Compare the base model, SFT and SFT + GRPO on held-out problems, including unseen constraint combinations and cases where the internal paradigm differs from the requested output paradigm. Keep implementation choices open: test alternatives, measure them and revise the design when evidence supports it.

## Goal
Demonstrate that cross-paradigm SFT followed by paradigm-agnostic GRPO improves mathematical formulation correctness and generalization over single-paradigm post-training.

## Project files
Loaded each session: facts and decisions in `memory.md`, open work in `backlog.md`, system design in `architecture.md`.

@memory.md
@backlog.md
@architecture.md

## Repo layout
- Python venv: `.venv/` (`source .venv/bin/activate`)
- `data/` — datasets
- `src/preprocessing/` → `src/sft/` → `src/grpo/` → `src/vllm/`

## How we work together
- Before starting a task, check `backlog.md`; when it's done, tick it off there.
- When a decision is made or a key fact is learned, add it to `memory.md` (dated, with the reason).
- When the structure of the system changes, update `architecture.md`.
