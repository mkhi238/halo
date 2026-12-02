# Architecture

Map of the formulation project: post-train `google/gemma-4-26B-A4B-it` (track ft-gemma) with SFT then offline GRPO to write MILP, CP and MaxSAT formulations that solvers check. One line per entry; `(planned)` marks a file not yet written.

## Code

All project code lives in `formulation/` (Python and YAML only); nothing in `halo/` is edited.

- `formulation/data/` — the data phase: builds and stores data, trains nothing.
  - `generator.py` (planned) — random instance data for each problem type.
  - `ground_truth.py` (planned) — true optimum of an instance from a real solver; MILP and CP reference models must agree (brute force on tiny instances).
  - `solve.py` (planned) — checker: feasibility and objective of a candidate's solution, pure Python, no solver.
  - `nebius.py` (planned) — Nebius Token Factory LLM calls (descriptions, formulations), retries, cost ledger, hard $ cap.
  - `hub.py` (planned) — HuggingFace Hub I/O: pull external datasets and benchmarks into scratch, push ours to HF dataset repos.
  - `external.py` (planned) — convert and re-verify external datasets; keep an item only if our solve matches its stated answer.
  - `export.py` (planned) — sample the final train/eval mix from the database.
  - `sources.yaml` (planned) — every external source: HF id or URL, license, download date, role (train or eval-only).
- `formulation/evaluation/`, `inference/`, `sft/`, `grpo/`, `reward/`, `vllm/` (planned) — created only when their first file is needed.
- `tests/cpu/formulation/` (planned) — CPU tests for `formulation/`.

## Notes, skills, submission

- `agent-docs/project/history.md` — running log and current state; read first.
- `agent-docs/project/architecture.md` — this map.
- `agent-docs/project/brief.md` — project brief.
- `agent-docs/project/memory.md` — durable facts and preferences.
- `agent-docs/project/backlog.md` — open work items.
- `skills/update/SKILL.md` — the `/update` skill (refreshes history.md and this map).
- `competition/submission.yaml` — submission manifest.
- `competition/SUBMISSION.md` — one-page submission description.

## Data storage

- One DuckDB file, `formulation.duckdb`, at `$FORMULATION_DATA_ROOT` (scratch dir on a large disk, outside the repo). No data, checkpoints or files over 10 MB in git.
- Datasets and eval benchmarks go to HuggingFace dataset repos, private until Mukund says to publish.
- Schemas `milp`, `cp`, `maxsat`, each with three tables:
  - `problems` — problem_id, family, source (generated / optmath / or_instruct / text2zinc), description, split.
  - `instances` — instance_id, problem_id, data (JSON), true_optimum.
  - `candidates` — candidate_id, problem_id, code, model, passed, failure_reason, tokens_in, tokens_out, cost_usd.
- A problem stated in several paradigms keeps one problem_id across schemas.
- Candidate format: `<PARADIGM>MILP|CP|MAXSAT</PARADIGM><MODEL>def solve(data): ...</MODEL>`, returning `{"objective", "solution"}`.
- Solvers: MILP HiGHS/SCIP, CP OR-Tools CP-SAT, MaxSAT PySAT RC2.
- Pass: runs in the sandbox within its timeout, `solve.py` says feasible, and objective == true_optimum on all K=5 instances. A timeout is unverified, not failed.
- Splits by problem_id; about 300 held-out eval problems.
- Eval-only externals (never trained on; training deduped against them): IndustryOR, Mamo-Complex, OptMATH-Bench, CP-Bench, MaxSAT 300-instance set.
- Training externals: OR-Instruct-3K, OptMATH-Train sample (MILP), Text2Zinc (CP).
- Constraint: the judged eval runs in the stock Halo image, which has only scipy (HiGHS via `scipy.optimize.milp`), no OR-Tools or PySAT.
