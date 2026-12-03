# Architecture

Map of the formulation project: post-train `google/gemma-4-26B-A4B-it` (track ft-gemma) with SFT then offline GRPO to write MILP, CP and MaxSAT formulations that solvers check. One line per entry; `(planned)` marks a file not yet written.

## Code

All project code lives in `src/` (Python and YAML only); nothing in `halo/` is edited.

- `src/data/` — the data phase: builds and stores data, trains nothing.
  - `families/` — one module per problem family; `base.py` is the abstract family (sample, MILP and CP reference models, brute force, checker) plus the Result/Instance/Problem types; `assignment.py` is generalized assignment with optional capacity, max_tasks, conflicts, together, forbidden. `__init__.py` holds the `FAMILIES` registry.
  - `generator.py` — samples a problem (active constraints + 5 solved instances, ~10% infeasible, every constraint binding) and writes it to a paradigm schema (`python -m src.data.generator --family assignment --paradigm milp --count N --seed S`).
  - `ground_truth.py` — exact result of an instance; MILP and CP reference models must agree, brute force where small, and the checker must accept the reference solution.
  - `problem_store.py` — creates the `milp`/`cp`/`maxsat` schemas and writes generated problems and instances.
  - `solve.py` (planned) — runs a candidate formulation in a sandbox and scores it with the family checker.
  - `nebius.py` (planned) — Nebius Token Factory calls for formulations, retries, cost ledger, hard $ cap.
  - `mistral.py` (planned) — Mistral calls for problem descriptions, with the same ledger.
  - `store.py` — data root (`$FORMULATION_DATA_ROOT`, default `~/formulation-data`) and the DuckDB connection.
  - `sources.py` — reads `sources.yaml`; downloads each file to `<data root>/raw/<name>/` and checks its sha256.
  - `eval_benchmarks.py` — parses the eval benchmarks and loads the `eval` schema (`python -m src.data.eval_benchmarks`).
  - `hub.py` (planned) — push our datasets to HF dataset repos.
  - `external.py` (planned) — convert and re-verify external datasets; keep an item only if our solve matches its stated answer.
  - `export.py` (planned) — sample the final train/eval mix from the database.
  - `sources.yaml` — every external file: pinned URL, sha256, version, license, download date, expected row count.
- `src/models/`, `src/eval/` — empty for now; other folders are created only when needed.
- `tests/cpu/src/` — CPU tests for `src/`, one folder per package (run on the host with `/tests`).
  - `data/test_eval_benchmarks.py` — tests for `store.py`, `sources.py` and `eval_benchmarks.py`.
  - `data/test_ground_truth.py`, `data/test_generator.py`, `data/test_problem_store.py` — tests for those modules.
  - `data/families/test_assignment.py` — checker per constraint; MILP = CP = brute force on every constraint subset.

## Notes, skills, submission

- `agent-docs/project/history.md` — running log and current state; read first.
- `agent-docs/project/architecture.md` — this map.
- `agent-docs/project/brief.md` — project brief.
- `agent-docs/project/memory.md` — durable facts and preferences.
- `agent-docs/project/backlog.md` — open work items.
- `skills/update/SKILL.md` — the `/update` skill (refreshes history.md and this map).
- `skills/tests/SKILL.md` — the `/tests` skill (runs `tests/cpu/src/`, all or one part).
- `competition/submission.yaml` — submission manifest.
- `competition/SUBMISSION.md` — one-page submission description.

## Data storage

- `eval` schema (built 2026-12-02, 1,551 rows): `industryor` 99, `mamo_complexlp` 197, `optmath_bench` 128, `logior` 76 (no NLP), `dcp_bench_open` 164, plus sanity checks `nl4opt` 245 (17 with no answer) and `mamo_easylp` 642. Columns: problem_id, source_row, description, answer, problem_type, description_sha256, raw; `dcp_bench_open` adds model, instances, example_instance, example_solution, decision_variables.
- One DuckDB file, `formulation.duckdb`, at `$FORMULATION_DATA_ROOT` (scratch dir on a large disk, outside the repo). No data, checkpoints or files over 10 MB in git.
- Datasets and eval benchmarks go to HuggingFace dataset repos, private until Mukund says to publish.
- Schemas `milp`, `cp`, `maxsat`, each with three tables:
  - `problems` — problem_id, family, constraints (active optional constraints), source, description (NULL until written), split.
  - `instances` — instance_id, problem_id, data (JSON), status (optimal/infeasible), true_optimum, reference_solution.
  - `candidates` — candidate_id, problem_id, code, model, passed, failure_reason, tokens_in, tokens_out, cost_usd.
- A problem stated in several paradigms keeps one problem_id across schemas.
- Candidate format: `<PARADIGM>MILP|CP|MAXSAT</PARADIGM><MODEL>def solve(data): ...</MODEL>`, returning `{"objective", "solution"}`.
- Solvers: MILP HiGHS/SCIP, CP OR-Tools CP-SAT, MaxSAT PySAT RC2.
- Pass: runs in the sandbox within its timeout, `solve.py` says feasible, and objective == true_optimum on all K=5 instances. A timeout is unverified, not failed.
- Splits by problem_id; about 300 held-out eval problems.
- Eval-only (never trained on; training deduped against them): the `eval` schema above. MaxSAT has no public eval yet.
- Training externals: OptMATH-Train sample, ComplexOR minus its 11 DCP-Bench-Open items (MILP); Text2Zinc Hakank rows not in DCP-Bench-Open (CP, gated). MILP-Evolve as a problem-type source.
- Constraint: the judged eval runs in the stock Halo image, which has only scipy (HiGHS via `scipy.optimize.milp`), no OR-Tools or PySAT.
