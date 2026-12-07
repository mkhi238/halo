# Architecture

Map of the formulation project: post-train a language model with SFT then offline GRPO to write solver-checked formulations. One line per entry; `(planned)` marks a file not yet written.

## Code

All project code lives in `src/` (Python and YAML only); nothing in `halo/` is edited. `src/posttraining/` holds the SFT and GRPO code.

- `src/data/` — the data phase: builds and stores data, trains nothing. Pipeline: framework → numbers → story → formulation → scoring.
  - `generate_problem_framework/` — step 1: picks a family (weights), one objective (uniform) and 1-5 constraints. `families.json` holds every family's objectives, constraints (name, plain meaning, data keys), weight, paradigms and `family_id`; `family_catalog.py` loads it; `problem_types.py` has Spec, Instance, Result, Problem; `generate_problem_framework.py` has `sample_family` and `sample_spec`.
  - `generate_numbers/` — step 2: one module per family (assignment, production_planning, knapsack, set_cover, job_shop, bin_packing, graph_coloring, transportation, facility_location) that only draws numbers; `choice_constraints.py` holds the shared choice constraints; `generate_numbers.py` draws 5 instances per framework, solves them and writes the problem (`python -m src.data.generate_numbers.generate_numbers --count N --seed S [--family F]`).
  - `paradigms/` — `milp.py` (HiGHS), `cp.py` (CP-SAT), `brute_force.py`, `checker.py`: each only solves or checks; `ground_truth.py` requires MILP and CP to agree, brute force where small, checker to accept; `solver_status.py` holds the statuses.
  - `problem_frameworks/problem_store.py` — schema `problem_frameworks` (problems, instances) and `write_problem`.
  - `problem_samples/` — schema `problem_samples` (descriptions, candidates) in `sample_store.py`; `sample_ids.py` makes sample and shared problem-group ids.
  - `story/describe.py` — Mistral writes each problem's description (setting, style); rejects ones missing a backticked data key.
  - `formulate/` — `formulate.py` (DeepSeek on Nebius writes `solve(data)` per paradigm, few-shot from `fewshot/`, one repair attempt; only variants with no candidate in that paradigm are pending), `score_candidate.py` (bubblewrap sandbox, 20 s per instance, passed / failed / unverified), `response_format.py` (answer parsing).
  - `llm/` — `llm.py` (OpenAI-compatible calls, `spend.calls` ledger, per-provider stop and cap), `llm_providers.yaml`, `llm_job_pool.py` (thread pool for the paid jobs).
  - `generation/` — `fill_quota.py` (generate until each family has its quota), `outside_problems.py` (OptMATH-Train rows kept when generated code reproduces the stated optimum).
  - `maintenance/` — `evaluate_data_generator.py` (read-only report), `check_database.py` (row counts and references), `rescore_milp.py` (re-score passed MILP candidates).
  - `store.py` — data root (`$FORMULATION_DATA_ROOT`, default `~/formulation-data`), the DuckDB connection and `open_read_only` (a snapshot that holds no lock).
  - `hub.py` (planned) — push datasets to HF dataset repos. `external.py` (planned) — re-verify external datasets.
- `src/posttraining/` — `data/export_sft.py` (assigns each problem to train 70% / grpo 20% / eval 10% by a hash of its id, `--assign-splits` stores it; writes `train_sft.jsonl`, `eval_sft.jsonl` (validation: a hashed 10% of train problems), `heldout.jsonl`, `grpo.jsonl` and `audit.json`), `data/rewrite_rows.py` (copies an export with MILP objectives no longer rounded and half the problems' numbers in the question, each rewrite re-verified; `--limit` for a pilot), `data/inline_numbers.py` (puts one instance's numbers into a row's question and code), `data/build_sft_dataset.py` (packages the SFT files as the train/test folder Halo reads), `sft/run.py` (Modal launcher through whitehalo: `--model gemma|nemotron`, `--run-name` for the checkpoint folder, `--settings "key=value,..."` to override any config field; 8× B200), `sft/compare_losses.py` (train vs eval loss per eval step from a run log; names the best checkpoint), `sft/gemma/` and `sft/nemotron/` (full-SFT YAML configs: eval every 10 steps, only the lowest-eval-loss checkpoint kept), `grpo/` (empty).
- `src/eval/` — `sources.py` and `sources.yaml` (pinned benchmark files), `benchmark_overlap.py` (exact and near-duplicate description index against the benchmarks), `eval_benchmarks.py` (loads the `eval` schema), `score_benchmarks.py` (scores benchmark objectives from a saved answer file), `compare_base_models.py`, `modal_generate.py` (vLLM on one Modal H100, 16,384 new tokens), `dcp_bench.py` (public CP prompts, official DCP grader), `results.py` (imports MILP grades into `evals.milp`, CP into `evals.cp`).
- `tests/cpu/src/` — CPU tests mirroring `src/`, one folder per package (`/tests` runs them); `data/families/test_<family>.py` checks each family's constraints, MILP = CP = brute force, and binding specs.

## Notes, skills, submission

- `agent-docs/project/history.md` — running log and current state; read first.
- `agent-docs/project/architecture.md` — this map.
- `agent-docs/project/brief.md`, `memory.md`, `backlog.md` — stale early templates, replaced by history.md.
- `~/formulation-env/` (outside the repo) — venv with copied packages; the only interpreter that passes the sandbox's dependency check.
- `~/formulation-data/scripts/overnight.sh`, `logs/`, `base_model_comparison/` (outside the repo) — the overnight generation chain, run logs, and the base-model base-model comparison prompts, answers and scores.
- `~/.codex/AGENTS.md` (outside the repo) — Codex's pointer to these notes and the style rules.
- `skills/update/SKILL.md` — the `/update` skill (refreshes history.md and this map).
- `skills/tests/SKILL.md` — the `/tests` skill (runs `tests/cpu/src/`, all or one part).
- `skills/evaluate-data-generator/` — the `/evaluate-data-generator` skill; it runs `src/data/maintenance/evaluate_data_generator.py` (read-only report per paradigm and run: yield, repair, failure kinds, cost; test `tests/cpu/src/data/maintenance/test_evaluate_data_generator.py`).
- `competition/submission.yaml` — submission manifest.
- `competition/SUBMISSION.md` — one-page submission description.

## Data storage

- Public baseline grades go in two tables, `evals.milp` and `evals.cp`. Each records the source benchmark, optional family, reference solution value, model response and grading result.

- `eval` schema (built 2026-12-02, 1,551 rows): `industryor` 99, `mamo_complexlp` 197, `optmath_bench` 128, `logior` 76 (no NLP), `dcp_bench_open` 164, plus sanity checks `nl4opt` 245 (17 with no answer) and `mamo_easylp` 642. Columns: problem_id, source_row, description, answer, problem_type, description_sha256, raw; `dcp_bench_open` adds model, instances, example_instance, example_solution, decision_variables.
- `spend` schema: `calls` (ts, provider, model, purpose, tokens_in, tokens_out, cost_usd, ok, error), one row per finished API call; provider spend is its sum.
- One DuckDB file, `formulation.duckdb`, at `$FORMULATION_DATA_ROOT` (scratch dir on a large disk, outside the repo). No data, checkpoints or files over 10 MB in git.
- Datasets and eval benchmarks go to HuggingFace dataset repos, private until Mukund says to publish.
- Schema `problem_frameworks`: `problems` (problem_id, family_id, family, objective, constraints JSON, source, split: train, grpo or eval) and `instances` (instance_id, problem_id, data JSON, status, true_optimum, reference_solution). family_id: jsp, ap, ppp, ikp, scp, bpp, gcp, tp, flp.
- Schema `problem_samples`: `descriptions` (problem_id, variant, setting, style, model, text, tokens, cost; one story serves every paradigm) and `candidates` (candidate_id, problem_id, variant, paradigm, attempt, model, code, outcome, failure_reason, tokens, cost; unique on problem_id, variant, paradigm, attempt).
- The old `milp`, `cp`, `maxsat` schemas were migrated on 2026-12-06 (backup `~/formulation-data/backups-pre-migration.duckdb`).
- Candidate format: `<PARADIGM>MILP|CP|MAXSAT</PARADIGM><MODEL>def solve(data): ...</MODEL>`, returning `{"status", "objective", "solution"}`.
- Generation logs: `<data root>/logs/`.
- Solvers: MILP HiGHS (scipy.optimize.milp), CP OR-Tools CP-SAT, MaxSAT PySAT RC2.
- Pass: runs in the sandbox within its timeout, `score_candidate.py` says feasible, and objective == true_optimum on all K=5 instances. A timeout is unverified, not failed.
- A sample ID combines paradigm, problem ID and wording variant. The shared problem ID keeps paired MILP and CP samples in one split. Synthetic test candidates run on five stored instances.
- Eval-only (never trained on; training deduped against them): the `eval` schema above. MaxSAT has no public eval yet.
- Training externals: OptMATH-Train sample, ComplexOR minus its 11 DCP-Bench-Open items (MILP); Text2Zinc Hakank rows not in DCP-Bench-Open (CP, gated). MILP-Evolve as a problem-type source.
- Constraint: the judged eval runs in the stock Halo image, which has only scipy (HiGHS via `scipy.optimize.milp`), no OR-Tools or PySAT.
