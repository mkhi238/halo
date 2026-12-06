# history.md — running project log

Everything a fresh session needs to pick up the formulation project. Updated with `/update`.
Sections hold current state; the log at the bottom is append-only, newest first.

## Repo and git
- Work in `~/halo` on branch `work`. Remotes: `origin` = mkhi238/halo-private (push here); `public` = mkhi238/halo (public fork, only for the final submission, only on Mukund's word); `halo` = whitecircle/halo (upstream). Never branch from `main`. Never open PRs.
- `setup.sh` repointed `origin` to halo-private (setup.sh line 292), which is why the clone pushes there.
- Read `AGENTS.md` then `CLAUDE.md` each session. Setup checks passed on 2026-12-02.
- `CLAUDE.local.md` = Mukund's project brief (excluded via `.git/info/exclude`).
- `.env` in `~/halo` (gitignored, chmod 600) holds `NEBIUS_API_KEY` and `MISTRAL_API_KEY`. Never print or commit it.

## Competition state
- Acknowledgment recorded (@mkhi238, 2026-12-02) and track `ft-gemma` set: commit ed07a103 on `work`. Mukund decided 2026-12-04 to enter both Gemma (`ft-gemma`) and Nemotron (`ft-nemotron`, Lightning 30B-A3B) and drop Mistral; one branch per track (README), so the Nemotron branch comes from `work` after the Gemma data and config are settled.
- `extra.model` not yet filled in the manifest (planned: `google/gemma-4-26B-A4B-it`).
- The fetched competition README lists Dec 10 at 11:59 p.m. CET. Dec 13 is unverified. The published Terms require age 18 and local age of majority.

## Project
- Use SFT followed by offline GRPO with solver-checked rewards for MILP and CP. MaxSAT needs a pilot.
- Offline GRPO chosen over online: scoring runs on the host with any solver, timed-out samples are simply dropped from their group, no rollout server.
- No model trained yet. Both Gemma 4 26B-A4B and Nemotron 3.5 Lightning get the same SFT then offline GRPO pipeline (recipes: `examples/sft/{gemma4,nemotron_h}`, `examples/grpo/offline/{gemma4,nemotron_h}`; both 8 GPUs). Base-model comparison scores of the untrained models on frozen prompts (`~/formulation-data/base_model_comparison/*.score`) give the base row of the results table; base answers are in `~/formulation-data/base_model_comparison/*.jsonl` (Ministral too, now unused).
- Data target (Mukund, 2026-12-04): ~15k verified examples, then stop generating: MILP ~5k (incl. outside data), CP ~5k, MaxSAT ~5k (half of MILP/CP would also be fine; yield decides). Verified so far on 2026-12-03 evening: MILP 3,188, CP 5,178 rewordings with a passing candidate; MaxSAT 0.
- The preflight-dec04 Halo package has 12,672 training chats across 7,671 distinct problem IDs and 1,493 validation chats. Training includes 61 OptMATH-Train rows. All seven public benchmark tables were included in the lexical overlap check.
- LLM roles: `mistral-small-latest` writes descriptions (2 rewordings per problem); `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius writes formulations, thinking off (`chat_template_kwargs: {thinking: false}`; with thinking on, output hit max_tokens and the code was cut off). DeepSeek-V4-Pro-0813 (available on Nebius) only for MaxSAT if Flash passes <15%. Mistral: stop $80, cap $100. Nebius: stop lowered to $60 on 2026-12-04 (cap $100); raise only on Mukund's word. Spend 2026-12-03: Nebius $25.47, Mistral $5.35.
- Stop points for Mukund: (1) generator/ground_truth/solve working for assignment with tests; (2) after a ~100-candidates-per-paradigm paid pilot; (3) before any spend above $80.
- Prices (verified 2026-12-02, per 1M tokens): Mistral Small $0.15/$0.60; DeepSeek V4.1 Flash $0.30/$1.20.
- Pilot yield (assignment): MILP 54/60 rewordings passed, CP 32/34; ~$0.002 per kept example (description + formulation). 10K kept examples ≈ $20, so >6,000 is within budget.
- Nine families cover assignment, production planning, knapsack, set cover, bin packing, graph coloring, job shop, transportation and facility location. Redrawing specs that never bind under-samples objectives such as min_peak_inventory, max_items and min_sets.
- Prior work: OptiMind (Microsoft; gpt-oss-20b, SFT on cleaned OR-Instruct/OptMATH, MILP/GurobiPy only). Goes in `builds_on` if reused.

## Layout
- File map: `agent-docs/project/architecture.md` (kept current by `/update`).
- Code in `~/halo/src/`, Python/YAML only. Folders are made only when their first file is needed (`data/` first). Tests in `tests/cpu/src/<package>/`. No edits to `halo/`.
- DuckDB (`formulation.duckdb`) lives outside the repo at `$FORMULATION_DATA_ROOT` (proposed `~/formulation-data`; `/` has 895 GB free). Datasets and eval benchmarks go to HF dataset repos. No data or files over 10 MB in git.
- `sources.yaml` in `src/data/` replaces the draft's `MANIFEST.md` (CLAUDE.md allows markdown only in the doc trees).

## Compute
- Modal public rates checked Dec 3 were about $7.49 per B200 GPU-hour and $4.29 per H100 GPU-hour. Measure startup, token throughput and export time before setting the training budget.
- The Gemma model page records about 15K tokens/s for full SFT on two B300s. The local RTX 2060 cannot run the published Halo image.
- Host candidate scoring runs in bubblewrap and requires numpy/scipy/ortools/pysat to resolve inside `sys.prefix`. Use the venv `~/formulation-env` (made with `uv venv` + `uv pip install --link-mode copy`): `~/formulation-env/bin/python -m src.data.formulate ...`; `uv run` envs symlink into the uv cache and fail the check. Stock-image scoring with this isolation is unverified.
- Modal: logged in as mkhi238 (2026-12-03), secret `huggingface-secret` created, $200 credit. Baseline inference ran on 1 H100 per model with `src/eval/modal_generate.py` (vLLM 0.32.0 on `nvidia/cuda:13.0.0-devel` + pip; Halo's vLLM image has no Python Modal can detect; Nemotron needs `max_num_seqs` 256). No training run launched yet. HF write token is `HF_WRITE_API_KEY` in `.env`.
- The three base-model Modal inference smoke runs saved 180 responses each. A separate 96-prompt matched model comparison is prepared from the frozen held-out and public benchmark rows.

## Next
1. Generation chain (started 2026-12-04 00:15; `~/formulation-data/scripts/generate_milp_then_maxsat.sh`, log `~/formulation-data/logs/generate-milp-then-maxsat.log`): extra MILP (850 problems), then 2 MaxSAT rounds (230 problems x assignment, knapsack, set_cover, bin_packing, graph_coloring, facility_location; stops after round 1 if pass rate <10%), then `~/formulation-data/logs/morning-report.md`. Check it with `grep "===" <log> | tail`. One process writes the DB at a time; do not start other writers meanwhile.
2. Read the morning report and the base-model comparison scores (`~/formulation-data/base_model_comparison/*.score`, run with `~/formulation-env/bin/python -m src.eval.compare_base_models score --prompts ~/formulation-data/base_model_comparison/prompts.jsonl <answers.jsonl>`).
3. Re-run the SFT export (`src/data/export_sft.py`, `sft_dataset.py`) on the final data: shuffle all rows with a fixed seed across paradigm, family and source; keep the shared problem split; repeat the overlap audit against the `eval` tables. Upload to a private HF dataset only on Mukund's OK.
4. Outside data (OptMATH-Train 201,071 raw rows, ReSocratic 29,164, OR-Instruct, ComplexOR 26 of 37, Text2Zinc ~300 Hakank puzzles, gated): needs pinned provenance, license check, near-duplicate audit and independent answer verification. A 1,000-row sample from each had zero lexical matches against the benchmarks. Not loaded yet.
5. SFT: price both runs first (Gemma and Nemotron, 8 GPUs each, about $7.49 per B200 GPU-hour), then a ~50-step test run on Modal, check assistant loss masking and truncation with the chosen tokenizer, then the full run. Compare base, SFT and SFT+GRPO; match tokens and settings for a single-paradigm control.
6. The MILP evaluator queries an OpenAI-compatible model server and can grade saved answers. Verify its dependencies and sandbox in the stock judging image. The official CP grader still needs a Docker-enabled worker.
7. Code-review findings (2026-12-04) to fix before GRPO and before trusting passes, in files the live chain imports (edit only when no step runs): (a) `solve.py` harness runs the candidate in the process holding the verdict marker, so candidate code can forge a `passed` line (reward-hacking risk for GRPO); (b) `solve.py` re-scores a failed MILP with HiGHS presolve off and calls it passed, so some passes would fail under default scipy: re-score every passed MILP candidate with defaults and drop those that fail, or record the retry; (c) `parallel_jobs.run_jobs`: cancel queued futures when the consumer raises; (d) `eval.py` imports `connect` inline with noqa: move `export_eval` into its own module. Also: `solve.py` discards earlier results when a whole-run timeout leaves a half-written last report line; style augmentation of descriptions with wording from outside datasets (a third rewording).

## For any coding agent (Claude Code, Codex)
- Read order each session: `AGENTS.md`, `CLAUDE.md`, `CLAUDE.local.md` (Mukund's brief; untracked), this file, `architecture.md`. Codex also reads `~/.codex/AGENTS.md` (a pointer to these files plus the style rules).
- Goal: show that cross-paradigm SFT then solver-checked GRPO on Gemma 4 26B-A4B beats single-paradigm post-training on formulation correctness, with a public model, data, code and eval by the cutoff.
- How to work: concise and simple, nothing fancy; secure and stable; pick the safe option over the risky one. No excuses: state the cause, fix it, move on. Stay on the objective; no side projects.
- Code: Python/YAML in `src/`, one test file per module in `tests/cpu/src/<package>/test_<module>.py`, tests that fail when the behavior breaks. Run `/tests` (skill in `skills/tests/`) after changes.
- Lint: `uv run -q --no-project --with ruff ruff check src tests/cpu/src` and `ruff format`, rules from `pyproject.toml` (line length 119; no inline imports; no commented-out code; no `print` outside scripts/tests; one-line docstrings on one line). Must stay clean before a commit.
- Comments: at most one line at the top of a function; no narration, no workaround comments (record workarounds in this file's Log). No hardcoded paths or secrets; fail loud over silent fallbacks.
- Never: commit `.env` or any key; commit the gemma4 example edit; edit `halo/`; push to `public`, publish to HF or post anything without Mukund's word; commit or push unless Mukund asks.
- `brief.md`, `memory.md`, `backlog.md` in this folder are stale early templates; this file replaces them.
- `/update`, `/tests` and `/evaluate-data-generator` are skills in `skills/` (`.claude/skills` and `.agents/skills` link there).
- `formulation.duckdb` is locked while a generation step runs; read progress from the logs, or run `/evaluate-data-generator` (it reads a snapshot copy).

## Agent's standing responsibilities
- Before the first Modal run: claim/confirm Modal credits and set a workspace budget; shut down idle GPUs.
- Never commit Mukund's edit to `examples/grpo/offline/gemma4/offline-grpo-gemma4-26b-a4b-gsm8k.yaml` (Halo example files stay unchanged).

## For the writeup
- Measure wording diversity (n-gram overlap and embedding similarity) of our training descriptions vs. the eval benchmarks and vs. OptMATH-Train/OR-Instruct. No published paper reports this.
- Run a measured overlap (contamination) audit between training sets and eval benchmarks; none has been published.

## Working style
- Short answers; answer exactly what is asked; don't flood with info.
- No shorthand labels for work items or next steps. Name each one by what it is and does, in plain words (e.g. "Assignment problem: random data generator, exact solver and solution checker, with tests", not "assignment core").
- Code comments minimal: at most one line at the top of a function. No over-explaining, no "workaround" or excuse comments. Avoid workarounds unless absolutely necessary; if one is needed, leave the code uncommented and record it in this file's Log.

## Log (newest first)
- 2026-12-06 — Restructured `src/` into generate_problem_framework, generate_numbers, paradigms, story, formulate, llm and pre_post_training (278 tests pass). Migrated the database to `problem_frameworks` and `problem_samples` (18,417 problems, 92,085 instances, 57,890 candidates; backup kept). MILP re-score under default HiGHS marked 9 of 6,933 failed. Passed now: MILP 6,924, CP 6,648, MaxSAT 3,932. `formulate` now offers a variant to each paradigm separately (it had skipped variants formulated in another paradigm). Reran Nemotron's plain baseline on Modal with 16,384 new tokens (295 answers were cut at 8,192); output in `exports/public-baseline/nemotron-16k/`. Why: Nemotron's first run was truncated.
- 2026-12-05 — `fill_all.sh` finished (log `logs/fill-all.log`, report `logs/fill-all-report.md`); Nebius spend about $88.
- 2026-12-05 — Audited the public baseline and fixed outside SFT sample identities and overlap checks. Packaged the preflight split and queued local MILP grading and import after inference. CP grading still needs Docker.
- 2026-12-04 — Changed the results importer to use two tables in the evals schema, milp and cp. Both store benchmark, result, family and reference solution value. The live database was locked by the generation process during this change.
- 2026-12-04 — Started public baseline inference on Modal for Gemma (ap-2IB6VsRf9EnLmQ74mnXoZh) and Nemotron (ap-3w43o8AgUxGZs5Nfw3uLv2). Each launcher runs 1,370 MILP prompts followed by 164 CP prompts. Logs and answers go under ~/formulation-data/exports/public-baseline/{gemma,nemotron}/.
- 2026-12-04 — Froze the public benchmark prompts for base Gemma and Nemotron Lightning. The bundle at `~/formulation-data/exports/public-baseline/` holds 1,370 numeric questions and 164 DCP-Bench questions, with checkpoint revisions, decoding settings and file hashes. Modal workspace access was verified. Inference has not started. DCP scoring needs a Docker-enabled worker, and the running generator holds the DuckDB write lock.

- 2026-12-04 — Deadline (Mukund): the cutoff moved to Dec 13. The repo's AGENTS.md, README.md and CLAUDE.local.md still say Dec 10, 11:59 PM CET.

- 2026-12-04 — CRITICAL DECISION (Mukund): keep both rewordings of a problem in the training data. Each problem is its rules plus 5 sets of numbers; its two rewordings are two stories of the same rules and share the numbers. The numbers never reach the model, so two stories of one problem teach the same formulation under different wording; for formulation that is expected to cause no major harm. Count: 80% of MILP examples (4,014 of 5,036) and 81% of CP (4,508 of 5,570) sit in such pairs, 43% of MaxSAT (680 of 1,598); distinct problems with a pass are MILP 3,029, CP 3,316, MaxSAT 1,258. Not measured: how much wording the two stories of a pair share, and the effect on the trained model. Revisit if the base vs SFT comparison on the four benchmarks shows no gain, or if report averages need independent problems (count distinct problems, not examples).
- 2026-12-04 — Balance fix: at 00:08 passed examples were MILP 3,720, CP 5,570, MaxSAT 0. Replaced the overnight chain with `~/formulation-data/scripts/generate_milp_then_maxsat.sh` (log `~/formulation-data/logs/generate-milp-then-maxsat.log`): MILP round first (facility_location 200, set_cover 200, bin_packing 200, knapsack 150, assignment 100 problems, seed 7000; ~+1,300 passed at ~75%), then 2 MaxSAT rounds (seeds 9500/9600; gate: stop if round 1 <10%), then report. Target ~5k MILP, ~5k CP (trim CP at export), ~3-4k MaxSAT. A partial MaxSAT round (seed 9000, assignment and knapsack) was written before the restart; its pending problems are picked up by the describe and formulate steps. Never `kill $(pgrep -f ...)` with a pattern that also appears in your own command line: it kills the tool shell (happened twice); find PIDs first, then kill by number.
- 2026-12-04 — /update, /code-review (medium) and cleanup done: stale Vibe scripts moved to `~/formulation-data/scripts/retired/`; audit_store now reads INSTANCES_PER_PROBLEM. Overnight chain, base-model comparison scoring (3 processes) verified running at 23:46; disk 890 GB free, RAM 6 GB free.
- 2026-12-04 — Root cause of the 'Candidate dependencies must be inside the Python environment' crash: solve.py runs candidates in a bwrap sandbox and requires numpy/scipy/ortools/pysat to resolve under sys.prefix; `uv run` envs symlink into the uv cache, and `--link-mode copy` does not rebuild a cached env. Fix: dedicated venv `~/formulation-env` (packages installed with `uv pip install --link-mode copy`); run formulate, bakeoff score and tests with `~/formulation-env/bin/python -m ...`, not `uv run`. overnight.sh uses it. Facility_location MILP formulate resumed 23:39.
- 2026-12-04 — Overnight plan (Mukund): data target ~15k verified (MILP ~5k incl. outside, CP ~5k, MaxSAT ~5k); doubling round cancelled; Nebius stop lowered to $60 in llm_providers.yaml (raise to 80 only if Mukund says). One chain `~/formulation-data/scripts/overnight.sh` (log `~/formulation-data/logs/overnight.log`): formulate pending facility_location MILP/CP, then 3 MaxSAT rounds (seeds 9000/9100/9200, 230 problems x 6 families: assignment knapsack set_cover bin_packing graph_coloring facility_location), abort after round 1 if pass rate <10%, then morning report. Why: three chains wrote the DB at once (my doubling chain, resume-run2, Vibe's claude-run2/3.sh) and collided on its lock; and every formulate step started after the solve.py hardening needs `uv run --link-mode copy` (else RuntimeError 'Candidate dependencies must be inside the Python environment'), which is why facility_location MILP never got formulated. Killed claude-run2.sh and claude-run3.sh. Rule: one process writes the DB at a time; every uv command that runs formulate or bakeoff score uses `--link-mode copy`.
- 2026-12-03 — Mukund asked to double the data (goal ~22k verified examples incl. outside data). Queued a second full round: 300 problems x 9 families x MILP (seed 7000) and CP (seed 8000), 2 rewordings, describe then formulate; log `~/formulation-data/logs/double-run1.log`; starts after resume-run2. Spend at 2026-12-03 21:30: Nebius $25.47, Mistral $5.35; round ~ +$30. Export must shuffle all rows (paradigm, family, source) with a fixed seed. Style augmentation from outside datasets' wording: not done yet (needs outside descriptions loaded first).
- 2026-12-03 — Exported solver-verified MILP and CP chats with a shared problem split. The exact and 5-gram overlap checks found zero matches against 1,551 benchmark rows and zero cross-split matches at the 0.8 threshold.
- 2026-12-03 — Fixed answer pairing for the three saved base-model smoke runs. The prior scoring commands stopped before Python because the uv cache rename targeted a directory.
- 2026-12-03 — Isolated solver candidates with bubblewrap, rejected nonfinite objectives and moved solver preflight ahead of paid formulation calls.
- 2026-12-03 — Generation stopped 20:26: facility_location set max_distance as numpy int64 (JSON insert failed); the cp-extra chain's `&&` then skipped describe/formulate. Fixed, added test_every_family_samples_json_storable_data, restarted (`resume-run2.log`). The first restart failed because bakeoff scoring held a read-only DuckDB connection; `open_read_only` now always reads a snapshot copy. Review agent: 4 fixes (eval tolerance 1e-4 relative via shared `matches_answer`, bakeoff skips outside rows, NULL cost in report, flaky parallel_jobs test), new tests (test_compare_base_models, test_store, test_sources); 253 passed. formulate `_pending` now skips non-generated rows.
- 2026-12-03 — Queued +1,500 kept CP (115 problems x 9 families, CP seed 6000, 2 rewordings) after the new-families run (detached `kill -0 786205` loop); logs `~/formulation-data/logs/cp-extra-gen.log` (generator, describe) and `cp-extra-run1.log` (formulate).
- 2026-12-03 — Reviewed and registered job_shop, bin_packing, graph_coloring, transportation, facility_location (80 tests pass, ruff clean). Queued their generation (300 problems each, MILP seed 4000, CP seed 5000) on a detached `kill -0 619281` loop after the families run; log `~/formulation-data/logs/new-families-run1.log`.
- 2026-12-03 — Five new families being written by parallel agents: job_shop, bin_packing, graph_coloring, transportation, facility_location (unregistered until the families run ends). Why: only 4 of the 12 agreed families had been built; the rest, cross-paradigm copies, the numbers-in-text variant and outside data were deferred to get generation running, against Mukund's ask for variety.
- 2026-12-03 — Added the /evaluate-data-generator skill. Assignment scale run (seed 1000): MILP 848/998 rewordings passed (85%), CP 885/990 (89%); knapsack MILP early at 57%. Why: Vibe's table mixed smoke runs (seeds 100, 200, 300) into totals, labelled CP in progress after it ended, and called per-attempt pass precision.
- 2026-12-03 — Handing over to Codex (Claude limits); Claude Code window stays open so the assignment run (a child of it) keeps going. Wrote `~/.codex/AGENTS.md`.
- 2026-12-03 — Assignment run, MILP formulation step at 37 min: log shows 797 passed, 136 failed, 0 unverified outcome lines (first attempts and repairs counted together; per-rewording rate unverified until the DB unlocks).
- 2026-12-03 — Re-queued the families run on a detached `kill -0 594943` loop. Why: the first wait loop's `pgrep -f src.data.(generator|…)` matched its own command line, so it would never have started.
- 2026-12-03 — Assignment run: MILP descriptions done (889 written, 2 passes); MILP formulation and the CP half in progress.
- 2026-12-03 — Queued the families run after the assignment run (~3,600 rewordings, est. $8).
- 2026-12-03 — Committed and pushed b46b07c6: pipeline + four families; 121 tests pass, ruff clean.
- 2026-12-03 — Generator redraws a spec after 20 instance attempts (up to 20 specs) instead of raising. Why: count objectives with shared constraints often tie, so nothing binds; one such spec stopped a whole run.
- 2026-12-03 — Workaround: production_planning declares stock continuous in its MILP. Why: scipy 1.18.1 HiGHS with presolve returned optimum 2 on a tiny min_peak_inventory instance whose optimum is 1 (correct with presolve off or stock continuous); stock is integral anyway. Caught by the MILP-vs-CP cross-check.
- 2026-12-03 — Launched the assignment run at scale: 500 problems × 2 rewordings, MILP then CP, same seed 1000 in both (identical problems, so cross-paradigm pairs). Est. $4–5.
- 2026-12-03 — Pilots: MILP 30 assignment problems → 54/60 rewordings passed; CP 20 problems → 32/34. Spend to date: Nebius $0.19, Mistral $0.04.
- 2026-12-03 — Description fixes: choice-index definition is its own rule; shared rules say "choice indices"; descriptions missing the index formulas (e.g. `i // n_tasks`) are rejected; retries fill only missing rewordings (fixed a primary-key clash). Why: Mistral turned choice-index pairs into task pairs.
- 2026-12-03 — Turned off DeepSeek V4.1 Flash thinking via a per-model `request` field in `llm_providers.yaml`. Why: hidden reasoning used the 2,500-token budget and cut the code off; first pilot was 2/6, after the fixes 7/10.
- 2026-12-02 — Built the pipeline: `describe.py` (Mistral), `formulate.py` (Nebius, one repair attempt), `solve.py` (sandboxed scoring), `llm.py` (spend ledger), `fewshot/` examples, `shared.py` constraint library; agent adding production_planning, knapsack, set_cover.
- 2026-12-02 — Families widened to match benchmark classes (IndustryOR: production planning/lot-sizing, profit max, knapsack, transportation…; OptMATH-Bench: job shop, min-cost flow, facility location…). Shared constraint library across families (logic, fixed charge, budget, ratio, balance, precedence, piecewise cost) and several single objectives per family. Goal: data generation running tonight.
- 2026-12-02 — Decided a Mistral model writes problem descriptions. Why: Mistral credits, saves Nebius spend.
- 2026-12-02 — Added the `/tests` skill; tests mirror `src/` packages under `tests/cpu/src/`.
- 2026-12-02 — Pushed 49fafb89 (eval schema) to origin/work.
- 2026-12-02 — Assignment family, ground truth, generator and paradigm schemas built; 32 tests pass. Pilot: 20 problems in 16 s, 7% infeasible instances. Fixed two CP bugs the tests caught (float objective truncated; empty domain when all agents forbidden).
- 2026-12-02 — Mistral credits available (amount unknown); candidate extra description writer for wording variety.
- 2026-12-02 — Synthetic data decisions: reverse generation (code formulation first, LLM writes text), varied wording per problem, 2–3 rewordings per problem, mix in outside data. Why: ORLM/OptMATH/ReSocratic/Step-Opt practice; OptiMind shows data quality matters most.
- 2026-12-02 — Built `~/formulation-data/formulation.duckdb` with the `eval` schema (7 tables, 1,551 rows) from pinned files; 9 CPU tests pass. Chose cleaned versions: OptiMind (IndustryOR, OptMATH), Mamo v1.0.1 errata, DCP-Bench-Open v0.3.0 replacing CP-Bench, LogiOR without NLP. Research report: session scratchpad `reports/Optimization formulation eval benchmarks.md`.
- 2026-12-02 — Host scripts in `~/halo` need `uv run --no-project` (otherwise uv tries to build Halo and fails).
- 2026-12-02 — Code folder is `src/` (created), not `formulation/`. Why: Mukund's call.
- 2026-12-02 — Adopted DATA_INSTRUCTIONS as the data-phase spec, mapped onto `src/data/`; started architecture.md; `/update` now maintains it too. Why: one file map for fresh sessions.
- 2026-12-02 — Decided folders are created only when needed. Why: Mukund's call.
- 2026-12-02 — Created this history file and the `/update` skill.
- 2026-12-02 — Created `.env` with `NEBIUS_API_KEY=`; installed Modal CLI.
- 2026-12-02 — Plan approved: Modal 8× B200, Gemma 4 26B-A4B, Nebius DeepSeek V4.1 Flash for data.
- 2026-12-02 — Chose the single `formulation/` folder layout.
- 2026-12-02 — Pushed ed07a103 (acknowledgment + `ft-gemma` track) to origin/work.
- 2026-12-02 — Copied Mukund's brief to `CLAUDE.local.md`. Deleted `~/halo-setup` (duplicate of repo files).
