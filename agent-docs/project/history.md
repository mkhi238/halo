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
- Acknowledgment recorded (@mkhi238, 2026-12-02) and track `ft-gemma` set: commit ed07a103 on `work`.
- `extra.model` not yet filled in the manifest (planned: `google/gemma-4-26B-A4B-it`).
- Possible later: `ft-mistral` on its own branch from `work` (README: one branch per track).
- Cutoff: Dec 10, 11:59 PM CET. Publishing steps (public fork, HF, writeup, X post, `final_review`) only on Mukund's word.

## Project
- SFT → offline GRPO with solver-checked rewards, writing formulations in MILP, CP and MaxSAT.
- Offline GRPO chosen over online: scoring runs on the host with any solver, timed-out samples are simply dropped from their group, no rollout server.
- Trained model: `google/gemma-4-26B-A4B-it`.
- Data phase spec: Mukund's DATA_INSTRUCTIONS (summarized in `architecture.md`). Targets (kept, verified): 2,500 MILP, 2,500 CP, 1,000 MaxSAT. Planned split: MILP ~1,750 external + ~750 synthetic; CP ~300 external (Text2Zinc) + ~2,200 synthetic; MaxSAT 1,000 synthetic + ~100 held out for eval.
- LLM roles: `mistral-small-latest` writes descriptions (2 rewordings per problem); `deepseek-ai/DeepSeek-V4.1-Flash-1017` on Nebius writes formulations, thinking off (`chat_template_kwargs: {thinking: false}`; with thinking on, output hit max_tokens and the code was cut off). DeepSeek-V4-Pro-0813 (available on Nebius) only for MaxSAT if Flash passes <15%. Each provider: stop $80, cap $100.
- Stop points for Mukund: (1) generator/ground_truth/solve working for assignment with tests; (2) after a ~100-candidates-per-paradigm paid pilot; (3) before any spend above $80.
- Prices (verified 2026-12-02, per 1M tokens): Mistral Small $0.15/$0.60; DeepSeek V4.1 Flash $0.30/$1.20.
- Pilot yield (assignment): MILP 54/60 rewordings passed, CP 32/34; ~$0.002 per kept example (description + formulation). 10K kept examples ≈ $20, so >6,000 is within budget.
- Families: assignment (stable); production_planning, knapsack, set_cover written by an agent, still being fixed (production_planning and set_cover binding tests failing, MILP/CP disagreement under debug).
- Prior work: OptiMind (Microsoft; gpt-oss-20b, SFT on cleaned OR-Instruct/OptMATH, MILP/GurobiPy only). Goes in `builds_on` if reused.

## Layout
- File map: `agent-docs/project/architecture.md` (kept current by `/update`).
- Code in `~/halo/src/`, Python/YAML only. Folders are made only when their first file is needed (`data/` first). Tests in `tests/cpu/src/<package>/`. No edits to `halo/`.
- DuckDB (`formulation.duckdb`) lives outside the repo at `$FORMULATION_DATA_ROOT` (proposed `~/formulation-data`; `/` has 895 GB free). Datasets and eval benchmarks go to HF dataset repos. No data or files over 10 MB in git.
- `sources.yaml` in `src/data/` replaces the draft's `MANIFEST.md` (CLAUDE.md allows markdown only in the doc trees).

## Compute
- Credits (competition page): Modal $200 ≈ 32 B200-hours (B200 ≈ $6.25/h, H100 ≈ $3.95/h); HF 150 credits (Jobs, up to H200); Nebius Token Factory $100; Mistral $100 (pay-as-you-go API credits); OpenRouter/OpenAI/Meta credits also available (amounts unknown). Set Modal workspace budget; shut down idle GPUs.
- Throughput reference (agent-docs/models/gemma4.md): Gemma 4 26B-A4B full SFT, EP2 on 2× B300, ~15K tok/s.
- Local GPU: RTX 2060 6 GB, can't run Halo. All GPU stages on Modal B200 (mostly 1–2 GPUs), image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`human-docs/modal.md`). Estimate for SFT + GRPO + evals + debugging: ~13–17 of 32 B200-hours (unverified).
- Stock eval image has only scipy (HiGHS via `scipy.optimize.milp`), no OR-Tools or PySAT. The judged eval must run with no installs.
- Host: `uv` installed, python 3.14; run host scripts with `uv run --no-project --python 3.12 --with ...`. `hf` logged in as mkhi238 (write scope unverified). Modal CLI installed, not yet logged in.

## Next
1. Check the assignment run (500 problems × 2 rewordings, MILP then CP, seed 1000; log `~/formulation-data/logs/assignment-run1.log`): pass rate, cost.
2. Review the families agent's production_planning, knapsack, set_cover; tests green; then commit all `src/` + tests (not the gemma4 example yaml) and push.
3. Run those families at scale in MILP and CP, with different seeds per paradigm so only part of the problems overlap.
4. MaxSAT: pick specs that fit (binary choice families), pilot, then scale.
5. More families (scheduling, transportation/min-cost flow, facility location, bin packing, TSP, blending/diet, coloring, timetabling); external data ingestion deduped against `eval`; eval harness.
6. Modal smoke and sft/grpo folders wait until training is near.

## Claude's standing responsibilities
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
