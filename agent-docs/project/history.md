# history.md — running project log

Everything a fresh session needs to pick up the formulation project. Updated with `/update`.
Sections hold current state; the log at the bottom is append-only, newest first.

## Repo and git
- Work in `~/halo` on branch `work`. Remotes: `origin` = mkhi238/halo-private (push here); `public` = mkhi238/halo (public fork, only for the final submission, only on Mukund's word); `halo` = whitecircle/halo (upstream). Never branch from `main`. Never open PRs.
- `setup.sh` repointed `origin` to halo-private (setup.sh line 292), which is why the clone pushes there.
- Read `AGENTS.md` then `CLAUDE.md` each session. Setup checks passed on 2026-12-02.
- `CLAUDE.local.md` = Mukund's project brief (excluded via `.git/info/exclude`).
- `.env` in `~/halo` (gitignored, chmod 600) holds `NEBIUS_API_KEY`. Never print or commit it.

## Competition state
- Acknowledgment recorded (@mkhi238, 2026-12-02) and track `ft-gemma` set: commit ed07a103 on `work`.
- `extra.model` not yet filled in the manifest (planned: `google/gemma-4-26B-A4B-it`).
- Possible later: `ft-mistral` on its own branch from `work` (README: one branch per track).
- Cutoff: Dec 10, 11:59 PM CET. Publishing steps (public fork, HF, writeup, X post, `final_review`) only on Mukund's word.

## Project
- SFT → offline GRPO with solver-checked rewards, writing formulations in MILP, CP and MaxSAT.
- Offline GRPO chosen over online: scoring runs on the host with any solver, timed-out samples are simply dropped from their group, no rollout server.
- Trained model: `google/gemma-4-26B-A4B-it`.
- Data phase spec: Mukund's DATA_INSTRUCTIONS (summarized in `architecture.md`). Targets (kept, verified): 2,500 MILP, 2,500 CP, 1,000 MaxSAT. Start with the assignment problem type.
- Nebius models: DeepSeek V4.1 Flash for formulations, GLM-5.3-Flash for descriptions, DeepSeek-V4-Pro only for MaxSAT if Flash passes <15% (availability on Nebius unverified). Hard cap $100, stop and report at $80.
- Stop points for Mukund: (1) generator/ground_truth/solve working for assignment with tests; (2) after a ~100-candidates-per-paradigm paid pilot; (3) before any spend above $80.
- Nebius price (third-party, unverified): $0.30 in / $1.20 out per 1M tokens; estimate ~$45–55 total.
- Prior work: OptiMind (Microsoft; gpt-oss-20b, SFT on cleaned OR-Instruct/OptMATH, MILP/GurobiPy only). Goes in `builds_on` if reused.

## Layout
- File map: `agent-docs/project/architecture.md` (kept current by `/update`).
- Code in `~/halo/src/`, Python/YAML only. Folders are made only when their first file is needed (`data/` first). Tests in `tests/cpu/formulation/`. No edits to `halo/`.
- DuckDB (`formulation.duckdb`) lives outside the repo at `$FORMULATION_DATA_ROOT` (proposed `~/formulation-data`; `/` has 895 GB free). Datasets and eval benchmarks go to HF dataset repos. No data or files over 10 MB in git.
- `sources.yaml` in `src/data/` replaces the draft's `MANIFEST.md` (CLAUDE.md allows markdown only in the doc trees).

## Compute
- Local GPU: RTX 2060 6 GB, can't run Halo. All GPU stages on Modal, 8× B200, image `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` (`human-docs/modal.md`).
- Stock eval image has only scipy (HiGHS via `scipy.optimize.milp`), no OR-Tools or PySAT. The judged eval must run with no installs.
- Host: `uv` installed, python 3.14; run host scripts with `uv run --python 3.12 --with ...`. `hf` logged in as mkhi238. Modal CLI installed, not yet logged in.

## Next
1. Plan the synthetic data: about 750 MILP, 2,200 CP, 1,000 MaxSAT (+~100 MaxSAT held out for eval).
2. Assignment problem: random data generator, exact solver and solution checker, with tests (stop point 1).
3. `nebius.py`: client, cost ledger, $ cap; check the three models exist on Token Factory.
4. Modal smoke and sft/grpo folders wait until training is near.

## Working style
- Short answers; answer exactly what is asked; don't flood with info.
- No shorthand labels for work items or next steps. Name each one by what it is and does, in plain words (e.g. "Assignment problem: random data generator, exact solver and solution checker, with tests", not "assignment core").
- Code comments minimal: at most one line at the top of a function. No over-explaining, no "workaround" or excuse comments. Avoid workarounds unless absolutely necessary; if one is needed, leave the code uncommented and record it in this file's Log.

## Log (newest first)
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
