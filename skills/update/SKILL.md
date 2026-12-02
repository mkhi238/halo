---
name: update
description: Update agent-docs/project/history.md, the running log of the formulation project, and agent-docs/project/architecture.md, the map of its files and folders, with what happened in this session. Use when the user types /update.
---

# /update

Bring `agent-docs/project/history.md` and `agent-docs/project/architecture.md` up to date with this session, so a fresh session can pick up from them alone.

1. Read `agent-docs/project/history.md` and `agent-docs/project/architecture.md` whole.
2. Collect what changed since history.md's newest log entry, from this conversation and from `git log --oneline -15` on the current branch: decisions, commits and pushes, files created, moved or deleted, runs launched or finished (with their results), costs spent, open questions, and what's next.
3. Edit history.md:
   - Update the state sections (Repo and git, Competition state, Project, Layout, Compute, Next, Working style) so they say what is true now. Replace stale lines; don't stack old and new.
   - Add one line per event at the top of the Log: `YYYY-MM-DD — what happened. Why: reason` (the `Why` only when it isn't obvious).
   - Record facts you checked, not guesses. Mark anything unverified as unverified.
4. Edit architecture.md so it maps the repo as it is now:
   - Add, remove or rename the line for each file or folder created, moved or deleted this session; drop `(planned)` from a file that now exists.
   - Update the data-storage section when a schema, table, source or storage location changed.
   - One line per entry, what it holds. No history: that goes in history.md.
5. Never write a secret: no API key, token or `.env` value.
6. Keep both short: one line per fact, no narration.
7. Tell the user in one line what you changed in each file. Don't commit the files unless the user asks.
