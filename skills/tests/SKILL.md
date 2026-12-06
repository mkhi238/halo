---
name: tests
description: Run the formulation project's unit tests in tests/cpu/src/, all of them or one part (a src/ package, a module, or a -k expression). Use when the user types /tests or /tests <part>.
---

# /tests

The tests run on the host, not in Docker. From the repo root, run this command with `<target>` from step 1 (`--no-project` keeps uv from building Halo; add a `--with` flag for each new third-party dependency of `src/`):

```bash
uv run -q --no-project --python 3.12 --with pytest --with duckdb --with pyyaml --with numpy --with scipy --with ortools --with python-sat --with httpx --with modal \
  python -m pytest -p no:cacheprovider -q <target>
```

1. Pick `<target>` from the argument:
   - none: `tests/cpu/src`.
   - a `src/` package (`data`, `models`, `eval`): `tests/cpu/src/<part>`.
   - a module name such as `eval_benchmarks`: the file `find tests/cpu/src -name test_<part>.py` prints.
   - anything else: `tests/cpu/src -k "<part>"`.
2. If a package folder or module file does not exist, say so and stop; don't fall back to `-k`.
3. Report the pass, fail and skip counts. For each failure give the test id and the failing assertion in one line each. Don't paste the full traceback.

Rule: every new module `src/<package>/<module>.py` gets a test file `tests/cpu/src/<package>/test_<module>.py`, and each test folder has an `__init__.py`.
