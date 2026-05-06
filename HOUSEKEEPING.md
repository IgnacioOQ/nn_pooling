# Housekeeping Workflow
- status: active
- type: workflow
- id: nn_pooling.housekeeping
- description: Recurring sanity check for the nn_pooling repository — runs static quality checks, unit and integration tests, and repository-level health checks; appends an audit report.
- label: [core, agent]
- injection: excluded
- volatility: evolving
- last_checked: 2026-05-06
<!-- content -->
This file is the per-repository instance of the `HOUSEKEEPING_TEMPLATE.md` pattern (`content/templates/HOUSEKEEPING_TEMPLATE.md` in the knowledge base). It captures the actual commands and conventions for `nn_pooling` and is the place to record audit reports between sessions. Do not modify the structure unless deliberately upgrading the protocol — keep the section shape stable so reports remain comparable.

The workflow covers four concerns: (1) static quality of the codebase (format, lint, types), (2) unit and integration test correctness, (3) repository-level health (dependency drift, dead code, build smoke, documentation freshness), and (4) an append-only audit trail in this file. Run it periodically or after any significant batch of changes.

**Execution model:** sequential — each phase has an explicit exit criterion and a remediation step.

**Prerequisites:**
- `pyproject.toml` and `requirements.txt` at the repo root.
- Python ≥ 3.10 with `torch`, `pytest`, and the rest of the `requirements.txt` deps importable.
- `WORKLOG.md` and `TODO_WORKFLOW.md` at the repo root for capturing notable events and deferred work.

**Repository-specific note on Python environment.** As of 2026-05-06 the user's `base` Anaconda env has a broken PyTorch install (missing `libtorch_cpu.dylib`). The repo is currently being tested under `/Users/ignacio/anaconda3/envs/recsys/bin/python3` (torch 2.2.2). Until that decision is finalised (see `TODO_WORKFLOW.md`), every `python` / `pytest` command below should be prefixed with that interpreter path, e.g. `/Users/ignacio/anaconda3/envs/recsys/bin/python3 -m pytest -q`. Substitute whatever interpreter is canonical when a final env is chosen.

---

## Phase 1 — Context Load

**Goal:** Identify the stack, tooling, and conventions of this repository before running any check.

### Step 1 — Discover the toolchain

1. Read [README.md](README.md) for documented commands.
2. Read [pyproject.toml](pyproject.toml) — note `[project.dependencies]`, `[project.optional-dependencies]`, and `[tool.pytest.ini_options]`.
3. Read [requirements.txt](requirements.txt) for pinned dev-time dependencies.
4. Read [PLAN.md](PLAN.md) to understand which session is currently active and which modules are still stubs.

### Step 2 — Read the prior baseline

Read the "Latest Report" section at the bottom of this file. Note the previous test pass count, warning count, and any unresolved follow-ups. These are the comparison points for this run.

**Exit criterion:** You have a concrete list of commands for this repo's static checks, tests, and build, and the prior baseline is loaded.

---

## Phase 2 — Static Quality Checks

**Goal:** Verify the codebase is clean before exercising it.

### Step 1 — Format check

```bash
n/a — no formatter configured yet. Recommended future tooling: ruff format --check .
```

### Step 2 — Lint

```bash
n/a — no linter configured yet. Recommended future tooling: ruff check .
```

### Step 3 — Type check

```bash
n/a — no static type checker configured yet. Recommended future tooling: mypy nn_pooling/
```

### Step 4 — Remediation

Apply fixes in this order:
- **Format errors:** run the formatter without `--check` and re-verify.
- **Lint errors:** fix in source. Do not silence with inline disables unless the disable is documented and justified in the same change.
- **Type errors:** fix in source. Never widen with `Any` to bypass — that hides real bugs.

**Exit criterion:** All static checks return zero errors. Pre-existing warnings are flat or trending down vs. the previous report.

---

## Phase 3 — Tests

**Goal:** Verify behavior is unbroken and the test suite has not silently shrunk.

### Step 1 — Unit tests

```bash
pytest -q
# under the chosen env, e.g.:
# /Users/ignacio/anaconda3/envs/recsys/bin/python3 -m pytest -q
```

### Step 2 — Integration / end-to-end tests

```bash
n/a — no separate integration suite. Sessions 5–7 may add experiment smoke tests under `tests/test_training_smoke.py`.
```

### Step 3 — Test count comparison

Compare pass / fail / skipped counts against the prior "Latest Report". A drop in count is as suspicious as a new failure.

**Exit criterion:** All tests pass. Test count is steady or higher than the prior report (or any drop has a documented justification recorded in the new report).

---

## Phase 4 — Repository Health Checks

**Goal:** Catch slow-burning issues that lint and tests do not surface.

### Step 1 — Dependency drift

```bash
pip list --outdated
```

Verify: `requirements.txt` and `pyproject.toml` are in sync; no unaddressed CVEs in pinned versions.

### Step 2 — Dead code / unused exports

```bash
n/a — no dead-code tool configured. Recommended future tooling: vulture nn_pooling/
```

Per-session: confirm every `nn_pooling/**/*.py` file under the package either contains real code or a one-line stub docstring referencing the session in which it will be implemented.

### Step 3 — Build smoke

```bash
pip install -e .
```

A successful editable install verifies that `pyproject.toml` declares the package correctly and all imports resolve. Tests run without `pip install -e .` (pyproject sets `pythonpath = ["."]`), so this is a separate check rather than a precondition for testing.

### Step 4 — Documentation freshness

- Does [README.md](README.md) still describe the actual install / test commands?
- Does [PLAN.md](PLAN.md) reflect which sessions are complete?
- Are there [WORKLOG.md](WORKLOG.md) / [TODO_WORKFLOW.md](TODO_WORKFLOW.md) entries that reference resolved work and should now be cleaned up?
- Does the legacy notebook content under [notebooks/legacy/](notebooks/legacy/) still match what we intend to keep verbatim, or has it been superseded?

**Exit criterion:** No surprising drift. Anything actionable that is out of scope for this run is filed in `TODO_WORKFLOW.md` with a reproduction step, not left only in this report.

---

## Phase 5 — Report & Close

**Goal:** Leave an auditable trail in this file so the next housekeeping run has a baseline to compare against.

### Step 1 — Demote the previous report

Rename the existing `## Latest Report` heading to `## Previous Report` and keep its body verbatim. Older "Previous Report" blocks stay in place, separated by `---` dividers.

### Step 2 — Append a new "Latest Report"

Use the report template at the bottom of this file. Fill every section. If a phase did not run (e.g. no integration suite in this repo), record `n/a` rather than deleting the section.

### Step 3 — File follow-ups

If anything was found and not fixed, file it in `TODO_WORKFLOW.md` with enough context for a fresh agent to pick it up.

### Step 4 — Bump `last_checked`

Update the `last_checked` field in this file's metadata header to today's date.

**Exit criterion:** The "Latest Report" reflects today's run, deferred work is recorded in `TODO_WORKFLOW.md`, and tests / linters / build are green or have explicit known-issue annotations.

---

## Quick Reference — Housekeeping Checklist

```
[ ] Phase 1: Toolchain identified, prior baseline read
[ ] Phase 2: Format / lint / type checks — clean (or n/a until configured)
[ ] Phase 3: Unit + integration tests — green; counts steady or improving
[ ] Phase 4: Dependency / dead-code / build / docs — no surprising drift
[ ] Phase 5: New "Latest Report" appended; deferrals filed in TODO_WORKFLOW.md; `last_checked` bumped
```

---

## Latest Report Template

Copy the block below and fill it in for each housekeeping run. The most recent block is `## Latest Report`; older blocks are renamed to `## Previous Report`.

````markdown
## Latest Report

**Date:** {{YYYY-MM-DD}}
**Trigger:** {{What prompted this run — routine cadence, post-release, post-merge, post-incident, etc.}}

### Artifact counts
- Source files: {{N}}
- Lines of code: {{N}}
- Registered tests: {{N}}

### Static quality
- Format: {{pass | N issues — describe | n/a}}
- Lint: {{pass | N errors / M warnings — describe | n/a}}
- Type check: {{pass | N errors — describe | n/a}}

### Tests
- Unit: {{N passed / M failed / K skipped}}
- Integration: {{N passed / M failed / K skipped | n/a}}
- Comparison vs. previous report: {{steady | +N tests | regression — describe}}

### Repository health
- Dependencies: {{in sync | N outdated | N advisories}}
- Dead code: {{none | N findings | n/a}}
- Build smoke: {{pass | failure cause}}
- Docs: {{current | N drift items}}

### Notable events
- {{Surprises, root-caused issues, decisions made.}}

### Files modified this run
- {{Path: change}}

### Follow-ups recorded in TODO_WORKFLOW.md
- {{Title — short reason | none}}
````

---

## Latest Report

**Date:** 2026-05-06
**Trigger:** Initial bootstrap — establishing the baseline at the end of Sessions 1 and 2 of the implementation plan.

### Artifact counts
- Source files (under `nn_pooling/`): 47 (3 implemented in Session 2; 44 stubs awaiting Sessions 3–7)
- Test files (under `tests/`): 4 (`test_imports.py`, `test_types.py`, `test_events.py`, `test_distributions.py`)
- Registered tests: 111

### Static quality
- Format: n/a (no formatter configured yet)
- Lint: n/a (no linter configured yet)
- Type check: n/a (no type checker configured yet)

### Tests
- Unit: 111 passed / 0 failed / 0 skipped
- Integration: n/a
- Comparison vs. previous report: n/a (initial run)

### Repository health
- Dependencies: in sync between `pyproject.toml` and `requirements.txt`
- Dead code: n/a (44 of the 47 source files are intentional stubs awaiting later sessions)
- Build smoke: not yet executed under the project's chosen env (pending env decision — see TODO_WORKFLOW)
- Docs: current — `README.md`, `PLAN.md`, `LICENSE` all in place

### Notable events
- Discovered that the user's `base` Anaconda env has a broken PyTorch install (missing `libtorch_cpu.dylib`). All testing is currently routed through `/Users/ignacio/anaconda3/envs/recsys/bin/python3`. `pytest` was installed into that env (it was missing).
- Sessions 1 and 2 established the package skeleton and the `nn_pooling.core` module (types, event algebra, distributions) with full test coverage.

### Files modified this run
- Repo bootstrap: `pyproject.toml`, `requirements.txt`, `.gitignore`, `LICENSE`, `README.md`, `PLAN.md`
- Package skeleton: 47 module stubs created under `nn_pooling/`
- Implemented in Session 2: `nn_pooling/core/__init__.py`, `nn_pooling/core/types.py`, `nn_pooling/core/events.py`, `nn_pooling/core/distributions.py`
- Tests added: `tests/__init__.py`, `tests/test_imports.py`, `tests/test_types.py`, `tests/test_events.py`, `tests/test_distributions.py`

### Follow-ups recorded in TODO_WORKFLOW.md
- Decide on the canonical Python environment for this project (base Anaconda is broken; currently using `recsys`).
- Resolve Phase 7 open questions before starting Session 3 (regular-output policy, event-vs-world heads, anonymity-by-construction, multiplicative scope).
