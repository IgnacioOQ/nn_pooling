# TODO Workflow
- status: active
- type: plan
- id: nn_pooling.todo_workflow
- description: Cross-session task backlog for nn_pooling; each task is self-contained and can be picked up by a coding agent with kb_mcp MCP tool access.
- label: [planning, agent]
- injection: excluded
- volatility: evolving
- owner: agent
- last_checked: 2026-05-06
<!-- content -->
Cross-session task backlog. Tasks are added here when work started in a session cannot be completed immediately. Each task must be fully self-contained — a fresh agent should be able to pick it up using only the task body and the kb_mcp tools, with no additional context required.

This file is the per-repository instance of the `TODO_WORKFLOW_TEMPLATE.md` pattern (`content/templates/TODO_WORKFLOW_TEMPLATE.md` in the knowledge base). It lives at the repo root alongside [WORKLOG.md](WORKLOG.md) and is intentionally **not registered with kb_mcp** — agents access it via the regular filesystem `Read`/`Edit` tools, not via `knowledge_base_*` calls.

**Agent rules (picking up tasks):**
1. Read each task in full before starting. If its preconditions are unmet, skip it and note the blocker.
2. After completing a task, delete its entire block from this file (from the `---` divider above the `##` header through the `---` divider below the last line of the task body).
3. After completing one or more tasks, assess whether a `WORKLOG.md` entry is warranted — see Phase 5 of `content/workflows/CODING_AGENT_MAIN_WORKFLOW.md`.
4. Confirm a task is still valid before executing; conditions may have changed since it was written.

**Adding tasks (session authors):**
- Copy the template at the bottom of this file (without fences), fill in all fields, and insert it as a new `##` block above the Template section, preceded and followed by `---`.
- Be precise: include target file paths, specific tool calls, expected outcomes, and a verification step.
- Any `knowledge_base_update` call requires a current `content_hash` — capture it with a `knowledge_base_read` at execution time, not when writing the task.

---

## Resolve Phase 7 open questions before Session 3
- status: todo
- type: task
- id: todo.phase7_decisions
- description: User decisions are pending on four design questions in PLAN.md that affect the pooling-rule API (Session 3) and the model layer (Session 5).
- owner: agent
- blocked_by: []
- last_checked: 2026-05-06
<!-- content -->
**Context:** [PLAN.md](PLAN.md) Phase 7 lists four open questions that the implementation cannot proceed past Session 2 without. Q1 and Q4 must be settled before Session 3 begins. Q2 and Q3 must be settled before Session 5 begins. The questions are about API and architecture defaults; they are decisions, not research.

The four questions:
1. **Regular outputs.** DIEPOP's geometric and multiplicative pools require strictly positive PMFs (`P(ω) > 0` for every world `ω`). For the closed-form rules in `nn_pooling/pooling/`, regularity is required by definition. The question is for the *models* (Session 5): do we constrain learned outputs to be regular (e.g. softmax with an `eps` floor), or allow zeros and let the axiom losses penalize bad behavior? Recommended default: **softmax + `eps` floor** in `models/heads.py`, since the experiments compare against regular-by-definition rules.
2. **Event-vs-world head.** Models always produce an `m`-dim PMF over worlds (DIEPOP's primary representation), and the length-`2^m` event vector is derived via `additive_extension`; OR, do we want a separate "event head" trained directly against event-level targets? Recommended default: **world-only head**; derive event scores when needed.
3. **Anonymity by construction.** Hornischer & Terzopoulou's WEC architecture is anonymous by averaging. Should we bake the property into at least one model (DeepSets / Set Transformer) so we can compare "anonymous by design" vs "anonymous by training"? Recommended default: **yes, both DeepSets and SetTransformer in `models/`** are anonymous by construction.
4. **Multiplicative scope.** Implement only the simple multiplicative pool (uniform calibrating function, DIEPOP §9 corollary), or also the calibrated variant (`P_0` from Appendix 12.2)? Recommended default: **both, with calibrated as a thin wrapper** taking `P_0` as a constructor arg.

**Preconditions:** none.

**Steps:**
1. Read [PLAN.md](PLAN.md) Phase 7 to confirm the four questions are still framed as written above.
2. Surface the four questions to the user as a single decision request, with the recommended defaults stated explicitly. Phrase it so a one-line answer like "use defaults" is sufficient.
3. Once answers are received (or defaults accepted), update [PLAN.md](PLAN.md) Phase 7 to record the decisions inline with the questions.
4. Add a one-line entry to [WORKLOG.md](WORKLOG.md) recording which way each question was decided, so Session 3 onward has the canonical record.

**Verification:** [PLAN.md](PLAN.md) Phase 7 contains an explicit "decided: …" line under each of the four questions, and [WORKLOG.md](WORKLOG.md) has a new entry summarising the decisions.

**On completion:** Delete this entire task block from `TODO_WORKFLOW.md` (from the `---` above the `##` header to the `---` below the last line).

---

## Decide on the canonical Python environment for nn_pooling
- status: todo
- type: task
- id: todo.python_env_decision
- description: The user's Anaconda base env has a broken torch install. Sessions 1–2 used the recsys env. The project needs a canonical Python environment chosen and documented before further sessions accumulate env-coupled state.
- owner: agent
- blocked_by: []
- last_checked: 2026-05-06
<!-- content -->
**Context:** During Session 2, `python3 -c "import torch"` against `/Users/ignacio/anaconda3/bin/python3` failed with `Library not loaded: @loader_path/libtorch_cpu.dylib`. The dylib is genuinely missing from `/Users/ignacio/anaconda3/lib/python3.10/site-packages/torch/lib/` (other torch dylibs are present, only `libtorch_cpu.dylib` is gone). The user has a working `recsys` conda env at `/Users/ignacio/anaconda3/envs/recsys/` with torch 2.2.2; `pytest 9.0.3` was installed into it during Session 2.

The user's other repos (e.g. `NetworkInequality`, `biased_recommending`, `choice_theory_playground`) use repo-local `.conda/` directories. That pattern is one option; using `recsys` permanently is another; reinstalling the base torch is a third.

The decision affects [HOUSEKEEPING.md](HOUSEKEEPING.md) ("Repository-specific note on Python environment" section) and the install instructions in [README.md](README.md).

**Preconditions:** none.

**Steps:**
1. Surface the situation to the user as a three-option decision:
   - **(a) Reinstall torch in `base`.** Run `/Users/ignacio/anaconda3/bin/python3 -m pip install --force-reinstall torch`. Lowest effort, but mutates the user's shared base env. Confirm with the user before running.
   - **(b) Create a dedicated `.conda/` env at the repo root.** Match the user's per-project pattern. Run `conda create -p ./.conda python=3.10` then `./.conda/bin/python -m pip install -e ".[dev]"`. Heavier, but isolates dependencies cleanly.
   - **(c) Keep using `recsys`.** Document `/Users/ignacio/anaconda3/envs/recsys/bin/python3` as the canonical interpreter in [README.md](README.md) and [HOUSEKEEPING.md](HOUSEKEEPING.md). No further setup needed, but couples this project to an env shared with another use-case.
2. Once the user picks an option, execute it (with explicit confirmation if option (a)).
3. Update [HOUSEKEEPING.md](HOUSEKEEPING.md) — replace the "Repository-specific note on Python environment" section to reflect the final decision and remove the recsys-as-fallback wording.
4. Update [README.md](README.md) — add an "Environment" section under "Installation" with the chosen interpreter and any setup commands.
5. Run `pytest -q` from the chosen env and confirm 111 passes.

**Verification:**
- `pytest -q` returns 111 passed under the chosen interpreter.
- The "Repository-specific note on Python environment" section in [HOUSEKEEPING.md](HOUSEKEEPING.md) no longer mentions a fallback or the broken base env.

**On completion:** Delete this entire task block from `TODO_WORKFLOW.md` (from the `---` above the `##` header to the `---` below the last line).

---

## Task Template

Copy the block below (without the outer fences), fill in all fields, and insert it as a new `## [Task Title]` task block.

````markdown
## [Task Title]
- status: todo
- type: task
- id: todo.[short_id]
- description: One-sentence description of what this task accomplishes.
- owner: agent
- blocked_by: []
- last_checked: {{YYYY-MM-DD}}
<!-- content -->
**Context:** Why this task exists and what triggered it. Include the KB path or repo file path it operates on.

**Preconditions:** Any state that must be true before starting (prior tasks complete, files present, etc.). Write `none` if there are none.

**Steps:**
1. (Include specific tool calls where possible, e.g., `knowledge_base_read(path="content/...", sections=["..."])`)
2. ...

**Verification:** How to confirm the task is complete (e.g., a grep that should return one match, a status field that should read `done`).

**On completion:** Delete this entire task block from TODO_WORKFLOW.md (from the `---` above the `##` header to the `---` below the last line).
````
