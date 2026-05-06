# nn_pooling Worklog
- status: active
- type: log
- id: nn_pooling.worklog
- description: Working history for the nn_pooling repository — appended after sessions that involve non-trivial work (debugging, architectural decisions, refactors, or knowledge captured to the KB).
- label: [agent]
- injection: excluded
- volatility: evolving
- last_checked: 2026-05-06
<!-- content -->
Append-only working history. Newest entries first.
Add an entry whenever you solve a difficult problem, make a significant change, or complete a major task.

---

## 2026-05-06 — Sessions 1 & 2: scaffolding and core algebra
- status: done
- type: task
- id: nn_pooling.worklog.2026_05_06_sessions_1_2
- last_checked: 2026-05-06
<!-- content -->
**What:**
- **Session 1 (scaffolding).** Moved the two prototype notebooks to [notebooks/legacy/](notebooks/legacy/) and the source PDFs to [docs/papers/](docs/papers/). Created the full package tree under [nn_pooling/](nn_pooling/) with 8 sub-packages (`core`, `pooling`, `axioms`, `data`, `models`, `training`, `experiments`) and 47 module stubs. Added top-level config: [pyproject.toml](pyproject.toml), [requirements.txt](requirements.txt), [.gitignore](.gitignore), [LICENSE](LICENSE) (MIT), and a stub [README.md](README.md). Added [tests/test_imports.py](tests/test_imports.py) parametrized over every submodule plus a version check.
- **Session 2 (core algebra).** Implemented [nn_pooling/core/types.py](nn_pooling/core/types.py) (`PMF` / `Profile` / `Event` / `Likelihood` aliases plus `is_pmf`, `is_regular_pmf`, `is_profile`, `is_event`, `is_likelihood` predicates), [nn_pooling/core/events.py](nn_pooling/core/events.py) (vectorized `event_space`, `additive_extension`, `update`, `conditional`, `marginalize` — replacing the per-sample loops in the legacy notebook), and [nn_pooling/core/distributions.py](nn_pooling/core/distributions.py) (`sample_dirichlet`, `sample_regular`, `uniform_pmf`, `sample_likelihood`). Added re-exports in [nn_pooling/core/__init__.py](nn_pooling/core/__init__.py). Wrote dedicated test files for each module.

**Why:** Per [PLAN.md](PLAN.md), Sessions 1 and 2 establish the foundations for a research repo that tests classical pooling functions from DIEPOP and trains neural networks against pooling axioms in the spirit of Hornischer & Terzopoulou. Session 1 isolates the prototype, sets up the package layout, and gives every later session a clean place to write code. Session 2 supplies the typed primitives (PMFs, events, conditioning, samplers) that Sessions 3 (pooling rules) and 4 (axioms) will both depend on.

**Outcome:**
- 111 tests pass under `/Users/ignacio/anaconda3/envs/recsys/bin/python3 -m pytest -q`.
- The legacy `extend_pmf_additive`, `generate_and_extend`, and `compute_posterior_given_event` from [Ignacios Pooling Function Transformer.ipynb](notebooks/legacy/Ignacios%20Pooling%20Function%20Transformer.ipynb) are now superseded by the vectorized [nn_pooling/core/events.py](nn_pooling/core/events.py) functions.

**Key decisions:**
- **Tests run without `pip install -e .`** — `pyproject.toml` configures `pytest` with `pythonpath = ["."]`. Editable install is supported but not required.
- **Discovered broken Anaconda base env.** The user's `base` Anaconda environment has a corrupted PyTorch install (missing `libtorch_cpu.dylib`). The `recsys` env (torch 2.2.2) works; `pytest` was installed into it. The dedicated-env decision is deferred and recorded in [TODO_WORKFLOW.md](TODO_WORKFLOW.md).
- **`is_pmf` default tolerance set to `atol=1e-5`** rather than `1e-8`, because float32 Dirichlet samples don't sum exactly to 1.
- **`update` and `conditional` return zeros (not NaN)** when the unnormalized vector is identically zero (disjoint supports). This matches the legacy notebook's behavior and is documented in the docstring.
- **`marginalize` uses `scatter_add_` with broadcast indexing** for batched mappings — single op rather than a per-row reduction.

**KB changes:** None. No new captures warranted: the work followed the plan exactly, and no general-purpose lessons emerged that another agent in another repo would benefit from.

**Follow-up:**
- Resolve Phase 7 open questions in `PLAN.md` before Session 3 (regular-output policy, event-vs-world heads, anonymity-by-construction, multiplicative scope).
- Decide on the canonical Python environment.
- Both items recorded as task blocks in [TODO_WORKFLOW.md](TODO_WORKFLOW.md).
