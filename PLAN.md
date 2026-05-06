# nn_pooling — Refactor & Implementation Plan

**Goal.** Turn the two prototype notebooks into a research repository that lets us (a) implement and test classical probabilistic pooling functions from DIEPOP (Dietrich & List), (b) train neural networks that mimic them, evaluate them against pooling axioms, and (c) discover new pooling functions by training under axiom losses, in the spirit of Hornischer & Terzopoulou's *axiomatic deep voting* (LevinandZoe.pdf).

This document is the plan. Phases 0–7 describe the target structure and the work items. The **Session schedule** at the end breaks the work into self-contained chunks, each ending with passing tests or a runnable demo.

---

## Phase 0 — preserve current state

- Move `Pooling Function Transformer.ipynb` and `Ignacios Pooling Function Transformer.ipynb` to `notebooks/legacy/` so nothing is lost. They become the historical record of the prototype.
- Move `DIEPOP.1.pdf` and `LevinandZoe.pdf` to `docs/papers/` for offline reference.
- Add a `.gitignore` (Python + Jupyter + PyTorch checkpoints + `.venv/` + `__pycache__/` + `outputs/`).
- Initial commit on `main` after Phase 0 so subsequent phases are reviewable as diffs.

---

## Phase 1 — target repository layout

```
nn_pooling/
├── README.md                        # project description, install, examples, citations
├── PLAN.md                          # this file
├── pyproject.toml                   # package metadata + deps (Python ≥3.10, torch, numpy, matplotlib, pytest)
├── requirements.txt                 # pinned versions for reproducibility
├── .gitignore
├── LICENSE
├── docs/
│   ├── papers/                      # DIEPOP.1.pdf, LevinandZoe.pdf
│   └── design.md                    # design notes: encoding choices, axiom→loss translation
├── nn_pooling/                      # the installable package
│   ├── __init__.py
│   ├── core/
│   │   ├── __init__.py
│   │   ├── types.py                 # Profile, PMF, Event, Likelihood type aliases + validators
│   │   ├── events.py                # event-space construction (2^m), additive extension, conditioning
│   │   └── distributions.py         # PMF samplers (Dirichlet, regular-positive, near-uniform, peaked)
│   ├── pooling/                     # closed-form pooling rules (the "ground truth")
│   │   ├── __init__.py
│   │   ├── base.py                  # PoolingRule ABC: __call__(profile, weights=None) -> PMF
│   │   ├── linear.py                # weighted arithmetic average (DIEPOP §4)
│   │   ├── geometric.py             # weighted geometric / log-linear pool (DIEPOP §6)
│   │   ├── multiplicative.py        # simple + calibrated multiplicative pool (DIEPOP §8–9)
│   │   ├── dictatorial.py           # expert-rule baseline
│   │   └── registry.py              # name -> rule lookup, used by experiments + CLI
│   ├── axioms/                      # axiom checkers and axiom losses
│   │   ├── __init__.py
│   │   ├── base.py                  # Axiom ABC: applicable, satisfied, loss
│   │   ├── anonymity.py             # voter permutation invariance
│   │   ├── unanimity.py             # unanimity preservation (DIEPOP §3)
│   │   ├── zero_preservation.py     # if all P_i(A)=0 then F(...)(A)=0
│   │   ├── eventwise_independence.py# F_A depends only on (P_1(A),...,P_n(A))
│   │   ├── external_bayesianity.py  # pool ∘ update == update ∘ pool (§6)
│   │   ├── individualwise_bayesianity.py # update one P_i then pool == pool then update (§8)
│   │   ├── indifference_preservation.py  # uniform profile -> uniform pool (§9)
│   │   ├── marginalization.py       # commutes with sub-agenda restriction (§4)
│   │   └── satisfaction.py          # batch evaluator: rule × axiom × profiles -> degree
│   ├── data/
│   │   ├── __init__.py
│   │   ├── profiles.py              # ProfileDataset (n, m, distribution, regular flag)
│   │   ├── samplers.py              # Dirichlet / IC analogue / Mallows-like / peaked
│   │   ├── targets.py               # generate (profile, target) pairs from any PoolingRule
│   │   └── augment.py               # axiom-exemplifying augmentation (Exp 2)
│   ├── models/
│   │   ├── __init__.py
│   │   ├── base.py                  # PoolingModel ABC + output heads
│   │   ├── mlp.py                   # FeedForwardColumnPMF (refactored, batched)
│   │   ├── transformer.py           # TransformerColumnPMF (refactored, batched)
│   │   ├── deepset.py               # anonymous-by-construction (DeepSets-style)
│   │   ├── set_transformer.py       # anonymous-by-construction (Set Transformer)
│   │   └── heads.py                 # PMFHead, EventScoreHead (length 2^m)
│   ├── training/
│   │   ├── __init__.py
│   │   ├── losses.py                # KL, NLL, MSE wrappers + composite axiom-loss
│   │   ├── trainer.py               # single train loop, accepts model/loss/dataset/config
│   │   └── config.py                # dataclass-based experiment configs
│   ├── experiments/
│   │   ├── __init__.py
│   │   ├── exp1_mimic_rules.py      # mimic linear / geometric / multiplicative
│   │   ├── exp2_axiom_augment.py    # axiom-exemplifying data augmentation
│   │   ├── exp3_axiom_synthesis.py  # train ONLY with axiom losses → discover new rules
│   │   └── reporting.py             # axiom-satisfaction tables, loss curves, comparisons
│   └── cli.py                       # `python -m nn_pooling.cli train exp1 --rule linear --model transformer`
├── notebooks/
│   ├── 01_pooling_rules_demo.ipynb  # walk through linear/geometric/multiplicative on toy data
│   ├── 02_axiom_checks.ipynb        # show each axiom test and a known violator
│   ├── 03_train_mimicry.ipynb       # exp1 mini-run with plots
│   ├── 04_axiom_synthesis.ipynb     # exp3 mini-run with plots
│   └── legacy/
│       ├── Pooling Function Transformer.ipynb
│       └── Ignacios Pooling Function Transformer.ipynb
└── tests/
    ├── __init__.py
    ├── test_pooling_linear.py
    ├── test_pooling_geometric.py
    ├── test_pooling_multiplicative.py
    ├── test_events.py
    ├── test_models_shapes.py
    ├── test_axioms.py
    ├── test_external_bayesianity.py
    ├── test_individualwise_bayes.py
    └── test_training_smoke.py
```

---

## Phase 2 — extract and refactor what's already in the notebooks

| Notebook source | New home | Changes |
|---|---|---|
| `TransformerColumnPMF` (final batched variant) | `nn_pooling/models/transformer.py` | Batched forward (drop the `torch.stack([model(x) for x in inputs])` pattern), proper CLS slot or remove the `m+1` hack, configurable output head |
| `FeedForwardColumnPMF` | `nn_pooling/models/mlp.py` | Batched, head pluggable, optional row-pooling vs flatten |
| `TransformerColumnVoting` | drop — sigmoid head moves to `nn_pooling/models/heads.py`; the output is **not** a PMF and the comments saying so were wrong |
| `generate_data_fixed_weights` | `nn_pooling/pooling/linear.py` + `nn_pooling/data/targets.py` | Split: rule itself in `pooling/`, dataset glue in `data/` |
| `generate_data_geometric_weights` | `nn_pooling/pooling/geometric.py` + `nn_pooling/data/targets.py` | Same split |
| `extend_pmf_additive`, `generate_and_extend`, `compute_posterior_given_event` | `nn_pooling/core/events.py` | Vectorize with `torch.einsum`; cache event_space; expose `extend(pmf, mode={"additive","subset_indicator"})` |
| Training loops | `nn_pooling/training/trainer.py` | One trainer takes `(model, dataset, loss, config)`; loss-history + checkpointing |

---

## Phase 3 — pooling rules library (the "ground truth")

Each rule implements the same interface so they're swappable as either training targets or baselines:

```python
class PoolingRule(Protocol):
    def __call__(self, profile: Tensor, weights: Tensor | None = None) -> Tensor: ...
    name: str
```

Concrete rules, each with a unit test that re-derives the closed form on a fixed seed:

1. **LinearPool** — `Σ wᵢ Pᵢ` (DIEPOP eq. p. 5).
2. **GeometricPool** — `c · Π Pᵢ^{wᵢ}` per world, then renormalize (§6). Domain restricted to regular PMFs.
3. **SimpleMultiplicativePool** — `c · Π Pᵢ` (§9 corollary).
4. **CalibratedMultiplicativePool** — `c · P₀ · Π Pᵢ`, with `P₀` either passed in or computed from the shared-prior formula (§9 / Appendix 12.2).
5. **DictatorialPool** — `Pᵢ` for fixed `i` (sanity baseline; satisfies all axioms but is uninteresting).

---

## Phase 4 — axiom module

For each axiom, two callables: a **boolean checker** (does the rule satisfy it on this profile?) and a **differentiable loss** (how much does the model violate it?). Loss design follows Levin & Zoe §4.4 (KL between `f(P)` and `f(π(P))` for permutations, etc.).

| Axiom | Checker | Loss formulation |
|---|---|---|
| **Anonymity** | `KL(F(P), F(π(P))) ≈ 0` for sampled `π` over agents | mean KL over N sampled voter permutations |
| **Unanimity preservation** | If all `Pᵢ = P*`, then `F(P) = P*` | KL between `F(P*,…,P*)` and `P*` on sampled `P*` |
| **Zero preservation** | If `∀i Pᵢ(A)=0` then `F(P)(A)=0` | masked L1 on world coords where every input is zero |
| **Eventwise independence** | `F_A(P) = F_A(P′)` whenever `Pᵢ(A) = Pᵢ′(A) ∀i` | for each event A, sample P,P′ matching on A; penalize squared diff in `F_A` |
| **External Bayesianity** | `F(P^L) = F(P)^L` for likelihood `L` | KL between LHS and RHS on sampled positive `L` |
| **Individualwise Bayesianity** | `F(P with Pᵢ→Pᵢ^L) = F(P)^L` | KL between LHS and RHS on sampled `i` and `L` |
| **Indifference preservation** | `F(uniform,…,uniform) = uniform` | KL of model output against uniform on uniform input |
| **Marginalization** | `F` commutes with restriction to a sub-agenda | KL between marginalized-then-pooled and pooled-then-marginalized |

Each axiom comes with a **theorem-backed unit test** — e.g. `test_external_bayesianity.py` asserts `geometric.satisfies(external_bayesianity)` and `not linear.satisfies(external_bayesianity)` on sampled profiles, matching the theorems on DIEPOP pp. 11 and 19.

---

## Phase 5 — three experiments mirroring Levin & Zoe

These live in `nn_pooling/experiments/` and each produces a results table + plots in `outputs/<exp>/<run_id>/`.

1. **Exp 1 — mimicry.** Train each model (MLP, Transformer, DeepSets, SetTransformer) on data from each ground-truth rule. Report KL accuracy *and* axiom satisfaction. Expected (per DIEPOP): a Transformer that mimics linear pooling well may still fail external Bayesianity, etc. Levin & Zoe analogue: §6.1.
2. **Exp 2 — axiom-data augmentation.** Augment training set with axiom-exemplifying profiles (e.g. unanimous profiles for unanimity, permuted profiles for anonymity). Re-evaluate. Levin & Zoe §6.2.
3. **Exp 3 — axiom-only synthesis.** Train with **no** target rule — only with a weighted sum of axiom losses. Compare the discovered pooling rule to the three classical ones in (a) average KL distance to each, (b) axiom satisfaction. Levin & Zoe §6.3 — the rule-discovery setting.

---

## Phase 6 — README, docs, and tests

- **`README.md`** — what the repo is, install (`pip install -e .`), 30-line usage example showing `LinearPool` and a tiny model train, links to the three experiments, citations to DIEPOP and Hornischer & Terzopoulou.
- **`docs/design.md`** — encoding choices, why the output head is softmax (DIEPOP requires regularity for geometric/multiplicative; softmax guarantees it), why anonymity should be architectural rather than only learned, axiom→loss translations, sampling assumptions.
- **`tests/`** — `pytest`-based; CI-able. Test list above is the minimum viable set.
- **`pyproject.toml`** declares the `nn_pooling` package and pins minimum versions.

---

## Phase 7 — open questions to resolve before Phase 3

These don't block scaffolding (Sessions 1–2) but must be answered before pooling rules and models are written.

1. **Domain of the pooling output.** DIEPOP geometric/multiplicative pools require *regular* PMFs (no zeros). Do we constrain models to regular outputs (softmax + `>ε` floor), or allow zeros and let axiom losses penalize bad behavior?
2. **Event-vs-world encoding.** Should models always output a length-`m` PMF over worlds (DIEPOP's primary representation) and the length-`2^m` event vector be derived, or do we want a separate "event head" trained directly?
3. **Anonymity by construction.** Levin & Zoe's WEC architecture is anonymous by averaging. Do we want the same property baked into at least one model (DeepSets/SetTransformer), so we can compare "anonymous by design" vs "anonymous by training"?
4. **Scope of multiplicative pooling.** Both simple (uniform `P₀`) and calibrated (shared-prior) variants from §9, or only the simple one initially?

---

## Session schedule

The work is broken into eight sessions. Each session is self-contained: it has a clear entry state, a clear exit criterion (tests pass / a demo runs), and produces one or more git commits. Sessions 1–4 are infrastructure; 5–7 are research experiments; 8 is polish.

### Session 1 — Foundations (Phases 0 + 1 skeleton + minimal Phase 6)
**Entry:** current repo with two notebooks and two PDFs in root.
**Work:**
- Move legacy notebooks to `notebooks/legacy/`, PDFs to `docs/papers/`.
- Add `.gitignore`, `LICENSE`, `pyproject.toml`, `requirements.txt`.
- Create the full directory tree with empty `__init__.py` files and module stubs (each module imports cleanly but defines no logic yet).
- Write a stub `README.md` (one paragraph + install instructions).
- Add `tests/test_imports.py` that imports every submodule and passes.
**Exit:** `pip install -e .` succeeds, `pytest` runs and passes the import smoke test, no logic moved yet.

### Session 2 — Core types and event algebra (Phase 2 partial: events module)
**Entry:** Session 1 complete.
**Work:**
- Implement `nn_pooling/core/types.py`: `PMF`, `Profile`, `Event`, `Likelihood` aliases + `is_pmf`, `is_regular_pmf`, `is_profile` validators.
- Implement `nn_pooling/core/events.py`: vectorized event-space construction (`torch.cartesian_prod` over `{0,1}^m`), `additive_extension(pmf)`, `conditional(pmf, event)`, `marginalize(pmf, sub_agenda)`. Replaces the loops in `extend_pmf_additive` / `generate_and_extend`.
- Implement `nn_pooling/core/distributions.py`: PMF samplers — Dirichlet, regular (`>ε`), near-uniform, peaked.
- Tests: `tests/test_events.py`, `tests/test_distributions.py` covering shapes, normalization, conditioning identity (`P(·|Ω) = P`), Bayes-rule sanity.
**Exit:** All event/distribution helpers vectorized and tested; legacy notebook code for events is fully replaced.

### Session 3 — Pooling rules library (Phase 3)
**Entry:** Sessions 1–2 complete; Phase 7 questions 1 and 4 answered.
**Work:**
- Implement `pooling/base.py` (`PoolingRule` ABC).
- Implement `pooling/linear.py`, `pooling/geometric.py`, `pooling/multiplicative.py` (simple + calibrated based on Q4), `pooling/dictatorial.py`.
- Implement `pooling/registry.py` for name-based lookup.
- Tests: each rule has its own test asserting (a) output is a valid PMF, (b) closed-form correctness on a fixed seed, (c) unanimity (`F(P,…,P) = P`), (d) weight normalization invariance.
**Exit:** Three classical pooling rules are runnable, tested, and importable as `from nn_pooling.pooling import LinearPool`.

### Session 4 — Axioms module (Phase 4)
**Entry:** Session 3 complete.
**Work:**
- Implement `axioms/base.py` (`Axiom` ABC: `applicable`, `satisfied`, `loss`).
- Implement each of the eight axiom files. For each: a boolean checker on profiles + a differentiable loss on a model.
- Implement `axioms/satisfaction.py`: batch evaluator that takes `(rule_or_model, axiom, n_profiles)` and returns satisfaction degree.
- Tests: `tests/test_axioms.py` plus dedicated `tests/test_external_bayesianity.py` and `tests/test_individualwise_bayes.py` that verify the **DIEPOP theorems**:
  - Linear pool satisfies eventwise independence + unanimity.
  - Geometric pool satisfies external Bayesianity + unanimity, fails individualwise Bayesianity.
  - Multiplicative pool satisfies individualwise Bayesianity, fails external Bayesianity in general.
  - Simple multiplicative pool satisfies indifference preservation; calibrated does not.
**Exit:** Axiom satisfaction can be computed for any of the Phase 3 rules and the results match DIEPOP's theorems.

### Session 5 — Models, data pipeline, trainer, Experiment 1 (Phase 2 + 5.1)
**Entry:** Session 4 complete; Phase 7 questions 2 and 3 answered.
**Work:**
- Implement `models/heads.py` (PMFHead, EventScoreHead).
- Implement `models/base.py`, `models/mlp.py`, `models/transformer.py`, `models/deepset.py`, `models/set_transformer.py`. All accept batches; the prototype's per-sample stacking is removed.
- Implement `data/profiles.py`, `data/samplers.py`, `data/targets.py` (synthetic dataset = profile + target from a `PoolingRule`).
- Implement `training/losses.py`, `training/trainer.py`, `training/config.py`.
- Implement `experiments/exp1_mimic_rules.py` and `experiments/reporting.py`.
- Tests: shape tests for every model; smoke test that runs one training step on tiny tensors.
- Run Exp 1 at small scale, save curves and an axiom-satisfaction table to `outputs/exp1/`.
**Exit:** A trained Transformer on linear-pool data exists and its axiom satisfaction is reported alongside the closed-form linear pool.

### Session 6 — Experiment 2: axiom-data augmentation (Phase 5.2)
**Entry:** Session 5 complete.
**Work:**
- Implement `data/augment.py`: per-axiom augmentation generators (e.g. unanimous-profile generator, permuted-profile pairs, regular-likelihood pairs for external Bayesianity).
- Implement `experiments/exp2_axiom_augment.py`. Re-train the same models from Exp 1 with augmented datasets.
- Compare axiom satisfaction Exp 1 vs Exp 2.
- Notebook `04_*` to visualize the deltas.
**Exit:** Exp 2 produces a comparison table — does augmentation actually improve axiom satisfaction here, or replicate Levin & Zoe's negative result?

### Session 7 — Experiment 3: axiom-only synthesis (Phase 5.3)
**Entry:** Session 6 complete.
**Work:**
- Implement composite axiom-loss in `training/losses.py` (weighted sum across selected axioms).
- Implement `experiments/exp3_axiom_synthesis.py`: train models with **no** target rule, only the composite axiom loss.
- Evaluate the discovered rule's KL distance to each closed-form rule (linear / geometric / multiplicative) and its axiom satisfaction profile.
- Notebook visualization.
**Exit:** A trained "discovered" pooling function exists with a comparison report; we can answer whether axiom-only training reproduces a known rule or finds something new.

### Session 8 — Documentation, polish, CI (Phase 6 finishing)
**Entry:** Sessions 1–7 complete.
**Work:**
- Expand `README.md` with results from Exp 1–3, citations, usage examples.
- Write `docs/design.md` covering output-head choices, anonymity-by-construction discussion, axiom→loss translations, sampling assumptions.
- Add a `Makefile` or `tasks.py` for `make test` / `make exp1` etc.
- Add a GitHub Actions workflow running `pytest` on push (optional but cheap).
- Final pass: make sure every public function has a docstring, every notebook has a title cell.
**Exit:** Repo is in a state where someone unfamiliar with it could clone, install, run a smoke test, and reproduce one experiment from the README.

---

## Estimated session sizes

| Session | Focus | Rough size |
|---|---|---|
| 1 | Scaffolding + tooling | small |
| 2 | Core types + event algebra | small–medium |
| 3 | Pooling rules + tests | medium |
| 4 | Axioms + theorem-backed tests | medium–large (largest of the infrastructure sessions) |
| 5 | Models + data + Exp 1 | large |
| 6 | Exp 2 (augmentation) | medium |
| 7 | Exp 3 (synthesis) | medium–large |
| 8 | Docs + polish | small–medium |

Sessions 1–4 are pure refactor / library work. After Session 4, the repository can stand on its own as a probabilistic-pooling library, independent of any neural-network experiments. Sessions 5–7 add the research-facing experiments. Session 8 is wrap-up.
