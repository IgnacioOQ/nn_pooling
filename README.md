# nn_pooling

Neural networks for probabilistic opinion pooling.

This repository tests and discovers probabilistic pooling functions using neural
networks, applying the *axiomatic deep voting* methodology of Hornischer &
Terzopoulou to the probabilistic-pooling setting classified in Dietrich & List's
"Probabilistic Opinion Pooling".

The repository is under active construction. See [PLAN.md](PLAN.md) for the
session-by-session implementation plan.

## Status

Session 1 (scaffolding) complete. The package directory tree exists, all
modules import cleanly, and the test suite runs an import smoke test.
Subsequent sessions will fill in the pooling rules, axioms, models, and
experiments.

## Installation

From the repo root:

```bash
pip install -e ".[dev]"
```

Or, without an editable install, ensure the repo root is on `PYTHONPATH` (the
included `pyproject.toml` does this for `pytest` automatically).

## Tests

```bash
pytest
```

## Layout

```
nn_pooling/        # the installable package
manuscript/        # LaTeX manuscript (main.tex and companions)
docs/papers/       # source PDFs (DIEPOP, Levin & Zoe)
notebooks/         # demo notebooks; legacy/ holds the original prototype
tests/             # pytest suite
PLAN.md            # full implementation plan
```

## References

- Dietrich, F., & List, C. (2014). *Probabilistic Opinion Pooling.*
  See [docs/papers/DIEPOP.1.pdf](docs/papers/DIEPOP.1.pdf).
- Hornischer, L., & Terzopoulou, Z. (2024). *Learning How to Vote With
  Principles: Axiomatic Insights Into the Collective Decisions of Neural
  Networks.* See [docs/papers/LevinandZoe.pdf](docs/papers/LevinandZoe.pdf).
