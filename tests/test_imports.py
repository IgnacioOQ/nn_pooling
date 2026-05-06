"""Smoke test: every public submodule must import cleanly.

This is the Session 1 acceptance test. As later sessions fill in the modules,
this test should keep passing — if any module fails to import, future
development is blocked.
"""

import importlib

import pytest

SUBMODULES = [
    "nn_pooling",
    "nn_pooling.cli",
    # core
    "nn_pooling.core",
    "nn_pooling.core.types",
    "nn_pooling.core.events",
    "nn_pooling.core.distributions",
    # pooling
    "nn_pooling.pooling",
    "nn_pooling.pooling.base",
    "nn_pooling.pooling.linear",
    "nn_pooling.pooling.geometric",
    "nn_pooling.pooling.multiplicative",
    "nn_pooling.pooling.dictatorial",
    "nn_pooling.pooling.registry",
    # axioms
    "nn_pooling.axioms",
    "nn_pooling.axioms.base",
    "nn_pooling.axioms.anonymity",
    "nn_pooling.axioms.unanimity",
    "nn_pooling.axioms.zero_preservation",
    "nn_pooling.axioms.eventwise_independence",
    "nn_pooling.axioms.external_bayesianity",
    "nn_pooling.axioms.individualwise_bayesianity",
    "nn_pooling.axioms.indifference_preservation",
    "nn_pooling.axioms.marginalization",
    "nn_pooling.axioms.satisfaction",
    # data
    "nn_pooling.data",
    "nn_pooling.data.profiles",
    "nn_pooling.data.samplers",
    "nn_pooling.data.targets",
    "nn_pooling.data.augment",
    # models
    "nn_pooling.models",
    "nn_pooling.models.base",
    "nn_pooling.models.heads",
    "nn_pooling.models.mlp",
    "nn_pooling.models.transformer",
    "nn_pooling.models.deepset",
    "nn_pooling.models.set_transformer",
    # training
    "nn_pooling.training",
    "nn_pooling.training.losses",
    "nn_pooling.training.trainer",
    "nn_pooling.training.config",
    # experiments
    "nn_pooling.experiments",
    "nn_pooling.experiments.exp1_mimic_rules",
    "nn_pooling.experiments.exp2_axiom_augment",
    "nn_pooling.experiments.exp3_axiom_synthesis",
    "nn_pooling.experiments.reporting",
]


@pytest.mark.parametrize("module_name", SUBMODULES)
def test_module_imports(module_name: str) -> None:
    importlib.import_module(module_name)


def test_package_version() -> None:
    import nn_pooling

    assert nn_pooling.__version__ == "0.0.1"
