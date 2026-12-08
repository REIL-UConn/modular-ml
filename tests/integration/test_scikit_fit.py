"""Integration tests for batch fitting scikit-learn models."""

import numpy as np
import pytest
from sklearn.neural_network import MLPRegressor

from modularml.core.data.featureset import FeatureSet
from modularml.core.experiment.experiment import Experiment
from modularml.core.experiment.phases.fit_phase import FitPhase
from modularml.core.models.scikit_wrapper import ScikitModelWrapper
from modularml.core.topology.model_graph import ModelGraph
from modularml.core.topology.model_node import ModelNode


@pytest.mark.integration
@pytest.mark.filterwarnings("error::sklearn.exceptions.DataConversionWarning")
@pytest.mark.parametrize("target_keys", [["y"], ["y", "z"]])
def test_mlp_regressor_fit_phase_target_shape(target_keys, monkeypatch):
    """Fit both target shapes without conversion warnings or a PyTorch dependency."""
    monkeypatch.setattr(
        "modularml.core.topology.compute_node.check_torch",
        lambda: None,
    )
    exp = Experiment(label="mlp_fit", registration_policy="overwrite")
    x = np.linspace(0, 1, 20)
    fs = FeatureSet.from_dict(
        label="regression",
        data={"x": x, "y": 2 * x + 1, "z": 1 - x},
        feature_keys=["x"],
        target_keys=target_keys,
    )
    fs.split_random(ratios={"train": 0.8, "val": 0.2})
    estimator = MLPRegressor(hidden_layer_sizes=(4,), solver="lbfgs", random_state=0)
    node = ModelNode(
        label="regressor",
        upstream_ref=fs.reference(features="x", targets=target_keys),
        model=ScikitModelWrapper(estimator, training_mode="batch_fit"),
    )
    ModelGraph(label="graph", nodes=[node]).build()
    exp.execution_plan.add_phase(
        FitPhase.from_split(label="fit", split="train", active_nodes=[node]),
    )

    result = exp.run()[-1]

    assert estimator.n_outputs_ == len(target_keys)
    assert result.stacked_tensors(node, domain="outputs").shape == (
        16,
        len(target_keys),
    )
